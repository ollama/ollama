//go:build cgo && (darwin || ((linux || windows) && cuda))

// Command inkling runs the fixed Inkling 2 Mini text decoder on Metal or CUDA.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/types/model"
)

func (r *runner) chat(ctx context.Context, q api.ChatRequest, emit func(api.ChatResponse) error) error {
	started := time.Now()
	if q.Model != r.name || len(q.Messages) == 0 {
		return fmt.Errorf("expected messages for %q", r.name)
	}
	for k := range q.Options {
		switch k {
		case "num_predict", "num_ctx", "temperature", "seed":
		default:
			return fmt.Errorf("unsupported option %q", k)
		}
	}
	opts := api.Options{}
	if err := opts.FromMap(q.Options); err != nil {
		return err
	}
	if opts.Temperature != 0 || q.Logprobs || len(q.Format) > 0 {
		return errors.New("only greedy text generation is supported")
	}
	for _, m := range q.Messages {
		if len(m.Images) > 0 {
			return errors.New("expected text messages")
		}
	}
	p := parsers.ParserForName("inkling2")
	p.Init(q.Tools, nil, q.Think)
	text, _, err := renderers.RenderInkling2WithImages(q.Messages, q.Tools, q.Think)
	if err != nil {
		return err
	}
	stop := int32(-1)
	// Explicit no-thinking requests can start directly in the answer frame.
	// Tool calls need to choose their own frame.
	if q.Think != nil && q.Think.Value == false && len(q.Tools) == 0 {
		const answer = "<|message_model|><|content_text|>"
		// The end of this single answer frame is terminal. Tool and
		// reasoning turns may contain more frames before the model EOS.
		if ids := r.tok.Encode("<|end_message|>", false); len(ids) == 1 {
			stop = ids[0]
		}
		text += answer
		if _, _, _, err = p.Add(answer, false); err != nil {
			return err
		}
	}
	ids := r.tok.Encode(text, false)
	limit := opts.NumCtx
	if limit == 0 {
		limit = r.capacity
	}
	if limit > r.capacity || limit <= len(ids) {
		return fmt.Errorf("%d prompt tokens, requested context %d, capacity %d per slot", len(ids), limit, r.capacity)
	}
	n := opts.NumPredict
	if n <= 0 {
		n = limit - len(ids)
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	req := &request{ctx: ctx, ids: ids, stop: stop, maxNew: min(n, limit-len(ids)), out: make(chan result, responseBuffer)}
	select {
	case r.queue <- req:
	case <-ctx.Done():
		return ctx.Err()
	}
	response := api.ChatResponse{Model: r.name}
	response.Message.Role = "assistant"
	var buf string
	for {
		var next result
		select {
		case value, ok := <-req.out:
			if !ok {
				return errors.New("response reader fell behind")
			}
			next = value
		case <-ctx.Done():
			return ctx.Err()
		}
		if next.err != nil {
			return next.err
		}
		if next.reason != "stop" {
			buf += r.tok.Decode([]int32{next.id})
		}
		done := next.reason != ""
		if !done && !utf8.ValidString(buf) && len(buf) < 4 {
			continue
		}
		content, thinking, calls, err := p.Add(buf, done)
		if err != nil {
			return err
		}
		buf = ""
		response.Message.Content += content
		response.Message.Thinking += thinking
		response.Message.ToolCalls = append(response.Message.ToolCalls, calls...)
		response.CreatedAt = time.Now().UTC()
		if done {
			response.Done = true
			response.DoneReason = next.reason
			response.Metrics = api.Metrics{
				PromptEvalCount:       len(ids),
				PromptEvalCachedCount: &next.reused,
				PromptEvalDuration:    next.prompt,
				EvalCount:             next.generated,
				EvalDuration:          next.decode,
				TotalDuration:         time.Since(started),
			}
			return emit(response)
		}
		if (q.Stream == nil || *q.Stream) && (content != "" || thinking != "" || len(calls) > 0) {
			if err := emit(response); err != nil {
				return err
			}
			response.Message = api.Message{Role: "assistant"}
		}
	}
}

func (r *runner) serve(w http.ResponseWriter, req *http.Request) {
	dec := json.NewDecoder(http.MaxBytesReader(w, req.Body, 32<<20))
	enc := json.NewEncoder(w)
	w.Header().Set("Content-Type", "application/json")
	var q api.ChatRequest
	switch req.URL.Path {
	case "/api/show":
		var show api.ShowRequest
		if err := dec.Decode(&show); err != nil || show.Model != r.name {
			http.Error(w, "expected the loaded model "+r.name, 400)
			return
		}
		enc.Encode(api.ShowResponse{
			Details:      api.ModelDetails{Family: "inkling2_loop", Runner: "inkling", ContextLength: r.capacity, Format: r.format},
			Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityThinking},
		})
		return
	case "/api/generate":
		// The CLI uses generate for a single prompt and chat for follow-ups.
		var g api.GenerateRequest
		if err := dec.Decode(&g); err != nil || g.Model != r.name || g.Raw || g.Suffix != "" || g.Template != "" || len(g.Context) != 0 {
			http.Error(w, "expected a chat prompt for "+r.name, 400)
			return
		}
		if g.Prompt == "" {
			enc.Encode(api.GenerateResponse{Model: r.name, Done: true, DoneReason: "load", CreatedAt: time.Now().UTC()})
			return
		}
		q = api.ChatRequest{Model: g.Model, Stream: g.Stream, Options: g.Options, Think: g.Think, Format: g.Format, Logprobs: g.Logprobs}
		if g.System != "" {
			q.Messages = append(q.Messages, api.Message{Role: "system", Content: g.System})
		}
		q.Messages = append(q.Messages, api.Message{Role: "user", Content: g.Prompt, Images: g.Images})
	default:
		if err := dec.Decode(&q); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
	}
	stream := q.Stream == nil || *q.Stream
	if stream {
		w.Header().Set("Content-Type", "application/x-ndjson")
	}
	sent := false
	err := r.chat(req.Context(), q, func(v api.ChatResponse) error {
		sent = true
		var response any = v
		if req.URL.Path == "/api/generate" {
			response = api.GenerateResponse{Model: v.Model, CreatedAt: v.CreatedAt, Response: v.Message.Content,
				Thinking: v.Message.Thinking, Done: v.Done, DoneReason: v.DoneReason, Metrics: v.Metrics}
		}
		if err := enc.Encode(response); err != nil {
			return err
		}
		if stream {
			return http.NewResponseController(w).Flush()
		}
		return nil
	})
	if err != nil {
		if !sent {
			w.WriteHeader(http.StatusBadRequest)
		}
		enc.Encode(map[string]string{"error": err.Error()})
	}
}

func main() {
	name := flag.String("model", "", "Ollama name, model directory or GGUF file (prefers installed DFlash2)")
	draft := flag.String("draft", "", "DFlash2 or DSpark directory or Ollama package (default bundled, none disables)")
	n := flag.Int("n", 128, "maximum generated tokens")
	ctx := flag.Int("ctx", 8192, "tokens per slot (0 to fit device memory)")
	parallel := flag.Int("parallel", 1, "concurrent requests")
	listen := flag.String("listen", "", "serve Ollama chat and generation on this address")
	cacheDir := flag.String("cache-dir", "", "private prefix cache directory (disabled by default)")
	cacheGB := flag.Int64("cache-gb", 4, "GiB of disk snapshots per model, 0 disables")
	flag.Parse()
	if *cacheGB < 0 || *cacheGB > 1<<20 {
		log.Fatal("invalid disk cache size")
	}
	if *listen == "" && (flag.NArg() == 0 || *n < 1) {
		log.Fatal("provide a prompt and positive -n, or use -listen")
	}
	if *ctx < 0 || *ctx > 1048576 || *parallel < 1 || *parallel > maxSlots {
		log.Fatal("invalid context or parallelism")
	}
	if *name == "" {
		*name = defaultModel()
	}
	r := newRunner(*name)
	r.draft = *draft
	r.cacheDir, r.cacheGB = *cacheDir, *cacheGB
	defer r.close()
	if err := r.load(*name, *ctx, *parallel); err != nil {
		log.Fatal(err)
	}
	go r.run(*parallel)
	if *listen != "" {
		http.HandleFunc("HEAD /{$}", func(http.ResponseWriter, *http.Request) {})
		http.HandleFunc("POST /api/show", r.serve)
		http.HandleFunc("POST /api/generate", r.serve)
		http.HandleFunc("POST /api/chat", r.serve)
		log.Printf("serving %s on %s with %d slots of %d tokens", *name, *listen, *parallel, r.capacity)
		log.Fatal(http.ListenAndServe(*listen, nil))
	}
	q := api.ChatRequest{
		Model:    *name,
		Messages: []api.Message{{Role: "user", Content: strings.Join(flag.Args(), " ")}},
		Options:  map[string]any{"num_predict": int64(*n)},
		Think:    &api.ThinkValue{Value: false},
	}
	if err := r.chat(context.Background(), q, func(v api.ChatResponse) error {
		fmt.Print(v.Message.Content)
		if v.Done {
			fmt.Println()
			fmt.Fprintf(os.Stderr, "%d prompt tokens in %s, %d generated in %s\n", v.PromptEvalCount, v.PromptEvalDuration, v.EvalCount, v.EvalDuration)
		}
		return nil
	}); err != nil {
		log.Fatal(err)
	}
}
