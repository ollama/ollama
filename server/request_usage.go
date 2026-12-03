package server

import (
	"bufio"
	"bytes"
	"cmp"
	"compress/gzip"
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/types/model"
)

// Usage covers the last 24 hours in one-minute buckets, so the one-hour
// figures are exact to the minute. It lives in memory and starts over when the
// server restarts.
const (
	usageBucketsPerHour = 60
	usageBuckets        = 24 * usageBucketsPerHour
)

const (
	// requestUsageContextKey carries the server's *requestUsage to the cloud
	// proxy, which has no Server receiver.
	requestUsageContextKey = "ollama.requestUsage"
	// cloudUsageModelKey names the model, as the caller wrote it, of an
	// inference request the cloud proxy forwards. Requests without it (model
	// details, account calls) are not counted.
	cloudUsageModelKey = "ollama.cloudUsageModel"
	// cloudUsageCountedKey marks a client request already counted, so web
	// search orchestration's several upstream calls count as one.
	cloudUsageCountedKey = "ollama.cloudUsageCounted"
)

// requestUsage counts requests and tokens per model. A nil *requestUsage
// records nothing.
type requestUsage struct {
	mu     sync.Mutex
	now    func() time.Time
	models map[string]*[usageBuckets]usageBucket
}

type usageBucket struct {
	minute   int64 // minutes since the Unix epoch
	requests int
	tokens   int64
}

// requestUsageName keys usage by the model name the caller used, in the
// short form /api/tags and /api/ps report (e.g. "qwen3:8b", "gpt-oss:20b-cloud").
func requestUsageName(raw string) string {
	if name := model.ParseName(raw); name.IsValid() {
		return name.DisplayShortest()
	}
	return raw
}

// localUsageName keys a local model's usage the same way at scheduling and
// completion.
func localUsageName(m *Model) string {
	return model.ParseName(m.ShortName).DisplayShortest()
}

func newRequestUsage() *requestUsage {
	return &requestUsage{now: time.Now, models: map[string]*[usageBuckets]usageBucket{}}
}

// record counts one request for name.
func (u *requestUsage) record(name string) {
	u.add(name, 1, 0)
}

// addTokens adds prompt and generated tokens processed for name.
func (u *requestUsage) addTokens(name string, tokens int) {
	if tokens > 0 {
		u.add(name, 0, int64(tokens))
	}
}

func (u *requestUsage) add(name string, requests int, tokens int64) {
	if u == nil || name == "" {
		return
	}
	minute := u.now().Unix() / 60
	u.mu.Lock()
	defer u.mu.Unlock()
	buckets := u.models[name]
	if buckets == nil {
		buckets = new([usageBuckets]usageBucket)
		u.models[name] = buckets
	}
	b := &buckets[minute%usageBuckets]
	if b.minute != minute {
		*b = usageBucket{minute: minute}
	}
	b.requests += requests
	b.tokens += tokens
}

// ModelRequestUsage is one model's entry in the usage response.
type ModelRequestUsage struct {
	Name        string `json:"name"`
	Requests1h  int    `json:"requests_1h"`
	Requests24h int    `json:"requests_24h"`
	// Tokens are prompt plus generated tokens. Cloud responses whose usage the
	// server can't read add requests but no tokens.
	Tokens1h  int64 `json:"tokens_1h"`
	Tokens24h int64 `json:"tokens_24h"`
}

// snapshot returns models used in the last 24 hours, busiest first.
func (u *requestUsage) snapshot() []ModelRequestUsage {
	out := []ModelRequestUsage{}
	if u == nil {
		return out
	}
	now := u.now().Unix() / 60
	dayStart := now - usageBuckets + 1
	hourStart := now - usageBucketsPerHour + 1
	u.mu.Lock()
	for name, buckets := range u.models {
		usage := ModelRequestUsage{Name: name}
		for _, b := range buckets {
			if b.minute < dayStart {
				continue
			}
			usage.Requests24h += b.requests
			usage.Tokens24h += b.tokens
			if b.minute >= hourStart {
				usage.Requests1h += b.requests
				usage.Tokens1h += b.tokens
			}
		}
		if usage.Requests24h > 0 || usage.Tokens24h > 0 {
			out = append(out, usage)
		} else {
			delete(u.models, name)
		}
	}
	u.mu.Unlock()
	slices.SortFunc(out, func(a, b ModelRequestUsage) int {
		if c := cmp.Compare(b.Tokens24h, a.Tokens24h); c != 0 {
			return c
		}
		if c := cmp.Compare(b.Requests24h, a.Requests24h); c != 0 {
			return c
		}
		return cmp.Compare(a.Name, b.Name)
	})
	return out
}

// UsageExperimentalHandler reports per-model requests and tokens for the last
// hour and 24 hours since the server started.
func (s *Server) UsageExperimentalHandler(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{"models": s.requestUsage.snapshot()})
}

func requestUsageFromContext(c *gin.Context) *requestUsage {
	if v, ok := c.Get(requestUsageContextKey); ok {
		if u, ok := v.(*requestUsage); ok {
			return u
		}
	}
	return nil
}

// maxUsageLineBytes bounds how much of one response line the token reader
// buffers. Usage sits in the last line of a stream; reading stops at a longer
// line, such as a large non-streaming body.
const maxUsageLineBytes = 8 << 20

// tokenUsageReader reads token counts from a cloud response as it is copied
// to the client. It understands Ollama's native NDJSON (prompt_eval_count,
// eval_count), and OpenAI- and Anthropic-style usage objects, in JSON or SSE
// framing, plain or gzip-encoded. Counts are reported cumulatively by some
// formats, so it keeps the largest value seen for each field.
type tokenUsageReader struct {
	pw   *io.PipeWriter
	done chan struct{}

	nativePrompt, nativeEval                  int
	openaiPrompt, openaiCompletion            int
	anthropicIn, anthropicOut, anthropicCache int
}

func newTokenUsageReader(contentEncoding string) *tokenUsageReader {
	pr, pw := io.Pipe()
	t := &tokenUsageReader{pw: pw, done: make(chan struct{})}
	gzipped := strings.EqualFold(strings.TrimSpace(contentEncoding), "gzip")
	go func() {
		defer close(t.done)
		var r io.Reader = pr
		if gzipped {
			zr, err := gzip.NewReader(pr)
			if err != nil {
				_, _ = io.Copy(io.Discard, pr)
				return
			}
			r = zr
		}
		scanner := bufio.NewScanner(r)
		scanner.Buffer(make([]byte, 64*1024), maxUsageLineBytes)
		for scanner.Scan() {
			t.parseLine(scanner.Bytes())
		}
		_, _ = io.Copy(io.Discard, pr) // never block the response copy
	}()
	return t
}

func (t *tokenUsageReader) Write(p []byte) (int, error) {
	return t.pw.Write(p)
}

// Close finishes reading and returns the prompt plus generated tokens seen.
func (t *tokenUsageReader) Close() int {
	t.pw.Close()
	<-t.done
	return t.total()
}

func (t *tokenUsageReader) parseLine(line []byte) {
	line = bytes.TrimSpace(line)
	line = bytes.TrimPrefix(line, []byte("data:"))
	line = bytes.TrimSpace(line)
	if len(line) == 0 || line[0] != '{' {
		return
	}
	var msg struct {
		PromptEvalCount int          `json:"prompt_eval_count"`
		EvalCount       int          `json:"eval_count"`
		Usage           *usageField  `json:"usage"`
		Message         *usageHolder `json:"message"`  // Anthropic message_start
		Response        *usageHolder `json:"response"` // OpenAI Responses completion event
	}
	if json.Unmarshal(line, &msg) != nil {
		return
	}
	t.nativePrompt = max(t.nativePrompt, msg.PromptEvalCount)
	t.nativeEval = max(t.nativeEval, msg.EvalCount)
	for _, u := range []*usageField{msg.Usage, msg.Message.usage(), msg.Response.usage()} {
		if u == nil {
			continue
		}
		t.openaiPrompt = max(t.openaiPrompt, u.PromptTokens)
		t.openaiCompletion = max(t.openaiCompletion, u.CompletionTokens)
		t.anthropicIn = max(t.anthropicIn, u.InputTokens)
		t.anthropicOut = max(t.anthropicOut, u.OutputTokens)
		t.anthropicCache = max(t.anthropicCache, u.CacheReadInputTokens+u.CacheCreationInputTokens)
	}
}

type usageHolder struct {
	Usage *usageField `json:"usage"`
}

func (h *usageHolder) usage() *usageField {
	if h == nil {
		return nil
	}
	return h.Usage
}

// usageField covers OpenAI chat (prompt/completion), OpenAI Responses and
// Anthropic (input/output) usage objects.
type usageField struct {
	PromptTokens             int `json:"prompt_tokens"`
	CompletionTokens         int `json:"completion_tokens"`
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
}

func (t *tokenUsageReader) total() int {
	// Responses use one format; take whichever reported the most. Anthropic
	// reports cached prompt tokens separately from input_tokens.
	return max(
		t.nativePrompt+t.nativeEval,
		t.openaiPrompt+t.openaiCompletion,
		t.anthropicIn+t.anthropicCache+t.anthropicOut,
	)
}

// requestStreamUsage asks for token usage on OpenAI-style streaming requests
// that didn't ask for it, so the proxy can count their tokens. It reports
// whether it changed the body; the extra usage chunk must then be kept from
// the client with streamUsageFilter. Requests that set include_usage either
// way are left alone.
func requestStreamUsage(path string, body []byte) ([]byte, bool) {
	if path != "/v1/chat/completions" && path != "/v1/completions" {
		return body, false
	}
	var req map[string]json.RawMessage
	if json.Unmarshal(body, &req) != nil {
		return body, false
	}
	var stream bool
	if json.Unmarshal(req["stream"], &stream) != nil || !stream {
		return body, false
	}
	options := map[string]json.RawMessage{}
	if raw, ok := req["stream_options"]; ok && string(raw) != "null" {
		if json.Unmarshal(raw, &options) != nil {
			return body, false
		}
		if _, set := options["include_usage"]; set {
			return body, false
		}
	}
	options["include_usage"] = json.RawMessage("true")
	encoded, err := marshalNoHTMLEscape(options)
	if err != nil {
		return body, false
	}
	req["stream_options"] = bytes.TrimSpace(encoded)
	out, err := marshalNoHTMLEscape(req)
	if err != nil {
		return body, false
	}
	return bytes.TrimSpace(out), true
}

// streamUsageFilter drops the usage-only chunk (empty choices plus usage)
// that requestStreamUsage added to an SSE stream, passing every other event
// through unchanged.
type streamUsageFilter struct {
	http.ResponseWriter
	pending []byte
}

func (f *streamUsageFilter) Write(p []byte) (int, error) {
	f.pending = append(f.pending, p...)
	for {
		i := bytes.Index(f.pending, []byte("\n\n"))
		if i < 0 {
			return len(p), nil
		}
		event := f.pending[:i+2]
		if !isUsageOnlyEvent(event) {
			if _, err := f.ResponseWriter.Write(event); err != nil {
				return 0, err
			}
		}
		f.pending = f.pending[i+2:]
	}
}

func (f *streamUsageFilter) Flush() {
	if flusher, ok := f.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

// finish writes any trailing partial event.
func (f *streamUsageFilter) finish() {
	if len(f.pending) > 0 && !isUsageOnlyEvent(f.pending) {
		_, _ = f.ResponseWriter.Write(f.pending)
	}
	f.pending = nil
	f.Flush()
}

func isUsageOnlyEvent(event []byte) bool {
	var data []byte
	for _, line := range bytes.Split(event, []byte("\n")) {
		if rest, ok := bytes.CutPrefix(bytes.TrimSpace(line), []byte("data:")); ok {
			data = append(data, bytes.TrimSpace(rest)...)
		}
	}
	var chunk struct {
		Choices []json.RawMessage `json:"choices"`
		Usage   json.RawMessage   `json:"usage"`
	}
	if json.Unmarshal(data, &chunk) != nil {
		return false
	}
	return chunk.Choices != nil && len(chunk.Choices) == 0 &&
		len(chunk.Usage) > 0 && string(chunk.Usage) != "null"
}
