package mlxrunner

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/metrics"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/types/errtypes"
	"github.com/ollama/ollama/types/model"
)

func TestClientCompletionContextError(t *testing.T) {
	runner := Runner{Model: textOnlyModel{}, Tokenizer: newTestTokenizer(t, nil), contextLength: 4}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req request
		if err := json.NewDecoder(r.Body).Decode(&req.CompletionRequest); err != nil {
			t.Error(err)
			return
		}
		if err := runner.Prepare(&req); err != nil {
			writePrepareError(w, err)
		}
	}))
	defer srv.Close()
	client := &Client{port: srv.Listener.Addr().(*net.TCPAddr).Port, client: srv.Client()}
	err := client.Completion(t.Context(), llm.CompletionRequest{Prompt: "0123"}, nil)
	var tooLong errtypes.PromptTooLongError
	if !errors.As(err, &tooLong) || tooLong.PromptTokens != 4 || tooLong.ContextLength != 4 {
		t.Fatalf("unexpected context error: %v", err)
	}
	var status api.StatusError
	if !errors.As(err, &status) || status.StatusCode != 400 || status.ErrorMessage != "input length (4 tokens) exceeds the model's maximum context length (4 tokens)" {
		t.Fatalf("lost native error: %v", err)
	}
}

func TestClientCompletionTerminalRecord(t *testing.T) {
	for _, tc := range []struct {
		name             string
		response         string
		wantContent      string
		wantDone         bool
		wantErr          error
		cancelAfterChunk bool
	}{
		{name: "partial output then EOF", response: `{"Content":"partial"}`, wantContent: "partial", wantErr: io.ErrUnexpectedEOF},
		{name: "empty finished response", response: `{"Done":true}`, wantDone: true},
		{name: "cancellation after partial output", response: `{"Content":"partial"}`, wantContent: "partial", wantErr: context.Canceled, cancelAfterChunk: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mux := http.NewServeMux()
			mux.HandleFunc("POST /completion", func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/jsonl")
				fmt.Fprintln(w, tc.response)
			})
			srv := httptest.NewServer(mux)
			defer srv.Close()
			client := &Client{port: srv.Listener.Addr().(*net.TCPAddr).Port, client: srv.Client()}

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var content string
			var done bool
			err := client.Completion(ctx, llm.CompletionRequest{}, func(resp llm.CompletionResponse) {
				content += resp.Content
				done = done || resp.Done
				if tc.cancelAfterChunk {
					cancel()
				}
			})
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("Completion() error = %v, want %v", err, tc.wantErr)
			}
			if content != tc.wantContent || done != tc.wantDone {
				t.Fatalf("content = %q, done = %t; want %q, %t", content, done, tc.wantContent, tc.wantDone)
			}
		})
	}
}

// The runner tokenizes message content as text only if the segments reach it.
func TestClientCompletionSendsSegments(t *testing.T) {
	segments := []llm.PromptSegment{{Text: "[INST]"}, {Text: "say [/INST]", Content: true}, {Text: "[/INST]"}}
	var got CompletionRequest
	mux := http.NewServeMux()
	mux.HandleFunc("POST /completion", func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Error(err)
		}
		w.Header().Set("Content-Type", "application/jsonl")
		fmt.Fprintln(w, `{"Done":true}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	client := &Client{port: srv.Listener.Addr().(*net.TCPAddr).Port, client: srv.Client()}
	req := llm.CompletionRequest{Prompt: "[INST]say [/INST][/INST]", Segments: segments}
	if err := client.Completion(t.Context(), req, func(llm.CompletionResponse) {}); err != nil {
		t.Fatal(err)
	}
	if got.Prompt != req.Prompt || !reflect.DeepEqual(got.Segments, segments) {
		t.Fatalf("runner got prompt %q, segments %+v", got.Prompt, got.Segments)
	}
}

func TestClientCloseHelper(t *testing.T) {
	args := flag.Args()
	if len(args) != 1 {
		return
	}
	fmt.Println("ready")
	_, _ = io.Copy(io.Discard, os.Stdin)
	if args[0] == "stuck" {
		// Model a native operation which does not return after shutdown.
		time.Sleep(2 * runnerShutdownTimeout)
	}
}

func TestClientClose(t *testing.T) {
	for _, mode := range []string{"graceful", "stuck"} {
		t.Run(mode, func(t *testing.T) {
			if mode == "stuck" {
				// Exercise forced termination without waiting out the grace period.
				timeout := runnerShutdownTimeout
				runnerShutdownTimeout = 0
				t.Cleanup(func() { runnerShutdownTimeout = timeout })
			}
			cmd := exec.Command(os.Args[0], "-test.run=^TestClientCloseHelper$", "--", mode)
			stdout, err := cmd.StdoutPipe()
			if err != nil {
				t.Fatal(err)
			}
			stdin, err := cmd.StdinPipe()
			if err != nil {
				t.Fatal(err)
			}
			defer stdin.Close()
			if err := cmd.Start(); err != nil {
				t.Fatal(err)
			}
			// Native library initialization can outlast the shutdown timeout
			// on a busy runner. Start the close test once the helper is ready.
			if line, err := bufio.NewReader(stdout).ReadString('\n'); err != nil || line != "ready\n" {
				_ = cmd.Process.Kill()
				_ = cmd.Wait()
				t.Fatalf("helper startup: %q, %v", line, err)
			}
			c := &Client{cmd: cmd, stdin: stdin, done: make(chan struct{})}
			go func() { c.doneErr = cmd.Wait(); close(c.done) }()
			defer func() { _ = cmd.Process.Kill(); <-c.done }()
			if err := c.Close(); err != nil {
				t.Fatal(err)
			}
			if (c.doneErr == nil) != (mode == "graceful") {
				t.Fatalf("unexpected process exit: %v", c.doneErr)
			}
			if !c.closed || c.cmd != nil || c.stdin != nil {
				t.Fatalf("incomplete close: closed=%v, command=%v, stdin=%v", c.closed, c.cmd, c.stdin)
			}
			if err := c.Close(); err != nil {
				t.Fatalf("repeat close: %v", err)
			}
		})
	}
}

func TestRequestGrammar(t *testing.T) {
	schema := `{"type":"object","properties":{"answer":{"type":"string"}}}`
	tag := `{"type":"structural_tag","format":{"type":"json_schema","json_schema":` + schema + `}}`
	for _, tt := range []struct {
		name string
		req  llm.CompletionRequest
		want string
	}{
		{name: "unset"},
		{name: "null", req: llm.CompletionRequest{Format: json.RawMessage(`null`)}},
		{name: "empty", req: llm.CompletionRequest{Format: json.RawMessage(`""`)}},
		{
			name: "json",
			req:  llm.CompletionRequest{Format: json.RawMessage(`"json"`)},
			want: `{"type":"structural_tag","format":{"type":"json_schema","json_schema":{"type":"object"}}}`,
		},
		{name: "schema", req: llm.CompletionRequest{Format: json.RawMessage(schema)}, want: tag},
		{
			name: "schema after thinking",
			req:  llm.CompletionRequest{Format: json.RawMessage(schema), ThinkingClose: []string{"</think>"}},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[{"type":"any_text","excludes":["</think>"]},` +
				`{"type":"optional","content":{"type":"sequence","elements":[{"type":"const_string","value":"</think>"},` +
				`{"type":"json_schema","json_schema":` + schema + `}]}}]}}`,
		},
		{
			name: "schema after thinking with two closings",
			req:  llm.CompletionRequest{Format: json.RawMessage(schema), ThinkingClose: []string{"<|final|>", "<|final|>json"}},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[{"type":"any_text","excludes":["<|final|>","<|final|>json"]},` +
				`{"type":"optional","content":{"type":"sequence","elements":[{"type":"or","elements":[{"type":"const_string","value":"<|final|>"},{"type":"const_string","value":"<|final|>json"}]},` +
				`{"type":"json_schema","json_schema":` + schema + `}]}}]}}`,
		},
		{
			name: "schema with tool call opener",
			req:  llm.CompletionRequest{Format: json.RawMessage(schema), ToolCallOpen: []string{"<tool_call>"}},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[{"type":"regex","pattern":"[ \\t\\r\\n]{0,16}"},` +
				`{"type":"or","elements":[{"type":"json_schema","json_schema":` + schema + `},` +
				`{"type":"sequence","elements":[{"type":"const_string","value":"<tool_call>"},{"type":"any_text"}]}]}]}}`,
		},
		{
			name: "schema after thinking with tool call opener",
			req:  llm.CompletionRequest{Format: json.RawMessage(schema), ThinkingClose: []string{"</think>"}, ToolCallOpen: []string{"<tool_call>"}},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[{"type":"any_text","excludes":["</think>"]},` +
				`{"type":"optional","content":{"type":"sequence","elements":[{"type":"const_string","value":"</think>"},` +
				`{"type":"sequence","elements":[{"type":"regex","pattern":"[ \\t\\r\\n]{0,16}"},` +
				`{"type":"or","elements":[{"type":"json_schema","json_schema":` + schema + `},` +
				`{"type":"sequence","elements":[{"type":"const_string","value":"<tool_call>"},{"type":"any_text"}]}]}]}]}}]}}`,
		},
		{
			name: "schema with multiple tool call openers",
			req:  llm.CompletionRequest{Format: json.RawMessage(schema), ToolCallOpen: []string{"<tool_call>", "<tool_call>", "<|tool_call>"}},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[{"type":"regex","pattern":"[ \\t\\r\\n]{0,16}"},` +
				`{"type":"or","elements":[{"type":"json_schema","json_schema":` + schema + `},` +
				`{"type":"sequence","elements":[{"type":"or","elements":[{"type":"const_string","value":"<tool_call>"},{"type":"const_string","value":"<|tool_call>"}]},{"type":"any_text"}]}]}]}}`,
		},
		{
			name: "schema with format frames",
			req: llm.CompletionRequest{
				Format: json.RawMessage(schema),
				FormatFrames: &model.StructuredOutputFrames{
					ThinkingOpen:     "<|think|>",
					ThinkingClose:    "</|think|>",
					ThinkingExcludes: []string{"</|think|>"},
					ContentOpen:      "<|content|>",
				},
			},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[` +
				`{"type":"optional","content":{"type":"sequence","elements":[{"type":"const_string","value":"<|think|>"},{"type":"any_text","excludes":["</|think|>"]},{"type":"const_string","value":"</|think|>"}]}},` +
				`{"type":"const_string","value":"<|content|>"},` +
				`{"type":"json_schema","json_schema":` + schema + `}]}}`,
		},
		{
			name: "schema with format frames and tool call opener",
			req: llm.CompletionRequest{
				Format: json.RawMessage(schema),
				FormatFrames: &model.StructuredOutputFrames{
					ThinkingOpen:     "<|think|>",
					ThinkingClose:    "</|think|>",
					ThinkingExcludes: []string{"</|think|>"},
					ContentOpen:      "<|content|>",
				},
				ToolCallOpen: []string{"<tool_call>"},
			},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[` +
				`{"type":"optional","content":{"type":"sequence","elements":[{"type":"const_string","value":"<|think|>"},{"type":"any_text","excludes":["</|think|>"]},{"type":"const_string","value":"</|think|>"}]}},` +
				`{"type":"const_string","value":"<|content|>"},` +
				`{"type":"sequence","elements":[{"type":"regex","pattern":"[ \\t\\r\\n]{0,16}"},` +
				`{"type":"or","elements":[{"type":"json_schema","json_schema":` + schema + `},` +
				`{"type":"sequence","elements":[{"type":"const_string","value":"<tool_call>"},{"type":"any_text"}]}]}]}]}}`,
		},
		{name: "thinking without a format", req: llm.CompletionRequest{ThinkingClose: []string{"</think>"}}},
		{name: "tool call opener without a format", req: llm.CompletionRequest{ToolCallOpen: []string{"<tool_call>"}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := string(requestGrammar(tt.req)); got != tt.want {
				t.Fatalf("requestGrammar = %s, want %s", got, tt.want)
			}
		})
	}
}

func TestInkling2StructuredGrammarFrames(t *testing.T) {
	const (
		thoughtOpen int32 = iota
		thoughtClose
		contentOpen
		plain
		jsonBody
		eos
	)
	pieces := []string{"<|message_model|><|content_thinking|>", "<|end_message|>", "<|message_model|><|content_text|>", "plain text", `{"x":"<|end_message|>"}`, "<eos>"}
	path, err := mlx.LoadedLibraryPath()
	if err != nil {
		t.Skipf("native MLX payload is unavailable: %v", err)
	}
	compiler, err := xgrammar.New(filepath.Dir(path), pieces, len(pieces), []int32{eos}, 1, 0)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("native xgrammar payload is unavailable: %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer compiler.Close()
	for _, tc := range []struct {
		name     string
		prompt   string
		suppress bool
		accepted []int32
		rejected int32
	}{
		{prompt: pieces[thoughtClose], name: "plain text before a frame", rejected: plain},
		{prompt: pieces[thoughtClose], name: "plain text after thinking", accepted: []int32{thoughtOpen, plain, thoughtClose}, rejected: plain},
		{prompt: pieces[thoughtClose], name: "stop before an answer", accepted: []int32{thoughtOpen, plain, thoughtClose}, rejected: eos},
		{prompt: pieces[thoughtClose], name: "plain text inside the answer frame", accepted: []int32{contentOpen}, rejected: plain},
		{prompt: pieces[thoughtClose], name: "answer after thinking", accepted: []int32{thoughtOpen, plain, thoughtClose, contentOpen, jsonBody, eos}, rejected: -1},
		{prompt: pieces[thoughtClose], name: "answer without thinking", accepted: []int32{contentOpen, jsonBody, eos}, rejected: -1},
		{name: "continue prefilled thought", prompt: pieces[thoughtOpen], accepted: []int32{plain, thoughtClose, contentOpen, jsonBody, eos}, rejected: -1},
		{name: "close prefilled thought even when hidden", prompt: pieces[thoughtOpen], suppress: true, accepted: []int32{plain, thoughtClose, contentOpen, jsonBody, eos}, rejected: -1},
		{name: "early stop in prefilled thought", prompt: pieces[thoughtOpen], accepted: []int32{plain}, rejected: eos},
		{name: "prefilled answer", prompt: pieces[contentOpen], accepted: []int32{jsonBody, eos}, rejected: -1},
		{name: "disabled thought", prompt: pieces[thoughtClose], suppress: true, rejected: thoughtOpen},
		{name: "unframed answer with thinking disabled", prompt: pieces[thoughtClose], suppress: true, rejected: jsonBody},
		{name: "framed answer with thinking disabled", prompt: pieces[thoughtClose], suppress: true, accepted: []int32{contentOpen, jsonBody, eos}, rejected: -1},
	} {
		p := parsers.ParserForName("inkling2")
		p.Init(nil, nil, &api.ThinkValue{Value: !tc.suppress})
		framed := p.(interface {
			StructuredOutputFrames(string) *model.StructuredOutputFrames
		})
		frames := framed.StructuredOutputFrames(tc.prompt)
		format := requestGrammar(llm.CompletionRequest{Format: json.RawMessage(`"json"`), FormatFrames: frames, ThinkingClose: p.ThinkingClose()})
		matcher, err := compiler.Compile(string(format))
		if err != nil {
			t.Fatal(err)
		}
		for _, token := range tc.accepted {
			if err := matcher.Accept(token); err != nil {
				t.Errorf("%s rejected token %q: %v", tc.name, pieces[token], err)
				break
			}
		}
		if tc.rejected >= 0 {
			if err := matcher.Accept(tc.rejected); err == nil {
				t.Errorf("%s accepted token %q", tc.name, pieces[tc.rejected])
			}
		} else if !matcher.Terminated() {
			t.Errorf("%s did not reach the stop token", tc.name)
		}
		matcher.Close()
	}
}

func TestNemoChonkStructuredGrammarFrames(t *testing.T) {
	const (
		thoughtOpen int32 = iota
		thoughtClose
		plain
		jsonBody
		eos
	)
	pieces := []string{"[THINK]", "[/THINK]", "plain text", `{"x":"[THINK]"}`, "</s>"}
	path, err := mlx.LoadedLibraryPath()
	if err != nil {
		t.Skipf("native MLX payload is unavailable: %v", err)
	}
	compiler, err := xgrammar.New(filepath.Dir(path), pieces, len(pieces), []int32{eos}, 1, 0)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("native xgrammar payload is unavailable: %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer compiler.Close()
	for _, tc := range []struct {
		name     string
		accepted []int32
		rejected int32
	}{
		{name: "answer after thinking", accepted: []int32{thoughtOpen, plain, thoughtClose, jsonBody, eos}, rejected: -1},
		{name: "answer without thinking", accepted: []int32{jsonBody, eos}, rejected: -1},
		{name: "plain text outside thinking", rejected: plain},
		{name: "plain text after thinking", accepted: []int32{thoughtOpen, plain, thoughtClose}, rejected: plain},
	} {
		p := parsers.ParserForName("nemochonk")
		p.Init(nil, nil, nil)
		frames := p.(interface {
			StructuredOutputFrames(string) *model.StructuredOutputFrames
		}).StructuredOutputFrames("")
		format := requestGrammar(llm.CompletionRequest{Format: json.RawMessage(`"json"`), FormatFrames: frames, ThinkingClose: p.ThinkingClose()})
		matcher, err := compiler.Compile(string(format))
		if err != nil {
			t.Fatal(err)
		}
		for _, token := range tc.accepted {
			if err := matcher.Accept(token); err != nil {
				t.Errorf("%s rejected token %q: %v", tc.name, pieces[token], err)
				break
			}
		}
		if tc.rejected >= 0 {
			if err := matcher.Accept(tc.rejected); err == nil {
				t.Errorf("%s accepted token %q", tc.name, pieces[tc.rejected])
			}
		} else if !matcher.Terminated() {
			t.Errorf("%s did not reach the stop token", tc.name)
		}
		matcher.Close()
	}
}

// TokenizeSegments counts the tokens the runner will use: message content as
// text and given token IDs as they are.
func TestClientTokenizeSegments(t *testing.T) {
	runner := &Runner{Tokenizer: promptTextTokenizer(t)}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/tokenize", runner.handleTokenize)
	srv := httptest.NewServer(mux)
	defer srv.Close()
	client := &Client{port: srv.Listener.Addr().(*net.TCPAddr).Port, client: srv.Client()}

	segments := []llm.PromptSegment{{Text: "a", Tokens: []int{9}}, {Text: "<x>"}, {Text: "<x>", Content: true}}
	got, err := client.TokenizeSegments(t.Context(), "a<x><x>", segments)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{9, 11, 1, 2, 3}; !slices.Equal(got, want) {
		t.Fatalf("TokenizeSegments = %v, want %v", got, want)
	}
	if got, err := client.Tokenize(t.Context(), "a<x><x>"); err != nil || !slices.Equal(got, []int{0, 11, 11}) {
		t.Fatalf("Tokenize = %v, %v; want [0 11 11]", got, err)
	}
}

func TestClientCompletionCountsWaiting(t *testing.T) {
	admit, finish := make(chan struct{}), make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		<-admit
		w.(http.Flusher).Flush()
		<-finish
		fmt.Fprintln(w, `{"Done":true}`)
	}))
	defer srv.Close()
	client := &Client{port: srv.Listener.Addr().(*net.TCPAddr).Port, client: srv.Client()}

	var m metrics.Metrics
	ctx, req := m.Start(t.Context())
	errCh := make(chan error, 1)
	go func() { errCh <- client.Completion(ctx, llm.CompletionRequest{}, func(llm.CompletionResponse) {}) }()
	waitFor := func(want string) {
		t.Helper()
		var got strings.Builder
		for range 5000 {
			got.Reset()
			if err := m.Write(&got); err != nil {
				t.Fatal(err)
			}
			if strings.Contains(got.String(), want) {
				return
			}
			time.Sleep(time.Millisecond)
		}
		t.Errorf("never saw %q", want)
	}
	waitFor("ollama_requests_waiting 1\n")
	close(admit)
	waitFor("ollama_requests_running 1\n")
	close(finish)
	if err := <-errCh; err != nil {
		t.Fatal(err)
	}
	req.Finish(http.StatusOK)
	waitFor("ollama_requests_running 0\n")
}
