//go:build harmonyos

package llm

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
)

func TestQwen4X90Selection(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_MODELS", root)
	t.Setenv("LLAMA_KIRIN_NPU", "1")
	first, second := filepath.Join(root, "blobs", x90First), filepath.Join(root, "blobs", x90Second)
	if !x90Pair(first, []string{second}) || IsQwen4X90(first, []string{second}) != (runtime.GOARCH == "arm64") {
		t.Fatal("expected the original two shards on arm64")
	}
	t.Setenv("LLAMA_KIRIN_NPU", "0")
	if IsQwen4X90(first, []string{second}) {
		t.Fatal("disabled accelerator selected")
	}
	for _, test := range []struct {
		path   string
		shards []string
	}{
		{first, nil}, {second, []string{first}}, {first, []string{second, second}},
		{first + "1", []string{second}}, {first, []string{second + ".partial"}},
		{filepath.Join(root, x90First), []string{second}},
	} {
		if x90Pair(test.path, test.shards) {
			t.Errorf("selected %v", test)
		}
	}
	self := filepath.Join(root, "bin", "ollama")
	lib := filepath.Join(root, "lib", "ollama")
	if err := os.MkdirAll(lib, 0755); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		length, capacity int
		name             string
	}{
		{0, x90Short, "ollama-qwen4-x90"}, {32768, x90Short, "ollama-qwen4-x90"},
		{32769, x90Long, "ollama-qwen4-x90-long"}, {262144, x90Long, "ollama-qwen4-x90-long"},
	} {
		path := filepath.Join(lib, tc.name)
		if err := os.WriteFile(path, nil, 0755); err != nil {
			t.Fatal(err)
		}
		got, n, err := x90BundledExecutable(self, tc.length)
		if err != nil || got != path || n != tc.capacity {
			t.Fatalf("context %d: %q, %d, %v", tc.length, got, n, err)
		}
	}
	if err := os.Remove(filepath.Join(lib, "ollama-qwen4-x90-long")); err != nil {
		t.Fatal(err)
	}
	if _, _, err := x90BundledExecutable(self, 65536); err == nil {
		t.Fatal("missing long runner fell back to short")
	}
}

// Run a child rather than mocking the stream so EOF, cancellation, shutdown
// and split token bytes are exercised through the actual OS pipes.
func TestQwen4X90Helper(t *testing.T) {
	mode := os.Getenv("OLLAMA_TEST_X90_CHILD")
	if mode == "" {
		return
	}
	switch mode {
	case "hang":
		time.Sleep(time.Minute)
		return
	case "bad":
		fmt.Println(`{"type":"ready","protocol":2,"context":32768}`)
	case "long":
		fmt.Println(`{"type":"ready","protocol":1,"context":262144}`)
	default:
		fmt.Println(`{"type":"ready","protocol":1,"context":32768,"memory_bytes":42}`)
	}
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(nil, 2<<20)
	enc := json.NewEncoder(os.Stdout)
	for sc.Scan() {
		var req struct {
			Type     string
			Prompt   string
			Messages []x90Message
			Text     string
			Tokens   []int
			Mode     *int
			Max      int `json:"max_tokens"`
		}
		if json.Unmarshal(sc.Bytes(), &req) != nil {
			os.Exit(2)
		}
		switch req.Type {
		case "quit":
			os.Exit(0)
		case "template":
			if len(req.Messages) != 2 || req.Messages[0].Role != "system" || req.Messages[1].Content != "你好\n世界" {
				os.Exit(3)
			}
			_ = enc.Encode(map[string]string{"type": "text", "text": "<rendered>\n你好"})
		case "tokenize":
			switch req.Text {
			case "context":
				fmt.Println(`{"type":"error","message":"Prompt outside supported context"}`)
			case "failure":
				fmt.Println(`{"type":"error","message":"private text from the model prompt"}`)
			case "malformed":
				fmt.Println("private text, malformed")
			case "exit":
				os.Exit(4)
			default:
				_ = enc.Encode(map[string]any{"type": "tokens", "tokens": []int{1, len(req.Text)}})
			}
		case "detokenize":
			if !slices.Equal(req.Tokens, []int{1, 2}) {
				os.Exit(5)
			}
			fmt.Println(`{"type":"text","text":"你好"}`)
		case "generate", "chat":
			if req.Mode == nil {
				os.Exit(6)
			}
			if req.Type == "chat" && (*req.Mode != 3 || req.Max != 4096 || len(req.Messages) != 2 || req.Messages[1].Role != "user") {
				os.Exit(7)
			}
			if req.Prompt == "<rendered>\n你好" && (*req.Mode != 0 || req.Max != 7) {
				os.Exit(8)
			}
			if req.Prompt == "badhex" {
				fmt.Println(`{"type":"token","id":42,"hex":"xx"}`)
				continue
			}
			for _, piece := range []string{"61e4", "bda0", "622123", "2378"} {
				fmt.Printf("{\"type\":\"token\",\"id\":123,\"hex\":\"%s\"}\n", piece)
				if req.Prompt == "busy" {
					time.Sleep(time.Minute)
				}
			}
			fmt.Println(`{"type":"done","prompt_tokens":10,"completion_tokens":4,"prompt_ns":1500,"decode_ns":3200,"reason":"length"}`)
		default:
			os.Exit(9)
		}
	}
	os.Exit(10)
}

func x90Child(t *testing.T, mode string) *x90Server {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestQwen4X90Helper$")
	cmd.Env = append(os.Environ(), "OLLAMA_TEST_X90_CHILD="+mode, "GORACE=atexit_sleep_ms=0")
	s, err := startX90("model", x90Short, cmd)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := s.Close(); err != nil {
			t.Error(err)
		}
		if !s.HasExited() {
			t.Error("child was not reaped")
		}
	})
	return s
}

func x90Loaded(t *testing.T) *x90Server {
	t.Helper()
	s := x90Child(t, "normal")
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	if _, err := s.Load(ctx, ml.SystemInfo{}, nil, false); err != nil {
		t.Fatal(err)
	}
	if err := s.WaitUntilRunning(ctx); err != nil {
		t.Fatal(err)
	}
	total, vram := s.MemorySize()
	if total != 42 || vram != 0 || s.Pid() <= 0 || s.GetPort() != 0 || s.ContextLength() != x90Short || s.ModelPath() != "model" {
		t.Fatal("incorrect runner accounting")
	}
	return s
}

func TestQwen4X90Protocol(t *testing.T) {
	t.Setenv("OLLAMA_QWEN4_MTP", "1")
	s := x90Loaded(t)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	req := ChatRequest{Messages: []api.Message{{Role: "system", Content: "answer"}, {Role: "user", Content: "你好\n世界"}}}
	prompt, err := s.ApplyChatTemplate(ctx, req)
	if err != nil || prompt != "<rendered>\n你好" {
		t.Fatalf("template: %q, %v", prompt, err)
	}
	text, err := s.Detokenize(ctx, []int{1, 2})
	if err != nil || text != "你好" {
		t.Fatalf("detokenize: %q, %v", text, err)
	}
	var response strings.Builder
	var done []ChatResponse
	err = s.Chat(ctx, req, func(r ChatResponse) {
		if r.Message.Role != "assistant" || !utf8.ValidString(r.Message.Content) {
			t.Errorf("invalid message %v", r.Message)
		}
		response.WriteString(r.Message.Content)
		if r.Done {
			done = append(done, r)
		}
	})
	if err != nil || response.String() != "a你b!##x" || len(done) != 1 {
		t.Fatalf("chat: %q %v, %v", response.String(), done, err)
	}
	last := done[0]
	if last.DoneReason != DoneReasonLength || last.EvalCount != 4 || last.PromptEvalCount != 10 || last.EvalDuration != 3200 || last.PromptEvalDuration != 1500 {
		t.Errorf("metrics: %+v", last)
	}
	t.Setenv("OLLAMA_QWEN4_MTP", "0")
	response.Reset()
	final := false
	err = s.Completion(ctx, CompletionRequest{Prompt: prompt, Options: &api.Options{NumPredict: 7, Stop: []string{"##"}}}, func(r CompletionResponse) {
		response.WriteString(r.Content)
		if r.Done {
			final = r.DoneReason == DoneReasonStop
			// GenerateHandler requests the tokenized context before it returns.
			tokens, e := s.Tokenize(ctx, prompt+response.String())
			if e != nil || !slices.Equal(tokens, []int{1, len(prompt + response.String())}) {
				t.Errorf("reentrant tokenize: %v, %v", tokens, e)
			}
		}
	})
	if err != nil || !final || response.String() != "a你b!" {
		t.Fatalf("completion: %q, %v, %v", response.String(), final, err)
	}
	if err := s.Close(); err != nil || s.Ping(ctx) == nil || !s.cmd.ProcessState.Success() {
		t.Fatalf("graceful quit: %v", err)
	}
}

func TestQwen4X90Startup(t *testing.T) {
	for _, mode := range []string{"bad", "long", "hang"} {
		t.Run(mode, func(t *testing.T) {
			s := x90Child(t, mode)
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			if mode == "hang" {
				t.Setenv("OLLAMA_LOAD_TIMEOUT", "100ms")
			}
			_, err := s.Load(ctx, ml.SystemInfo{}, nil, false)
			if mode == "hang" && !errors.Is(err, context.DeadlineExceeded) || mode != "hang" && !errors.Is(err, errX90Protocol) {
				t.Fatalf("unexpected startup error %v", err)
			}
		})
	}
}

func TestQwen4X90FailureRecovery(t *testing.T) {
	for _, mode := range []string{"failure", "malformed", "badhex", "exit"} {
		t.Run(mode, func(t *testing.T) {
			s := x90Loaded(t)
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			var err error
			if mode == "badhex" {
				err = s.Completion(ctx, CompletionRequest{Prompt: mode}, func(CompletionResponse) { t.Error("invalid token forwarded") })
			} else {
				_, err = s.Tokenize(ctx, mode)
			}
			if err == nil || strings.Contains(err.Error(), "private") {
				t.Fatalf("unexpected error: %v", err)
			}
			if mode == "failure" {
				if ids, e := s.Tokenize(ctx, "next"); e != nil || !slices.Equal(ids, []int{1, 4}) {
					t.Fatalf("following request: %v, %v", ids, e)
				}
			} else if s.Ping(ctx) == nil {
				t.Error("broken runner reusable")
			}
		})
	}
}

func TestQwen4X90CancelAndClose(t *testing.T) {
	for _, mode := range []string{"cancel", "close"} {
		t.Run(mode, func(t *testing.T) {
			s := x90Loaded(t)
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			started := make(chan struct{})
			ended := make(chan error, 1)
			go func() {
				ended <- s.Completion(ctx, CompletionRequest{Prompt: "busy"}, func(CompletionResponse) { close(started) })
			}()
			select {
			case <-started:
			case <-ctx.Done():
				t.Fatal("no first token")
			}
			queued, release := context.WithTimeout(ctx, 50*time.Millisecond)
			defer release()
			if _, err := s.Tokenize(queued, "queued"); !errors.Is(err, context.DeadlineExceeded) || s.Ping(ctx) != nil {
				t.Fatalf("waiting request disrupted active runner: %v", err)
			}
			if mode == "cancel" {
				cancel()
			} else if err := s.Close(); err != nil {
				t.Fatal(err)
			}
			select {
			case err := <-ended:
				if err == nil || mode == "cancel" && !errors.Is(err, context.Canceled) {
					t.Fatalf("wrong cancellation error: %v", err)
				}
			case <-time.After(2 * time.Second):
				t.Fatal("runner remained blocked")
			}
			if s.Ping(t.Context()) == nil {
				t.Fatal("interrupted stream reused")
			}
		})
	}
}

func TestQwen4X90RequestBounds(t *testing.T) {
	s := x90Loaded(t)
	for _, tc := range []struct {
		text   string
		status int
	}{
		{"context", 400},
		{strings.Repeat("x", x90MaxLine), 413},
	} {
		_, err := s.Tokenize(t.Context(), tc.text)
		var status api.StatusError
		if !errors.As(err, &status) || status.StatusCode != tc.status {
			t.Fatalf("expected HTTP %d, got %v", tc.status, err)
		}
	}
	if _, err := s.Tokenize(t.Context(), "recovered"); err != nil {
		t.Fatal(err)
	}
}

func TestQwen4X90Serialize(t *testing.T) {
	s := x90Loaded(t)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	var wg sync.WaitGroup
	for i := 1; i <= 12; i++ {
		wg.Go(func() {
			text := strings.Repeat("x", i*8192)
			ids, err := s.Tokenize(ctx, text)
			if err != nil || !slices.Equal(ids, []int{1, len(text)}) {
				t.Errorf("tokens: %v, %v", ids, err)
			}
		})
	}
	wg.Wait()
}
