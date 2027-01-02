package cmd

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/types/model"
)

func TestLauncherRunsEmbeddingModel(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			json.NewEncoder(w).Encode(api.ShowResponse{Capabilities: []model.Capability{model.CapabilityEmbedding}})
		case "/api/embed":
			var req api.EmbedRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Model != "embed" || req.Input != "hello" {
				t.Errorf("embedding request: %+v, %v", req, err)
			}
			json.NewEncoder(w).Encode(api.EmbedResponse{Embeddings: [][]float32{{0.25}}})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	w.WriteString("hello")
	w.Close()
	stdin := os.Stdin
	os.Stdin = r
	defer func() { os.Stdin = stdin }()
	root := NewCLI()
	root.SetContext(t.Context())
	out := captureStdout(t, func() { err = launchInteractiveModel(root, "embed") })
	if err != nil || !strings.Contains(out, "0.25") {
		t.Fatalf("launcher output %q, error %v", out, err)
	}
}

func BenchmarkHeadlessAgentStream(b *testing.B) {
	b.Chdir(b.TempDir())
	home := b.TempDir()
	b.Setenv("HOME", home)
	b.Setenv("USERPROFILE", home)
	b.Setenv("OLLAMA_NO_CLOUD", "true")
	const chunks = 8192
	const delta = "abcdefgh"
	chunk := `{"message":{"role":"assistant","content":"` + delta + `"}}` + "\n"
	stream := strings.Repeat(chunk, chunks) + `{"done":true}`
	want := strings.Repeat(delta, chunks) + "\n"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/chat":
			io.WriteString(w, stream)
		case "/api/ps":
			io.WriteString(w, "{}")
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	base, err := url.Parse(server.URL)
	if err != nil {
		b.Fatal(err)
	}
	client := api.NewClient(base, server.Client())
	cmd := NewCLI()
	cmd.SetContext(b.Context())
	info := &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}
	opts := runOptions{Model: "writer", Prompt: "hello"}
	b.ReportAllocs()
	b.SetBytes(int64(chunks * len(delta)))
	for b.Loop() {
		out := captureOutput(b, &os.Stdout, func() {
			err = runAgentSession(cmd, client, opts, info, "ask", nil)
		})
		if err != nil || out != want {
			b.Fatalf("got %d bytes, want %d, error: %v", len(out), len(want), err)
		}
	}
}

func TestHeadlessRunOutput(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	t.Setenv("OLLAMA_NO_CLOUD", "true")
	if err := os.WriteFile("input.txt", []byte("sample"), 0o600); err != nil {
		t.Fatal(err)
	}
	var verifications atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			json.NewEncoder(w).Encode(api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools, model.CapabilityThinking}})
		case "/api/ps":
			json.NewEncoder(w).Encode(api.ProcessResponse{})
		case "/api/generate":
			var req api.GenerateRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Prompt != "hello" || req.System != "" {
				t.Errorf("unexpected generate request: %+v, %v", req, err)
			}
			answer := "generated"
			if string(req.Format) == `"json"` {
				answer = `{"answer":1}`
			}
			json.NewEncoder(w).Encode(api.GenerateResponse{Thinking: "first"})
			json.NewEncoder(w).Encode(api.GenerateResponse{Thinking: " thought", Response: answer, Done: true})
		case "/api/chat":
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil || len(req.Tools) == 0 {
				t.Errorf("expected agent tools, got %d, %v", len(req.Tools), err)
			}
			last := req.Messages[len(req.Messages)-1]
			if last.Content == "verify" || last.Content == "correct" {
				args := api.NewToolCallFunctionArguments()
				args.Set("path", "input.txt")
				var calls []api.ToolCall
				for range 5 {
					calls = append(calls, api.ToolCall{Function: api.ToolCallFunction{Name: "read", Arguments: args}})
				}
				json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", ToolCalls: calls}})
				return
			}
			if last.Content == "test" || last.Content == "split" {
				text := "Running tests."
				if last.Content == "split" {
					for _, chunk := range []string{text, "\n", "\n"} {
						json.NewEncoder(w).Encode(api.ChatResponse{Message: api.Message{Role: "assistant", Content: chunk}})
					}
					text = ""
				}
				args := api.NewToolCallFunctionArguments()
				args.Set("command", "go test ./...")
				call := api.ToolCall{Function: api.ToolCallFunction{Name: (&tools.Bash{}).Name(), Arguments: args}}
				json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: text, ToolCalls: []api.ToolCall{call}}})
				return
			}
			if last.Content == "edit" {
				write, edit := api.NewToolCallFunctionArguments(), api.NewToolCallFunctionArguments()
				write.Set("path", "note.txt")
				write.Set("content", "old")
				edit.Set("path", "note.txt")
				edit.Set("edits", []any{map[string]any{"old_text": "old", "new_text": "new"}})
				json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{
					{Function: api.ToolCallFunction{Name: "write", Arguments: write}},
					{Function: api.ToolCallFunction{Name: "edit", Arguments: edit}},
				}}})
				return
			}
			if strings.HasPrefix(last.Content, "<harness-reminder>") {
				verifications.Add(1)
				text := "Verification complete."
				if slices.ContainsFunc(req.Messages, func(m api.Message) bool { return m.Role == "user" && m.Content == "correct" }) {
					text = "I missed a file."
				}
				json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: text}})
				return
			}
			json.NewEncoder(w).Encode(api.ChatResponse{Message: api.Message{Role: "assistant", Thinking: "first"}})
			json.NewEncoder(w).Encode(api.ChatResponse{Message: api.Message{Role: "assistant", Thinking: " thought\n", Content: "agent"}, Done: true, Metrics: api.Metrics{EvalCount: 1}})
		default:
			t.Errorf("unexpected request: %s", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)
	const thinking = "Thinking...\nfirst thought\n...done thinking.\n\n"
	for _, tc := range []struct {
		name, stdin string
		args        []string
		want        string
	}{
		{"single prompt", "", []string{"hello"}, thinking + "generated"},
		{"pipe", "hello", nil, thinking + "generated"},
		{"experimental without tools", "hello", []string{"-x"}, thinking + "generated"},
		{"plain JSON", "hello", []string{"--format", "json", "--hidethinking"}, `{"answer":1}`},
		{"agent", "", []string{"--auto", "-x", "hello"}, thinking + "agent"},
		{"agent pipe", "hello", []string{"-x", "--permission-mode", "ask", "--verbose"}, thinking + "agent"},
		{"agent hidden", "hello", []string{"-x", "--yolo", "--think", "--hidethinking", "--verbose"}, "agent"},
		{"verify", "verify", []string{"-x", "--auto", "--x-auto-verify", "--hidethinking"}, "agent"},
		{"correction", "correct", []string{"-x", "--permission-mode", "ask", "--x-auto-verify", "--hidethinking"}, "agent\n\nI missed a file."},
		{"split newlines before tool", "split", []string{"-x", "--permission-mode", "ask", "--hidethinking"}, "Running tests.\n\nagent"},
		{"ask skips", "test", []string{"-x", "--permission-mode", "ask", "--hidethinking"}, "Running tests.\n\nagent"},
		{"auto skips without a reviewer", "test", []string{"-x", "--auto", "--hidethinking"}, "Running tests.\n\nagent"},
		{"ask prints edits", "edit", []string{"-x", "--permission-mode", "ask", "--hidethinking"}, "agent"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			verifications.Store(0)
			cmd, _, err := NewCLI().Find([]string{"run"})
			if err != nil {
				t.Fatal(err)
			}
			cmd.SetContext(t.Context())
			if err := cmd.ParseFlags(append([]string{"writer"}, tc.args...)); err != nil {
				t.Fatal(err)
			}
			r, w, err := os.Pipe()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			w.WriteString(tc.stdin)
			w.Close()
			stdin := os.Stdin
			os.Stdin = r
			defer func() { os.Stdin = stdin }()
			var out string
			diagnostics := captureStderr(t, func() {
				out = captureStdout(t, func() { err = RunHandler(cmd, cmd.Flags().Args()) })
			})
			if err != nil || strings.TrimSpace(out) != tc.want || strings.Contains(diagnostics, "first thought") {
				t.Fatalf("stdout %q, stderr %q, error %v", out, diagnostics, err)
			}
			if strings.Contains(diagnostics, "Skipped: go test ./... (") != (tc.stdin == "test" || tc.stdin == "split") {
				t.Fatalf("skipped calls on stderr: %q", diagnostics)
			}
			if strings.Contains(diagnostics, "Wrote: note.txt\nEdited: note.txt\n") != (tc.stdin == "edit") {
				t.Fatalf("edits on stderr: %q", diagnostics)
			}
			if cmd.Flags().Changed("verbose") && !strings.Contains(diagnostics, "eval count:") {
				t.Fatalf("missing metrics on stderr: %q", diagnostics)
			}
			if cmd.Flags().Changed("x-auto-verify") && verifications.Load() != 1 {
				t.Fatalf("expected one verification, got %d", verifications.Load())
			}
		})
	}
	t.Run("requires an explicit tool mode", func(t *testing.T) {
		cmd, _, err := NewCLI().Find([]string{"run"})
		if err != nil {
			t.Fatal(err)
		}
		cmd.SetContext(t.Context())
		if err := cmd.ParseFlags([]string{"writer", "-x", "--x-auto-verify", "verify"}); err != nil {
			t.Fatal(err)
		}
		if err := RunHandler(cmd, cmd.Flags().Args()); err == nil || !strings.Contains(err.Error(), "enable tools") {
			t.Fatalf("one-shot verification changed permissions: %v", err)
		}
	})
	t.Run("home folder", func(t *testing.T) {
		for home, want := range map[string]string{dir: "in your home directory", filepath.Join(dir, "users", "me"): "in a directory containing your home directory"} {
			t.Setenv("HOME", home)
			t.Setenv("USERPROFILE", home)
			cmd, _, err := NewCLI().Find([]string{"run"})
			if err != nil {
				t.Fatal(err)
			}
			cmd.SetContext(t.Context())
			if err := cmd.ParseFlags([]string{"writer", "-x", "--permission-mode", "ask", "hello"}); err != nil {
				t.Fatal(err)
			}
			if err := RunHandler(cmd, cmd.Flags().Args()); err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("home %s: got %v, want %q", home, err, want)
			}
		}
	})
	t.Run("save", func(t *testing.T) {
		client, err := api.ClientFromEnvironment()
		if err != nil {
			t.Fatal(err)
		}
		s := taskSession{
			client: client, dir: dir, opts: runOptions{Model: "writer"}, autoVerify: true, window: 8192,
			info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}},
		}
		s.setMode("ask")
		for _, prompt := range []string{"verify", "correct"} {
			if _, err := executeTask(t.Context(), &s, prompt); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := executeTask(t.Context(), &s, "/save"); err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile("chat.json")
		var req api.ChatRequest
		if err != nil || json.Unmarshal(data, &req) != nil {
			t.Fatalf("reading saved chat: %v\n%s", err, data)
		}
		var exchange []string
		for _, msg := range req.Messages {
			if msg.Role == "user" || msg.Role == "assistant" && len(msg.ToolCalls) == 0 {
				exchange = append(exchange, msg.Content)
			}
		}
		if !slices.Equal(exchange, []string{"verify", "agent", "correct", "agent", "I missed a file."}) {
			t.Fatalf("unexpected saved chat: %q", exchange)
		}
	})
}

func TestAgentSessionCompatibility(t *testing.T) {
	chat := &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}
	for _, tt := range []struct {
		name string
		tty  bool
		opts runOptions
		info *api.ShowResponse
		want bool
	}{
		{"terminal prompt", true, runOptions{Prompt: "review this"}, chat, true},
		{"terminal without a prompt", true, runOptions{}, chat, true},
		{"redirected empty input", false, runOptions{}, chat, false},
		{"redirected prompt", false, runOptions{Prompt: "hello"}, chat, true},
		{"structured", true, runOptions{Format: "json"}, chat, true},
		{"custom schema", true, runOptions{Format: `{"type":"object"}`}, chat, false},
		{"keepalive", true, runOptions{KeepAlive: &api.Duration{Duration: time.Minute}}, chat, false},
		{"runner", true, runOptions{Runner: "mlx"}, chat, false},
		{"saved conversation", true, runOptions{}, &api.ShowResponse{Capabilities: chat.Capabilities, Messages: []api.Message{{Role: "user", Content: "hello"}}}, true},
		{"missing audio file", true, runOptions{MultiModal: true, Prompt: "transcribe ./note.wav"}, chat, true},
		{"without tools", true, runOptions{}, &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion}}, true},
		{"plain audio terminal", true, runOptions{}, &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityAudio}}, false},
		{"model-specific thinking", true, runOptions{Think: &api.ThinkValue{Value: "future"}}, chat, false},
		{"without completion", true, runOptions{}, &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityTools}}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := useAgentSession(tt.tty, tt.opts, tt.info); got != tt.want {
				t.Fatalf("task session = %t, want %t", got, tt.want)
			}
		})
	}
}

func TestAgentThinkingDispatch(t *testing.T) {
	chat := &api.ShowResponse{
		Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityThinking},
		Thinking:     &model.Thinking{Values: []any{false, "none", "high", "max", "future"}, Default: "high"},
	}
	for _, tc := range []struct {
		value any
		want  bool
	}{
		{"none", true}, {"max", true}, {"future", true}, {true, true}, {false, true}, {"low", false},
	} {
		opts := runOptions{Think: &api.ThinkValue{Value: tc.value}}
		if useAgentSession(true, opts, chat) != tc.want {
			t.Errorf("unexpected dispatch for --think=%v", tc.value)
		}
	}
	chat.Thinking = nil
	if !useAgentSession(true, runOptions{Think: &api.ThinkValue{Value: "high"}}, chat) {
		t.Error("old server no longer accepts explicit level")
	}
}

func TestSmallModelHasNoDefaultReviewer(t *testing.T) {
	s := taskSession{opts: runOptions{Model: "gemma4:e2b"}, info: &api.ShowResponse{
		Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools},
		ModelInfo:    map[string]any{"general.parameter_count": float64(5_201_169_991)},
	}}
	s.setMode("auto")
	for _, allocation := range []int{0, 128 << 10} {
		s.setAllocation(allocation)
		state := s.state()
		if state.ReviewerPending || state.Reviewer != "" {
			t.Errorf("allocation %d: reviewer = %q, pending = %v", allocation, state.Reviewer, state.ReviewerPending)
		}
	}
}

func TestLocalTurnRefreshesRunnerAllocation(t *testing.T) {
	for _, tc := range []struct {
		name, selectCmd, override string
		before, after             int
		reviewer                  string
	}{
		{"smaller runner", "", "", 128 << 10, 64 << 10, ""},
		{"return via model", "/model", "", 4096, 128 << 10, "writer"},
		{"independent reviewer", "", "checker", 128 << 10, 64 << 10, "checker"},
		{"evicted", "", "", 128 << 10, 0, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			info := api.ShowResponse{
				Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools},
				ModelInfo:    map[string]any{"general.parameter_count": 32e9},
			}
			var allocation atomic.Int32
			allocation.Store(int32(tc.before))
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/show":
					json.NewEncoder(w).Encode(info)
				case "/api/ps":
					json.NewEncoder(w).Encode(api.ProcessResponse{Models: []api.ProcessModelResponse{
						{Name: "writer:latest", ContextLength: int(allocation.Load())},
					}})
				case "/api/chat":
					allocation.Store(int32(tc.after))
					json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "ok"}})
				default:
					t.Errorf("unexpected request to %s", r.URL.Path)
					http.NotFound(w, r)
				}
			}))
			defer server.Close()
			base, _ := url.Parse(server.URL)
			ctx := t.Context()
			s := taskSession{client: api.NewClient(base, server.Client()), sessionCtx: ctx, dir: t.TempDir(), override: tc.override}
			s.setMode("auto")
			s.selectModel(ctx, "writer", &info, true)
			s.checkAllocation(ctx)
			if tc.selectCmd != "" {
				for _, cmd := range []string{"/model other", tc.selectCmd + " writer"} {
					if _, err := executeTask(ctx, &s, cmd); err != nil {
						t.Fatal(err)
					}
				}
			}
			reply, err := executeTask(ctx, &s, "plain message")
			if err != nil {
				t.Fatal(err)
			}
			if reply.State.Context != tc.before || reply.RefreshAllocation == nil {
				t.Fatalf("expected an asynchronous refresh from %d, got %d", tc.before, reply.State.Context)
			}
			commit := reply.RefreshAllocation(ctx)
			if s.window != tc.before {
				t.Fatal("lookup modified the session before the UI committed it")
			}
			state := commit()
			if state.Reviewer != tc.reviewer || tc.after > 0 && state.Context != tc.after {
				t.Fatalf("context = %d, reviewer = %q", state.Context, state.Reviewer)
			}
			s.info, s.window = &api.ShowResponse{}, 1 // Another model was picked meanwhile.
			if state := commit(); state.Context != 1 {
				t.Fatalf("that one got a context of %d", state.Context)
			}
		})
	}
}

// The model loads while the person types. A message that comes first doesn't stop that.
func TestLoadModelAtStart(t *testing.T) {
	for _, early := range []bool{false, true} {
		loading, release := make(chan struct{}), make(chan struct{})
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/api/ps" {
				json.NewEncoder(w).Encode(api.ProcessResponse{Models: []api.ProcessModelResponse{{Name: "writer:latest", Model: "writer:latest", ContextLength: 8192, ExpiresAt: time.Now().Add(time.Hour)}}})
				return
			}
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil || r.URL.Path != "/api/chat" || req.Model != "writer" || len(req.Messages) != 0 || len(req.Tools) != 1 {
				t.Errorf("%s %+v, %v", r.URL.Path, req, err)
			}
			close(loading)
			select {
			case <-release:
				json.NewEncoder(w).Encode(api.ChatResponse{Done: true})
			case <-r.Context().Done():
				t.Error("the load was given up")
			}
		}))
		base, _ := url.Parse(server.URL)
		info := &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}
		s := taskSession{client: api.NewClient(base, server.Client()), sessionCtx: t.Context(), info: info}
		s.opts.Model = "writer"
		ctx, message := context.WithCancel(t.Context())
		commit := make(chan func() chatui.SessionState, 1)
		go func() { commit <- s.loadModel()(ctx) }()
		if <-loading; early {
			message()
			time.Sleep(50 * time.Millisecond)
		}
		close(release)
		if state := (<-commit)(); state.Loaded == early {
			t.Errorf("early message %v: loaded = %v", early, state.Loaded)
		}
		message()
		server.Close()
	}
	if s := (&taskSession{cloud: true}); s.loadModel() != nil {
		t.Error("loads a cloud model")
	}
}

func TestLocalAccountDiscovery(t *testing.T) {
	for _, tc := range []struct {
		name                      string
		status, account           int
		disabled, off, cloud, web bool
	}{
		{name: "signed in", status: http.StatusOK, account: http.StatusOK, cloud: true, web: true},
		{name: "status failed", status: http.StatusServiceUnavailable},
		{name: "cloud disabled", status: http.StatusOK, disabled: true},
		{name: "identity failed", status: http.StatusOK, account: http.StatusServiceUnavailable, cloud: true},
		{name: "newer web preference", status: http.StatusOK, account: http.StatusOK, off: true, cloud: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_NO_CLOUD", "false")
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/status":
					w.WriteHeader(tc.status)
					var status api.StatusResponse
					status.Cloud.Disabled = tc.disabled
					json.NewEncoder(w).Encode(status)
				case "/api/me":
					if tc.account == 0 {
						t.Error("checked identity without cloud access")
						http.Error(w, "disabled", http.StatusForbidden)
						return
					}
					w.WriteHeader(tc.account)
					json.NewEncoder(w).Encode(api.UserResponse{Name: "tester"})
				case "/api/tags", "/api/experimental/model-recommendations":
					json.NewEncoder(w).Encode(api.ListResponse{})
				default:
					t.Errorf("unexpected request to %s", r.URL.Path)
				}
			}))
			defer server.Close()
			base, _ := url.Parse(server.URL)
			s := taskSession{sessionCtx: t.Context(), client: api.NewClient(base, server.Client()), info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}}
			commit := s.discoverAccount()(t.Context())
			if s.web || s.cloudEnabled {
				t.Fatal("background lookup mutated session before commit")
			}
			if tc.off {
				if _, err := executeTask(t.Context(), &s, "/web off"); err != nil {
					t.Fatal(err)
				}
			}
			commit()
			if s.modelRefresh != nil {
				<-s.modelRefresh.ready
			}
			session, _ := s.core()
			if s.cloudEnabled != tc.cloud || slices.Contains(session.Tools.Names(), "web_search") != tc.web || slices.Contains(session.Tools.Names(), "web_fetch") != tc.web {
				t.Fatalf("cloud %v, tools %v", s.cloudEnabled, session.Tools.Names())
			}
		})
	}
}
