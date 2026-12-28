package tools

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestBashKeepsSessionWorkingDir(t *testing.T) {
	root := t.TempDir()
	subdir := filepath.Join(root, "sub")
	if err := os.Mkdir(subdir, 0o755); err != nil {
		t.Fatal(err)
	}

	result, err := (&Bash{}).Execute(context.Background(), agent.ToolContext{WorkingDir: root}, map[string]any{
		"command": shellTestCommand("cd sub && pwd", "Set-Location sub; Get-Location"),
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.WorkingDir != "" {
		t.Fatalf("shell moved the session to %s", result.WorkingDir)
	}
	if !strings.Contains(result.Content, "sub") {
		t.Fatalf("content = %q, want pwd output", result.Content)
	}
}

func TestBashBoundsOutputWhileRunning(t *testing.T) {
	result, err := (&Bash{}).Execute(context.Background(), agent.ToolContext{WorkingDir: t.TempDir()}, map[string]any{
		"command": shellTestCommand("yes x | head -c 70000", "[Console]::Out.Write(('x' * 70000))"),
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(result.Content, "[stdout truncated: showing first ~") || !strings.Contains(result.Content, "omitted ~") || !strings.Contains(result.Content, " tokens.]") {
		t.Fatalf("content = %q, want stdout truncation marker", result.Content)
	}
	if count, want := strings.Count(result.Content, "x"), shellTestCapturedXCount(); count != want {
		t.Fatalf("captured x count = %d, want %d", count, want)
	}
	if len(result.Content) > maxBashOutputBytes+200 {
		t.Fatalf("content length = %d, want bounded output", len(result.Content))
	}
}

func TestBoundedOutputStreamsCompleteRunes(t *testing.T) {
	var chunks []string
	out := boundedOutput{
		Limit: len("a界b") + 1,
		emit:  func(s string) { chunks = append(chunks, s) },
	}

	// The write boundary splits the first 界 and the byte limit splits the second.
	p := []byte("a界b界")
	out.Write(p[:2])
	out.Write(p[2:])
	if want := []string{"a", "界b"}; !slices.Equal(chunks, want) {
		t.Fatalf("live output = %q, want %q", chunks, want)
	}
}

func TestBoundedOutputTruncatesAtUTF8Boundary(t *testing.T) {
	var out boundedOutput
	out.Limit = len([]byte("abc")) + 1

	if _, err := out.Write([]byte("abcédef")); err != nil {
		t.Fatal(err)
	}
	content := out.String("stdout")
	if !utf8.ValidString(content) {
		t.Fatalf("content is not valid UTF-8: %q", content)
	}
	if strings.ContainsRune(content, utf8.RuneError) {
		t.Fatalf("content contains replacement rune: %q", content)
	}
	if !strings.HasPrefix(content, "abc\n\n[stdout truncated:") {
		t.Fatalf("content = %q, want complete ASCII prefix and truncation marker", content)
	}
}

func TestBoundedOutputKeepsCompleteUTF8AtBoundary(t *testing.T) {
	var out boundedOutput
	out.Limit = 6 // five bytes in the head, one in the tail

	if _, err := out.Write([]byte("abcédef")); err != nil {
		t.Fatal(err)
	}
	if content := out.String("stdout"); !strings.HasPrefix(content, "abcé\n\n[stdout truncated:") || !strings.HasSuffix(content, "f") {
		t.Fatalf("content = %q, want complete UTF-8 prefix", content)
	}
}

func TestBoundedOutputKeepsLastBytesAcrossWrites(t *testing.T) {
	for _, data := range []string{"FAIL", "éOK", "界OK"} {
		var live strings.Builder
		out := boundedOutput{Limit: 16, emit: func(chunk string) { live.WriteString(chunk) }}
		for _, chunk := range []string{"first line!\n", strings.Repeat("x", 51), data[:1], data[1:]} {
			out.Write([]byte(chunk))
		}
		got := out.String("stderr")
		if !utf8.ValidString(got) || !strings.HasPrefix(got, "first line!\n") || !strings.HasSuffix(got, "\n\n"+strings.TrimPrefix(data, "界")) {
			t.Errorf("unexpected head or tail for %q: %q", data, got)
		}
		if live.Len() != out.Limit || out.Len() != 63+len(data) {
			t.Fatalf("live = %d, total = %d", live.Len(), out.Len())
		}
	}
}

func TestBoundedOutputTrimsTrailingPartialUTF8(t *testing.T) {
	var out boundedOutput
	out.Limit = 4

	if _, err := out.Write([]byte{'a', 'b', 'c', 0xc3}); err != nil {
		t.Fatal(err)
	}
	if _, err := out.Write([]byte{0xa9}); err != nil {
		t.Fatal(err)
	}
	if content := out.String("stdout"); !utf8.ValidString(content) || !strings.HasPrefix(content, "abc\n\n[stdout truncated:") {
		t.Fatalf("content = %q, want valid UTF-8 with partial suffix trimmed", content)
	}
}

func TestUTF8SafePrefixRejectsMalformedLeadByte(t *testing.T) {
	input := []byte{'a', 0xc0, 0x80, 'b'}
	if got := utf8SafePrefixLen(input); got != 1 {
		t.Fatalf("safe prefix length = %d, want 1", got)
	}
}

func TestBoundedOutputDropsMalformedUTF8(t *testing.T) {
	var out boundedOutput
	out.Limit = 4

	if _, err := out.Write([]byte{'a', 0xc0, 0x80, 'b'}); err != nil {
		t.Fatal(err)
	}
	content := out.String("stdout")
	if !utf8.ValidString(content) {
		t.Fatalf("content is not valid UTF-8: %q", content)
	}
	if strings.ContainsRune(content, utf8.RuneError) {
		t.Fatalf("content contains replacement rune: %q", content)
	}
	if !strings.HasPrefix(content, "a\n\n[stdout truncated:") {
		t.Fatalf("content = %q, want valid prefix and truncation marker", content)
	}
}

func TestBashToolOutcomes(t *testing.T) {
	for _, tt := range []struct {
		name, command string
		status        agent.ToolStatus
		want          string
	}{
		{"success", "echo hello", agent.ToolStatusDone, "hello"},
		{"failed", "echo before; exit 7", agent.ToolStatusFailed, "before"},
		{"canceled", "echo unreachable", agent.ToolStatusSkipped, "canceled"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			bash := &Bash{}
			args := api.NewToolCallFunctionArguments()
			args.Set("command", tt.command)
			call := api.ToolCall{ID: "shell-1", Function: api.ToolCallFunction{Name: bash.Name(), Arguments: args}}
			client := &scriptedToolClient{responses: [][]api.ChatResponse{
				{{Done: true, Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{call}}}},
				{{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}},
			}}
			var finished *agent.ToolFinished
			sink := agent.EventSinkFunc(func(event agent.Event) error {
				switch data := event.Payload.(type) {
				case *agent.ToolStarted:
					if tt.status == agent.ToolStatusSkipped {
						cancel()
					}
				case *agent.ToolFinished:
					finished = data
				}
				return nil
			})
			s := agent.Session{
				Client:        client,
				WorkingDir:    t.TempDir(),
				Tools:         &agent.Registry{},
				ApprovalState: &agent.ApprovalState{},
				EventSinks:    []agent.EventSink{sink},
			}
			s.ApprovalState.GrantAll()
			s.Tools.Register(bash)
			result, err := s.Run(ctx, agent.RunOptions{Model: "test", NewMessages: []api.Message{{Role: "user", Content: "run"}}})
			if err != nil || finished == nil || finished.ToolStatus != tt.status || !strings.Contains(finished.Content, tt.want) {
				t.Fatalf("finished = %+v, err = %v", finished, err)
			}
			if tt.status == agent.ToolStatusFailed && (!strings.Contains(finished.Error, "7") || !strings.Contains(finished.Content, "7")) {
				t.Fatalf("missing exit code: %+v", finished)
			}
			if len(result.Messages) < 3 || result.Messages[2].ToolCallID != call.ID || result.Messages[2].Content != finished.Content {
				t.Fatalf("history did not preserve tool result: %#v", result.Messages)
			}
		})
	}
}

func TestBashReportsTimeout(t *testing.T) {
	ctx, cancel := context.WithDeadline(t.Context(), time.Now().Add(-time.Second))
	defer cancel()
	_, err := (&Bash{}).Execute(ctx, agent.ToolContext{WorkingDir: t.TempDir()}, map[string]any{"command": "echo unreachable", "timeout": 900})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("timeout = %v", err)
	}
}

func TestBashTimeoutOption(t *testing.T) {
	bash := &Bash{}
	schema := bash.Schema()
	prop, ok := schema.Parameters.Properties.Get("timeout")
	if !ok || !strings.Contains(prop.Description, "seconds") || len(schema.Parameters.Required) != 1 {
		t.Fatalf("timeout must be optional with explicit units: %+v", schema.Parameters)
	}
	dir := t.TempDir()
	result, err := bash.Execute(t.Context(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"command": shellTestCommand("echo started; sleep 5", "Write-Output started; Start-Sleep -Seconds 5"),
		"timeout": float64(1),
	})
	if !errors.Is(err, context.DeadlineExceeded) || !strings.Contains(err.Error(), "1s") {
		t.Fatalf("expected a 1s timeout, got %v", err)
	}
	if runtime.GOOS != "windows" && !strings.Contains(result.Content, "started") {
		t.Fatalf("lost output before timeout: %q", result.Content)
	}
	for _, invalid := range []any{0, -1, 901, 1.5, true, nil, "", "5m"} {
		args := map[string]any{"command": "echo ran > marker", "timeout": invalid}
		_, err := bash.Execute(t.Context(), agent.ToolContext{WorkingDir: dir}, args)
		if err == nil || !strings.Contains(err.Error(), "timeout") || bash.ApprovalScopeIn(args, dir) != "" {
			t.Fatalf("invalid timeout %#v was accepted or grantable: %v", invalid, err)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "marker")); !os.IsNotExist(err) {
		t.Fatalf("unexpected command side effect: %v", err)
	}
}

func TestBashGrantIncludesEffectiveTimeout(t *testing.T) {
	bash := &Bash{}
	dir := t.TempDir()
	args := map[string]any{"command": "go test ./..."}
	base := bash.ApprovalScopeIn(args, dir)
	args["timeout"] = 180
	if bash.ApprovalScopeIn(args, dir) != base {
		t.Fatal("explicit default should use the same grant")
	}
	args["timeout"] = 900
	long := bash.ApprovalScopeIn(args, dir)
	if long == "" || long == base {
		t.Fatal("longer timeout must require a new grant")
	}
	args["timeout"] = "900"
	if bash.ApprovalScopeIn(args, dir) != long {
		t.Fatal("equivalent timeouts should use the same grant")
	}
}

func TestRejectUnsafeShellCommand(t *testing.T) {
	tests := []struct {
		name    string
		command string
		wantErr bool
	}{
		{name: "rm root", command: "rm -rf /", wantErr: true},
		{name: "sudo rm root", command: "sudo rm -rf -- /", wantErr: true},
		{name: "rm home", command: "rm -fr $HOME", wantErr: true},
		{name: "rm root wildcard", command: "rm -rf /*", wantErr: true},
		{name: "rm system subdir", command: "rm -rf /etc/ssh", wantErr: true},
		{name: "rm cwd", command: "rm -rf .", wantErr: true},
		{name: "powershell remove root", command: `Remove-Item -Recurse -Force C:\`, wantErr: true},
		{name: "powershell remove system subdir", command: `Remove-Item -Recurse -Force C:\Windows\Temp`, wantErr: true},
		{name: "ssh private key", command: "cat ~/.ssh/id_rsa", wantErr: true},
		{name: "aws credentials", command: "Get-Content $HOME/.aws/credentials", wantErr: true},
		{name: "shadow", command: "head /etc/shadow", wantErr: true},
		{name: "netrc", command: "cat ~/.netrc", wantErr: true},
		{name: "docker config", command: "cat ~/.docker/config.json", wantErr: true},
		{name: "gnupg dir", command: "cat ~/.gnupg/private-keys-v1.d/key", wantErr: true},
		{name: "gh hosts", command: "cat ~/.config/gh/hosts.yml", wantErr: true},
		{name: "ssh config", command: "cat ~/.ssh/config", wantErr: true},
		{name: "printenv dump", command: "printenv", wantErr: false},
		{name: "delete build dir", command: "rm -rf build", wantErr: false},
		{name: "read project file", command: "cat README.md", wantErr: false},
		{name: "mention key text", command: "rg id_rsa docs", wantErr: false},
		{name: "env example", command: "cat .env.example", wantErr: false},
		{name: "rm build then unrelated tilde path", command: "rm -rf build && echo ~/.ssh/config", wantErr: false},
		{name: "rm build then unrelated slash path", command: "rm -rf build; cat /etc/passwd", wantErr: false},
		{name: "rm build then unrelated star glob", command: "rm -rf build && ls *.go", wantErr: false},
		{name: "rm multiple targets one unsafe", command: "rm -rf build /etc", wantErr: true},
		{name: "rm unsafe then safe piped", command: "rm -rf / | tee log", wantErr: true},
		{name: "rm unsafe via command substitution", command: "rm -rf $(echo /)", wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := rejectUnsafeShellCommand(tt.command)
			if tt.wantErr && err == nil {
				t.Fatal("expected unsafe command to be rejected")
			}
			if !tt.wantErr && err != nil {
				t.Fatalf("command rejected: %v", err)
			}
		})
	}
}

func TestBashRejectsUnsafeCommandBeforeExecution(t *testing.T) {
	_, err := (&Bash{}).Execute(context.Background(), agent.ToolContext{WorkingDir: t.TempDir()}, map[string]any{
		"command": "rm -rf /",
	})
	if err == nil || !strings.Contains(err.Error(), "refusing to run unsafe command") {
		t.Fatalf("err = %v, want unsafe command rejection", err)
	}
}

func shellTestCommand(unix, windows string) string {
	if runtime.GOOS == "windows" {
		return windows
	}
	return unix
}

func shellTestCapturedXCount() int {
	if runtime.GOOS == "windows" {
		return maxBashOutputBytes
	}
	return maxBashOutputBytes / 2
}

func TestBashApprovalScopeInIncludesWorkingDir(t *testing.T) {
	dir := t.TempDir()
	root, err := workingDirAbs(dir)
	if err != nil {
		t.Fatal(err)
	}
	bash := &Bash{}
	if got, want := bash.ApprovalScopeIn(map[string]any{"command": " pwd "}, dir), bash.Name()+"\x00"+root+"\x00pwd"; got != want {
		t.Fatalf("scope = %q, want %q", got, want)
	}
	if got, want := bash.ApprovalScopeIn(map[string]any{}, dir), ""; got != want {
		t.Fatalf("empty command scope = %q, want %q", got, want)
	}
}
