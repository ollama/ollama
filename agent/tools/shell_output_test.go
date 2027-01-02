package tools

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
)

func TestShellLogAccess(t *testing.T) {
	var outputs ShellOutputs
	t.Cleanup(outputs.Close)
	ctx := agent.ToolContext{WorkingDir: t.TempDir(), OutputLimit: 10}
	bash := &Bash{Outputs: &outputs}
	result, err := bash.Execute(t.Context(), ctx, map[string]any{
		"command": shellTestCommand("echo first; echo 'failed check' >&2; exit 7", "echo first; [Console]::Error.WriteLine('failed check'); exit 7"),
	})
	if err == nil || len(outputs.files) != 1 || !strings.Contains(result.Content, outputs.files[0].file.Name()) {
		t.Fatalf("expected a log for the failed command, got %q, %v", result.Content, err)
	}
	path := outputs.files[0].file.Name()
	info, err := os.Stat(path)
	if err != nil || runtime.GOOS != "windows" && info.Mode().Perm()&0o077 != 0 {
		t.Fatalf("log is not private: %v, %v", info, err)
	}
	read := &Read{Outputs: &outputs}
	args := map[string]any{"path": path}
	if read.RequiresApproval(args, ctx.WorkingDir) {
		t.Fatal("read of this session's own log needed approval")
	}
	got, err := read.Execute(t.Context(), ctx, args)
	if err != nil || !strings.Contains(got.Content, "first") || !strings.Contains(got.Content, "failed check") {
		t.Fatalf("expected stdout and stderr, got %q, %v", got.Content, err)
	}
	other := &Read{Outputs: &ShellOutputs{}}
	if !other.RequiresApproval(args, ctx.WorkingDir) {
		t.Fatal("another session trusted this log")
	}
	if _, err := other.Execute(t.Context(), ctx, args); err == nil {
		t.Fatal("another session could read the log")
	}

	cmd := shellTestCommand("grep failed ", "Select-String failed ") + `"` + path + `"`
	calls := []agent.ApprovalToolCall{{ToolName: bash.Name(), Args: map[string]any{"command": cmd}}}
	if !bash.RequiresApproval(calls[0].Args, ctx.WorkingDir) || !slices.Equal(outputs.Referenced(calls), []string{path}) {
		t.Fatal("expected a reviewed shell command with the exact log path")
	}
	if len(outputs.Referenced([]agent.ApprovalToolCall{{ToolName: bash.Name(), Args: map[string]any{"command": "cat " + path + ".other"}}})) != 0 {
		t.Fatal("similar filenames should receive no special review instructions")
	}
	if got, err := bash.Execute(t.Context(), agent.ToolContext{WorkingDir: ctx.WorkingDir}, calls[0].Args); err != nil || !strings.Contains(got.Content, "failed check") {
		t.Fatalf("search failed: %q, %v", got.Content, err)
	}
	outputs.Close()
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("session exit kept log: %v", err)
	}
}

func TestShellLogReplacement(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("cannot unlink an open log on Windows")
	}
	var outputs ShellOutputs
	defer outputs.Close()
	path := captureLog(t, &outputs, "original").path
	read := &Read{Outputs: &outputs}
	args := map[string]any{"path": path}
	dir := t.TempDir()
	if read.RequiresApproval(args, dir) {
		t.Fatal("expected a trusted log before replacement")
	}
	alias := filepath.Join(dir, "alias")
	if err := os.Symlink(path, alias); err != nil {
		t.Fatal(err)
	}
	if !read.RequiresApproval(map[string]any{"path": alias}, dir) {
		t.Fatal("log trust bypassed the exact path check")
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(t.TempDir(), "unrelated")
	if err := os.WriteFile(target, []byte("unrelated data"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, path); err != nil {
		t.Fatal(err)
	}
	defer os.Remove(path)
	if !read.RequiresApproval(args, dir) {
		t.Fatal("replacement inherited trusted status")
	}
	call := agent.ApprovalToolCall{ToolName: shellToolName(), Args: map[string]any{"command": "cat " + path}}
	if paths := outputs.Referenced([]agent.ApprovalToolCall{call}); len(paths) != 0 {
		t.Fatal("replacement was presented to the reviewer as a session log")
	}
	if _, err := read.Execute(t.Context(), agent.ToolContext{WorkingDir: dir}, args); err == nil {
		t.Fatal("read accepted a replaced log")
	}
	outputs.Clear()
	if _, err := os.Lstat(path); err != nil {
		t.Fatalf("cleanup touched the replacement: %v", err)
	}
}

func captureLog(t *testing.T, outputs *ShellOutputs, parts ...string) logSummary {
	t.Helper()
	l := shellLog{outputs: outputs, threshold: 1}
	for _, part := range parts {
		l.Write([]byte(part))
	}
	summary := l.finish()
	if summary.path == "" {
		t.Fatal("expected a saved log")
	}
	return summary
}

func TestShellOutputSharedBudget(t *testing.T) {
	outputs := ShellOutputs{budget: 16}
	defer outputs.Close()
	dir := t.TempDir()
	bash := &Bash{Outputs: &outputs}
	read := &Read{Outputs: &outputs}
	first := captureLog(t, &outputs, "first!")
	second := captureLog(t, &outputs, "second\r\n")
	dup := captureLog(t, &outputs, "sec", "ond\r", "\n")
	if dup.path != second.path || outputs.used != 14 || len(outputs.files) != 2 {
		t.Fatal("duplicate near the limit used storage or evicted a log")
	}
	third := captureLog(t, &outputs, "hi")
	result, err := bash.Execute(t.Context(), agent.ToolContext{WorkingDir: dir, OutputLimit: 1}, map[string]any{
		"command": `cat "` + second.path + `"`,
	})
	if err != nil || !strings.Contains(result.Content, second.path) || outputs.used != 16 || len(outputs.files) != 3 {
		t.Fatalf("cat at full capacity did not reuse its source: %q, %v, %d files, %d bytes", result.Content, err, len(outputs.files), outputs.used)
	}
	if _, err := os.Stat(first.path); err != nil {
		t.Fatal("duplicate evicted an unrelated file")
	}
	fourth := captureLog(t, &outputs, "latest")
	if _, err := os.Stat(first.path); !os.IsNotExist(err) || outputs.used != 16 {
		t.Fatalf("expected only the oldest log to be evicted: %v, %d bytes", err, outputs.used)
	}
	if !read.RequiresApproval(map[string]any{"path": first.path}, dir) {
		t.Fatal("evicted path is still trusted")
	}
	for _, path := range []string{second.path, third.path, fourth.path} {
		if read.RequiresApproval(map[string]any{"path": path}, dir) {
			t.Fatal("lost a retained log", path)
		}
	}
}

func TestShellLogPartialAndComplete(t *testing.T) {
	outputs := ShellOutputs{budget: 8}
	defer outputs.Close()
	first := captureLog(t, &outputs, "a\r", "\nbb\n", "cc", "d\ne")
	if got := first.notice(); !strings.Contains(got, "4 lines, 11 bytes emitted") || !strings.Contains(got, "3 lines, 8 bytes (last line cut)") ||
		!strings.Contains(got, "end=3") {
		t.Fatalf("bad partial log metadata: %s", got)
	}
	if data, err := os.ReadFile(first.path); err != nil || string(data) != "a\r\nbb\ncc" {
		t.Fatalf("saved log = %q, %v", data, err)
	}
	if again := captureLog(t, &outputs, "a\r\nbb\nccd\ne"); again.path != first.path {
		t.Fatal("the same truncated stream should reuse its log")
	}
	changed := captureLog(t, &outputs, "a\r\nbb\nccX\ne")
	if changed.path != first.path || changed.saved == changed.emitted {
		t.Fatal("identical saved bytes should share storage but still report a partial log")
	}
	complete := captureLog(t, &outputs, "a\r\nbb\ncc")
	if complete.path != changed.path || strings.Contains(complete.notice(), "cut") || !strings.Contains(complete.notice(), "3 lines, 8 bytes saved") {
		t.Fatalf("complete stream confused with partial log: %s", complete.notice())
	}
	// Keep the replay byte-for-byte even with PowerShell's default text conversion.
	command := shellTestCommand(`cat "`+first.path+`"`, `[Console]::Out.Write((New-Object IO.StreamReader([IO.File]::Open("`+first.path+`", "Open", "Read", "ReadWrite"))).ReadToEnd())`)
	replay, err := (&Bash{Outputs: &outputs}).Execute(t.Context(), agent.ToolContext{OutputLimit: 1}, map[string]any{"command": command})
	if err != nil || !strings.Contains(replay.Content, "3 lines, 8 bytes saved to "+first.path) || strings.Contains(replay.Content, "cut") {
		t.Fatalf("replay of capped log: %q, %v", replay.Content, err)
	}
}

func TestShellLogPendingBudget(t *testing.T) {
	outputs := ShellOutputs{budget: 12}
	defer outputs.Close()
	original := captureLog(t, &outputs, "abc123456789")
	replay := shellLog{outputs: &outputs, threshold: 1}
	for _, part := range []string{"abc", "1234", "56789"} {
		replay.Write([]byte(part))
		if outputs.pending.file != nil || outputs.used != 12 {
			t.Fatal("matching stream created a duplicate file or evicted the original")
		}
	}
	if replay.finish().path != original.path {
		t.Fatal("did not reuse matching log")
	}
	diverged := shellLog{outputs: &outputs, threshold: 1}
	for _, part := range []string{"abc12345", "67", "x", "y"} {
		diverged.Write([]byte(part))
		if file := outputs.pending.file; file != nil {
			info, err := file.Stat()
			if err != nil || outputs.used+info.Size() > outputs.limit() {
				t.Fatalf("pending log exceeded the shared budget: %v, %v", info, err)
			}
		}
	}
	got := diverged.finish()
	if data, err := os.ReadFile(got.path); err != nil || string(data) != "abc1234567xy" || got.path == original.path {
		t.Fatalf("lost matching prefix when the last bytes differed: %q, %v", data, err)
	}
	shorter := captureLog(t, &outputs, "abc123")
	if data, err := os.ReadFile(shorter.path); err != nil || string(data) != "abc123" || shorter.path == got.path {
		t.Fatalf("shorter output must have its own log: %q, %v", data, err)
	}
}

func TestShellLogDistinctPrefixesAndEviction(t *testing.T) {
	var outputs ShellOutputs
	defer outputs.Close()
	first := captureLog(t, &outputs, "abc-first")
	second := captureLog(t, &outputs, "abc-second")
	again := captureLog(t, &outputs, "abc-", "sec", "ond")
	if again.path != second.path {
		t.Fatal("same prefix selected a different log")
	}
	third := captureLog(t, &outputs, "abc-", "third")
	if data, err := os.ReadFile(third.path); err != nil || string(data) != "abc-third" {
		t.Fatalf("did not copy the common prefix: %q, %v", data, err)
	}
	for i := range maxLogHandles - 2 {
		captureLog(t, &outputs, strings.Repeat("x", i+2))
	}
	if _, err := os.Stat(first.path); !os.IsNotExist(err) || len(outputs.files) != maxLogHandles {
		t.Fatalf("oldest log was not evicted at the handle limit: %v", err)
	}
	if _, err := os.Stat(second.path); err != nil {
		t.Fatalf("evicted too many logs: %v", err)
	}
}

func TestShellOutputLargeLog(t *testing.T) {
	var outputs ShellOutputs
	defer outputs.Close()
	log := shellLog{outputs: &outputs, threshold: maxBashOutputBytes}
	chunk := []byte(strings.Repeat(strings.Repeat("x", 1023)+"\n", 32))
	for range (17 << 20) / len(chunk) {
		log.Write(chunk)
	}
	log.Write([]byte("last line"))
	got := log.finish()
	if got.path == "" || got.saved != got.emitted || got.saved.bytes != 17<<20+9 || got.saved.lines != 17*1024+1 {
		t.Fatalf("large log was not preserved: %s", got.notice())
	}
	read := &Read{Outputs: &outputs}
	args := map[string]any{"path": got.path}
	if _, err := read.Execute(t.Context(), agent.ToolContext{}, args); err == nil {
		t.Fatal("reading the entire large log bypassed read limits")
	}
	args["start"] = got.saved.lines
	line, err := read.Execute(t.Context(), agent.ToolContext{}, args)
	if err != nil || line.Content != "last line" {
		t.Fatalf("could not read beyond 16 MiB: %q, %v", line.Content, err)
	}
}

func TestShellOutputShortAndPending(t *testing.T) {
	var outputs ShellOutputs
	log := shellLog{outputs: &outputs, threshold: 5}
	log.Write([]byte("short"))
	if log.pending != nil || log.finish().notice() != "" {
		t.Fatal("short output created a log or notice")
	}
	log.Write([]byte(" overflowing"))
	path := log.pending.file.Name()
	if !(&Read{Outputs: &outputs}).RequiresApproval(map[string]any{"path": path}, t.TempDir()) {
		t.Fatal("unfinished log was trusted")
	}
	outputs.Close()
	if _, err := os.Stat(path); !os.IsNotExist(err) || log.finish().path != "" {
		t.Fatalf("late completion retained a log: %v", err)
	}
}

func TestShellLogMaterializeFallsBackAndCleansUp(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("cannot unlink an open log on Windows")
	}
	t.Run("falls back to another current matching log", func(t *testing.T) {
		var outputs ShellOutputs
		defer outputs.Close()
		captureLog(t, &outputs, "abc-first")
		second := captureLog(t, &outputs, "abc-second")
		log := shellLog{outputs: &outputs, threshold: 1}
		log.Write([]byte("abc-"))
		if err := os.Remove(second.path); err != nil {
			t.Fatal(err)
		}
		log.Write([]byte("third"))
		got := log.finish()
		if got.path == "" {
			t.Fatal("expected log to materialize from remaining current matching source")
		}
		if data, err := os.ReadFile(got.path); err != nil || string(data) != "abc-third" {
			t.Fatalf("saved log = %q, %v", data, err)
		}
	})

	t.Run("finish falls back to another current matching log", func(t *testing.T) {
		var outputs ShellOutputs
		defer outputs.Close()
		captureLog(t, &outputs, "abc-first")
		second := captureLog(t, &outputs, "abc-second")
		log := shellLog{outputs: &outputs, threshold: 1}
		log.Write([]byte("abc-"))
		if err := os.Remove(second.path); err != nil {
			t.Fatal(err)
		}
		got := log.finish()
		if got.path == "" {
			t.Fatal("expected finish to materialize from remaining current matching source")
		}
		if data, err := os.ReadFile(got.path); err != nil || string(data) != "abc-" {
			t.Fatalf("saved log = %q, %v", data, err)
		}
	})

	t.Run("failed materialize leaves pending file nil", func(t *testing.T) {
		var outputs ShellOutputs
		defer outputs.Close()
		only := captureLog(t, &outputs, "abc-first")
		p := outputs.start()
		if n := outputs.write(p, []byte("abc-")); n != 4 {
			t.Fatalf("prefix write = %d, want 4", n)
		}
		if err := os.Remove(only.path); err != nil {
			t.Fatal(err)
		}
		if n := outputs.write(p, []byte("third")); n != 0 {
			t.Fatalf("diverged write = %d, want 0", n)
		}
		if p.file != nil {
			t.Fatalf("failed materialize leaked pending file %s", p.file.Name())
		}
	})
}
