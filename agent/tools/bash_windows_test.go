package tools

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/windows"

	"github.com/ollama/ollama/agent"
)

// useCodePage437 reports whether the test has a console to set.
func useCodePage437(t *testing.T) bool {
	original, err := windows.GetConsoleOutputCP()
	if err != nil || windows.SetConsoleOutputCP(437) != nil {
		return false
	}
	t.Cleanup(func() { windows.SetConsoleOutputCP(original) })
	return true
}

func TestPowerShellKeepsUnicode(t *testing.T) {
	useCodePage437(t)
	const text = "é ✓ Привет 日本"
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, text+".txt"), []byte(text+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	for _, tt := range []struct {
		name, command string
		wantErr       bool
	}{
		{name: "cmdlet", command: "Get-ChildItem -Name"},
		{name: "program", command: "cmd /c dir /b"},
		{name: "piped to a program", command: "'" + text + "' | findstr ."},
		{name: "error", command: "Get-Item 'missing " + text + "' -ErrorAction Stop", wantErr: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			result, err := (&Bash{}).Execute(t.Context(), agent.ToolContext{WorkingDir: dir}, map[string]any{"command": tt.command})
			if (err != nil) != tt.wantErr || !strings.Contains(result.Content, text) {
				t.Fatalf("content = %q, err = %v", result.Content, err)
			}
		})
	}
}

func TestPowerShellRedirectsAsUTF8(t *testing.T) {
	const text = "é ✓ Привет 日本"
	dir := t.TempDir()
	toolCtx := agent.ToolContext{WorkingDir: dir}
	command := "Write-Output '" + text + "' > output.txt; cmd /c echo last >> output.txt; Set-Content ascii.txt plain"
	if result, err := (&Bash{}).Execute(t.Context(), toolCtx, map[string]any{"command": command}); err != nil {
		t.Fatalf("content = %q, err = %v", result.Content, err)
	}

	result, err := (&Read{}).Execute(t.Context(), toolCtx, map[string]any{"path": "output.txt"})
	if want := text + "\r\nlast\r\n"; err != nil || strings.TrimPrefix(result.Content, "\ufeff") != want {
		t.Fatalf("content = %q, err = %v, want %q", result.Content, err, want)
	}
	// A byte order mark here would break scripts and JSON files.
	if got, err := os.ReadFile(filepath.Join(dir, "ascii.txt")); err != nil || string(got) != "plain\r\n" {
		t.Fatalf("Set-Content wrote %q, err = %v", got, err)
	}
}

func TestPowerShellLogHintKeepsUnicode(t *testing.T) {
	useCodePage437(t)
	const text = "é ✓ Привет 日本"
	path := filepath.Join(t.TempDir(), "output.log")
	if err := os.WriteFile(path, []byte("first\n"+text+"\nlast\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	hint, _, _ := strings.Cut(shellLogHint(2, 2), " or ")
	result, err := (&Bash{}).Execute(t.Context(), agent.ToolContext{}, map[string]any{"command": strings.Replace(hint, "FILE", "'"+path+"'", 1)})
	if err != nil || strings.TrimSpace(result.Content) != text {
		t.Fatalf("content = %q, err = %v", result.Content, err)
	}
}

func TestPowerShellWorksInConstrainedLanguageMode(t *testing.T) {
	cmd := newBashCommand(t.Context(), "Write-Output ok")
	script := &cmd.Args[len(cmd.Args)-1]
	*script = "$ExecutionContext.SessionState.LanguageMode = 'ConstrainedLanguage'\n" + *script

	if out, err := cmd.CombinedOutput(); err != nil || strings.TrimSpace(string(out)) != "ok" {
		t.Fatalf("output = %q, err = %v", out, err)
	}
}

func TestPowerShellLeavesTerminalEncoding(t *testing.T) {
	if !useCodePage437(t) {
		t.Skip("no console with code page 437")
	}

	if _, err := (&Bash{}).Execute(t.Context(), agent.ToolContext{WorkingDir: t.TempDir()}, map[string]any{"command": "Write-Output ok"}); err != nil {
		t.Fatal(err)
	}
	if got, err := windows.GetConsoleOutputCP(); err != nil || got != 437 {
		t.Fatalf("terminal code page = %d, err = %v", got, err)
	}
}
