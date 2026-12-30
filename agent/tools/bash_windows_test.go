package tools

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/windows"

	"github.com/ollama/ollama/agent"
)

func TestPowerShell(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "é.txt"), []byte("naïve ✓\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct{ name, command, want string }{
		{"utf-8", "Get-ChildItem -Name; Get-Content é.txt", "é.txt\r\nnaïve ✓\r\n"},
		{"to a file", "'✓' > out.txt; Get-Content out.txt; Remove-Item out.txt", "✓\r\n"},
		{"to a program", "'✓' | findstr .", "✓\r\n"},
		{"quotes", "'it''s'; ‘curly’; \"a ’ b\"", "it's\r\ncurly\r\na ’ b\r\n"},
		{"unknown command", "nosuchcommand", "The term 'nosuchcommand' is not recognized"},
		{"bad syntax", "if ($true) {", "Missing closing '}'"},
		{"thrown", "throw 'boom'", "boom\r\nAt line:1 char:1"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r, _ := (&Bash{}).Execute(t.Context(), agent.ToolContext{WorkingDir: dir}, map[string]any{"command": tt.command})
			if !strings.Contains(r.Content, tt.want) || strings.Contains(r.Content, "__ollama") {
				t.Errorf("content = %q, want %q and nothing of ours", r.Content, tt.want)
			}
		})
	}

	r, err := (&Bash{}).Execute(t.Context(), agent.ToolContext{WorkingDir: dir}, map[string]any{"command": "Get-ChildItem"})
	if err != nil || !strings.Contains(r.Content, "é.txt") || strings.Contains(r.Content, " \r\n") {
		t.Errorf("a table = %q, %v, want no spaces after its lines", r.Content, err)
	}
}

// What a command starts goes on after it, but not after it's stopped.
func TestPowerShellStartsPrograms(t *testing.T) {
	const start = "(Start-Process ping.exe -ArgumentList '-n 60 127.0.0.1' -WindowStyle Hidden -PassThru).Id"
	for _, stopped := range []bool{false, true} {
		file := filepath.Join(t.TempDir(), "id.txt")
		args := map[string]any{"command": start + " | Set-Content '" + file + "'"}
		if stopped {
			args["command"], args["timeout"] = args["command"].(string)+"; Start-Sleep 30", 5
		}
		// The program keeps the folder it starts in, so not the test's own.
		if _, err := (&Bash{}).Execute(t.Context(), agent.ToolContext{WorkingDir: os.TempDir()}, args); (err != nil) != stopped {
			t.Fatal(err)
		}
		b, _ := os.ReadFile(file)
		id, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(string(b), "\ufeff")))
		if err != nil {
			t.Fatal(err)
		}
		h, err := windows.OpenProcess(windows.SYNCHRONIZE|windows.PROCESS_TERMINATE, false, uint32(id))
		if err != nil {
			if !stopped {
				t.Errorf("what the command started has ended: %v", err)
			}
			continue
		}
		if e, _ := windows.WaitForSingleObject(h, uint32(time.Second.Milliseconds())); (e == windows.WAIT_OBJECT_0) != stopped {
			t.Errorf("stopped = %v, but its program ended = %v", stopped, !stopped)
		}
		windows.TerminateProcess(h, 1)
		windows.CloseHandle(h)
	}
}
