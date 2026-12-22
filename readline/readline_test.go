package readline

import (
	"bufio"
	"bytes"
	"io"
	"os"
	"strings"
	"testing"
)

func TestReadlineCtrlKAtStartDoesNotWrapEmptyPrompt(t *testing.T) {
	oldStdout := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	defer func() {
		os.Stdout = oldStdout
	}()

	prompt := &Prompt{
		Prompt:      ">>> ",
		AltPrompt:   "... ",
		Placeholder: "Send a message",
	}
	inst := &Instance{
		Prompt: prompt,
		Terminal: &Terminal{
			reader:  bufio.NewReader(strings.NewReader("hello\x01\x0b")),
			rawmode: true,
			termios: testTermios(),
		},
		History: &History{},
	}

	done := make(chan string, 1)
	go func() {
		var buf bytes.Buffer
		_, _ = io.Copy(&buf, r)
		done <- buf.String()
	}()

	_, err = inst.Readline()
	if err != nil && !strings.Contains(err.Error(), "EOF") {
		t.Fatalf("Readline() error = %v, want EOF", err)
	}
	_ = w.Close()
	out := <-done

	if strings.Contains(out, "\n"+prompt.AltPrompt) {
		t.Fatalf("Readline() output after Ctrl+K at start wraps the empty prompt to a new line: %q", out)
	}
	if strings.Contains(out, "\n") {
		t.Fatalf("Readline() output after Ctrl+K at start contains a newline: %q", out)
	}
	if !strings.Contains(out, prompt.Placeholder) {
		t.Fatalf("Readline() output after Ctrl+K at start does not render the placeholder: %q", out)
	}
}
