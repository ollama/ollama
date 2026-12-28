package chat

import (
	"os"
	"runtime"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

func TestSplitEscapeInput(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("Windows uses console input events")
	}
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	in := keyInput{File: r}
	buf := make([]byte, 256)
	for _, tc := range []struct{ input, want string }{
		{"\x1b[27;2;13~", "\n"},
		{"\x1b[B", "\x1b[B"},
	} {
		if _, err := w.WriteString("draft" + tc.input); err != nil {
			t.Fatal(err)
		}
		// Force the first read to stop at ESC, with the rest already available.
		n, err := in.Read(buf[:len("draft\x1b")])
		if err != nil || string(buf[:n]) != "draft" {
			t.Fatalf("first read for %q = %q, %v", tc.input, buf[:n], err)
		}
		n, err = in.Read(buf)
		if err != nil || string(buf[:n]) != tc.want {
			t.Fatalf("second read for %q = %q, %v", tc.input, buf[:n], err)
		}
	}

	if _, err := w.WriteString("\x1b"); err != nil {
		t.Fatal(err)
	}
	timeout := time.AfterFunc(time.Second, func() { w.Close() })
	n, err := in.Read(buf)
	if !timeout.Stop() {
		t.Fatal("standalone Escape waited for more input")
	}
	if err != nil || string(buf[:n]) != "\x1b" {
		t.Fatalf("standalone Escape = %q, %v", buf[:n], err)
	}
}

func TestKittyKeyInput(t *testing.T) {
	const paste = ansi.BracketedPasteStart + "do not submit\x1b[13;2u\x1b[99;5u" + ansi.BracketedPasteEnd
	const other = "\x1b[1;5H\x1b[<64;13;2M\x1b[13;2:3u"
	for _, tc := range []struct{ input, want string }{
		{"one\x1b[13;2utwo\r", "one\ntwo\r"},
		{"\x1b[9;2u\x1b[27u\x1b[99;5u\x1b[111;5u", "\x1b[Z\x1b\x03\x0f"},
		{"\x1b[98;3u\x1b[102;3u\x1b[127;3u", "\x1bb\x1bf\x1b\x7f"},
		{"\x1b[57414;2u\x1b[57414u\x1b[13;65u", "\n\r\r"},
		{paste + "\x1b[13;2u" + other, paste + "\n" + other},
	} {
		for split := 0; split <= len(tc.input); split++ {
			in := keyInput{kitty: true}
			first := []byte(tc.input[:split])
			got := string(first[:in.translate(first)])
			rest := append(in.pending, tc.input[split:]...)
			got += string(rest[:in.translate(rest)])
			if got != tc.want {
				t.Fatalf("split %q at %d: got %q, want %q", tc.input, split, got, tc.want)
			}
		}
	}
}

func TestKittyKeyboardLifecycle(t *testing.T) {
	t.Setenv("TERM", "xterm-kitty")
	t.Setenv("KITTY_WINDOW_ID", "1")
	t.Setenv("TMUX", "")
	t.Setenv("STY", "")
	out, err := os.CreateTemp(t.TempDir(), "terminal")
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	o := inlineOutput{File: out, kitty: kittyTerminal()}
	// Bubble Tea releases the keyboard before exiting the alternate screen,
	// then restores the screen before the keyboard after an external editor.
	for _, seq := range []string{
		ansi.SetBracketedPasteMode, ansi.SetAltScreenSaveCursorMode,
		ansi.ResetBracketedPasteMode, ansi.ResetAltScreenSaveCursorMode,
		ansi.SetAltScreenSaveCursorMode, ansi.SetBracketedPasteMode,
		ansi.ResetAltScreenSaveCursorMode, ansi.ResetBracketedPasteMode,
	} {
		if _, err := o.WriteString(seq); err != nil {
			t.Fatal(err)
		}
	}
	data, err := os.ReadFile(out.Name())
	if err != nil {
		t.Fatal(err)
	}
	push := ansi.PushKittyKeyboard(ansi.KittyDisambiguateEscapeCodes)
	pop := ansi.PopKittyKeyboard(1)
	got := strings.ReplaceAll(string(data), ansi.EraseEntireLine, "")
	want := ansi.SetBracketedPasteMode + push + pop + ansi.SetAltScreenSaveCursorMode + push +
		ansi.ResetBracketedPasteMode + pop + ansi.ResetAltScreenSaveCursorMode +
		ansi.SetAltScreenSaveCursorMode + ansi.SetBracketedPasteMode + push +
		pop + ansi.ResetAltScreenSaveCursorMode + push + ansi.ResetBracketedPasteMode + pop
	if got != want {
		t.Fatalf("keyboard lifecycle = %q, want %q", got, want)
	}
	t.Setenv("TMUX", "session")
	if kittyTerminal() {
		t.Fatal("inherited Kitty environment overrode tmux")
	}
}

func TestShorterViewKeepsItsLastRow(t *testing.T) {
	out, err := os.CreateTemp(t.TempDir(), "terminal")
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	o := inlineOutput{File: out}
	// What Bubble Tea sends when three rows become two and neither changed.
	if _, err := o.Write([]byte("\n" + ansi.EraseScreenBelow + "\r")); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(out.Name())
	if err != nil {
		t.Fatal(err)
	}
	below := "\n\n" + ansi.EraseScreenBelow + ansi.CursorUp(1)
	if got := string(data); !strings.Contains(got, below) || !strings.HasSuffix(got, ansi.CursorUp(1)) || o.rewind != ansi.CursorUp(1) {
		t.Fatalf("wrote %q, rewinds %q", got, o.rewind)
	}
}

func TestColorAnswersAreNotTyped(t *testing.T) {
	const text, back = "\x1b]10;rgb:ffff/ffff/ffff\x1b\\", "\x1b]11;rgb:1e1e/1e1e/1e1e\x07"
	input := "ab" + text + back + "c\x1b[Ad"
	for cut := range len(input) {
		got := make(chan tea.Msg, 1)
		in := keyInput{}
		in.send = func(msg tea.Msg) { got <- msg }
		in.asked.Store(time.Now().UnixNano())
		var typed string
		for _, part := range []string{input[:cut], input[cut:]} {
			buf := append(in.pending, part...)
			in.pending = nil
			typed += string(buf[:in.translate(buf)])
		}
		if typed != "abc\x1b[Ad" {
			t.Fatalf("cut at %d: typed %q", cut, typed)
		}
		if c := (<-got).(terminalColors); !c.dark() || !c.named || in.waiting() {
			t.Fatalf("cut at %d: colors %+v", cut, c)
		}
	}
}
