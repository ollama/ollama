package chat

import (
	"os"
	"strings"
	"testing"

	"github.com/charmbracelet/x/ansi"
)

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
