package chat

import (
	"io"
	"os"
	"runtime"
	"strings"
	"testing"
	"testing/iotest"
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

func TestKittyTerminal(t *testing.T) {
	t.Setenv("TERM", "xterm-kitty")
	t.Setenv("KITTY_WINDOW_ID", "1")
	t.Setenv("TMUX", "")
	t.Setenv("STY", "")
	if !kittyTerminal() {
		t.Fatal("missed Kitty")
	}
	t.Setenv("TMUX", "session")
	if kittyTerminal() {
		t.Fatal("inherited Kitty environment overrode tmux")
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

// An answer about the cursor would be typed into the shell if the chat left first.
func TestLeaveWaitsForTheCursorAnswer(t *testing.T) {
	m := &chatModel{input: &keyInput{}}
	m.input.send = func(tea.Msg) {}
	m.input.ask(true)
	if m.leave(tea.Quit); m.depart() != nil {
		t.Fatal("left with an answer on its way")
	}
	buf := []byte("\x1b[8;24;80t\x1b[12;1Rq")
	if got := string(buf[:m.input.translate(buf)]); got != "q" {
		t.Fatalf("typed %q", got)
	}
	m.transcript.asked = true // The program hasn't heard of it yet.
	if m.depart() != nil {
		t.Fatal("left before the answer was used")
	}
	if m.transcript.asked = false; m.depart() == nil {
		t.Fatal("still waiting after the answer")
	}
}

// The event loop gets nothing but ASCII, and everything still comes in order.
func TestPlainKeys(t *testing.T) {
	typed := "ab\x1b[A" + "é👍c" + "\x1bö" + "\x1b[200~one\ré\x1b[Btwo\x1b[201~" + "\x1b[1;5D" + strings.Repeat("x", 600) + "日" + strings.Repeat("\x1b[C", 200) + "\x1b"
	for _, size := range []int{1, 3, 7, 4096} {
		var got strings.Builder
		in := &plainKeys{from: &keyInput{from: iotest.OneByteReader(strings.NewReader(typed)), kitty: true}}
		if size > 1 {
			in.from.from = &chunks{typed, size}
		}
		in.from.send = func(msg tea.Msg) {
			key := msg.(tea.KeyMsg)
			switch text := string(key.Runes); {
			case key.Paste:
				got.WriteString(ansi.BracketedPasteStart + text + ansi.BracketedPasteEnd)
			case key.Alt:
				got.WriteString("\x1b" + text)
			default:
				got.WriteString(text)
			}
		}
		for {
			buf := make([]byte, 256)
			n, err := in.Read(buf)
			if err != nil {
				break
			}
			if n == len(buf) || strings.ContainsFunc(string(buf[:n]), func(r rune) bool { return r > '~' }) {
				t.Fatalf("read %q", buf[:n])
			}
			got.Write(buf[:n])
		}
		if want := strings.TrimSuffix(typed, "\x1b"); strings.TrimSuffix(got.String(), "\x1b") != want {
			t.Fatalf("in reads of %d: %q", size, got.String())
		}
	}
}

type chunks struct {
	text string
	size int
}

func (c *chunks) Read(buf []byte) (int, error) {
	if c.text == "" {
		return 0, io.EOF
	}
	n := copy(buf[:min(c.size, len(buf))], c.text)
	c.text = c.text[n:]
	return n, nil
}
