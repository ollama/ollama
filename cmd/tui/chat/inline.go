package chat

import (
	"bytes"
	"os"
	"runtime"
	"strings"
	"sync"

	"github.com/charmbracelet/x/ansi"
	"golang.org/x/term"
)

var (
	// Separate permanent Println output from the first row of the live view.
	inlineStart = ansi.CursorHorizontalAbsolute(1)
	// deleteView erases from the cursor down. From the top row, tmux saves what
	// "erase below" removes in its scrollback, and Terminal what "delete line"
	// does, so the first row goes on its own.
	deleteView = ansi.SaveCursor + ansi.EraseEntireLine + ansi.CursorNextLine(1) + ansi.EraseScreenBelow + ansi.RestoreCursor
)

// Bubble Tea v1 rewinds at the start of the next frame. Rewind at the end
// instead, while the row count is still correct. The cursor then stays at
// the start of the live view even when a terminal split rewraps its lines.
type inlineOutput struct {
	*os.File
	mu     sync.Mutex
	rewind string
	kitty  bool
	keys   bool
}

func interactiveTerminal() bool {
	return runtime.GOOS != "windows" && term.IsTerminal(int(os.Stdin.Fd())) && term.IsTerminal(int(os.Stdout.Fd()))
}

func kittyTerminal() bool {
	// Multiplexers inherit KITTY_WINDOW_ID but negotiate keys themselves.
	return os.Getenv("TMUX") == "" && os.Getenv("STY") == "" &&
		(os.Getenv("TERM") == "xterm-kitty" || os.Getenv("KITTY_WINDOW_ID") != "")
}

func (o *inlineOutput) Write(p []byte) (int, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if _, err := o.write(bytes.ReplaceAll(p, []byte(bandEnd+ansi.EraseLineRight), []byte(bandEnd))); err != nil {
		return 0, err
	}
	return len(p), nil
}

// keepLast saves the last row of a view that got shorter. When that row is the
// same as before, Bubble Tea leaves it, then erases from its start instead of
// from the row below.
func keepLast(frame []byte) []byte {
	return bytes.ReplaceAll(frame, []byte("\n"+ansi.EraseScreenBelow), []byte("\n\n"+ansi.EraseScreenBelow+ansi.CursorUp(1)))
}

func (o *inlineOutput) write(p []byte) (int, error) {
	// Only inline frames end in CR. Alternate-screen frames use absolute positioning.
	if len(p) < 2 || p[len(p)-1] != '\r' {
		return o.File.Write(keepLast(p))
	}
	frame := bytes.TrimPrefix(p, []byte(o.rewind))
	prefix, view, found := bytes.Cut(frame, []byte(inlineStart))
	if !found {
		// An incremental repaint can skip the first row.
		prefix, view = nil, frame
	}
	o.rewind = ""
	if rows := bytes.Count(view, []byte{'\n'}); rows > 0 {
		o.rewind = ansi.CursorUp(rows)
	}
	out := make([]byte, 0, len(frame)+len(o.rewind)+len(ansi.ResetAutoWrapMode)+len(ansi.SetAutoWrapMode)+len(deleteView))
	// Bubble Tea starts a full repaint with CR, including after a resize.
	// A partial repaint must leave the unchanged rows intact.
	if bytes.HasSuffix(prefix, []byte{'\r'}) {
		out = append(out, deleteView...)
	}
	out = append(out, prefix...)
	// A frame prepared before SIGWINCH can reach an already narrower pane.
	out = append(out, ansi.ResetAutoWrapMode...)
	out = append(out, keepLast(view)...)
	out = append(out, ansi.SetAutoWrapMode...)
	out = append(out, o.rewind...)
	if _, err := o.File.Write(out); err != nil {
		return 0, err
	}
	return len(p), nil
}

func (o *inlineOutput) WriteString(s string) (int, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if title, ok := strings.CutPrefix(s, "\x1b]2;"); ok { // Name the tab too, not only the window.
		_, err := o.File.WriteString("\x1b]0;" + title)
		return len(s), err
	}
	seq := s
	if s == ansi.EraseEntireLine || s == ansi.SetAltScreenSaveCursorMode {
		seq = ansi.EraseEntireLine
		if o.rewind != "" {
			seq = deleteView
		}
		if s == ansi.SetAltScreenSaveCursorMode {
			seq += s
		}
	}
	// Bracketed paste follows Bubble Tea's terminal ownership, including
	// external editor handoffs. Kitty has a separate key stack per screen.
	if o.kitty {
		switch s {
		case ansi.SetBracketedPasteMode:
			if !o.keys {
				seq += ansi.PushKittyKeyboard(ansi.KittyDisambiguateEscapeCodes)
				o.keys = true
			}
		case ansi.ResetBracketedPasteMode:
			if o.keys {
				seq += ansi.PopKittyKeyboard(1)
				o.keys = false
			}
		case ansi.SetAltScreenSaveCursorMode, ansi.ResetAltScreenSaveCursorMode:
			if o.keys {
				seq = ansi.PopKittyKeyboard(1) + seq + ansi.PushKittyKeyboard(ansi.KittyDisambiguateEscapeCodes)
			}
		}
	} else if (s == ansi.SetBracketedPasteMode || s == ansi.ResetBracketedPasteMode) && interactiveTerminal() {
		if s == ansi.SetBracketedPasteMode {
			seq += ansi.SetModifyOtherKeys1
		} else {
			seq += ansi.ResetModifyOtherKeys
		}
	}
	_, err := o.File.WriteString(seq)
	return len(s), err
}
