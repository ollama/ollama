package chat

import (
	"bytes"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/charmbracelet/x/ansi"
)

// Keep the terminal file descriptor available for raw mode and interruptible reads.
type keyInput struct {
	*os.File
	from io.Reader // instead of the file
	colorAnswers
	kitty   bool
	paste   bool
	pending []byte
	questions
}

// questions is what the terminal still has to say. It answers in the order it was asked.
type questions struct {
	mu     sync.Mutex
	open   []bool   // where the cursor is, or if false only how wide the window is
	last   int64    // when it was asked for the last one
	at     placeMsg // the last answer, or half of the next one
	came   bool     // one did since it was asked for the last one
	width  int      // size of the window for the last frame that asked
	height int
	atOnce bool // It can show several frames at once.
}

// ask is for when the terminal is about to be asked something.
func (q *questions) ask(place bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.open, q.last = append(q.open, place), time.Now().UnixNano()
	q.came = q.came && !place
}

// late is for when the last question had long enough. If there was an answer in that time, it
// was for that one, even if it looked like the answer to an earlier one that got lost.
func (q *questions) late() (at placeMsg, ok bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.came {
		q.open = nil
	}
	return q.at, q.came
}

// waiting reports whether the terminal still has something to answer.
func (in *keyInput) waiting() bool {
	return in != nil && (in.colorAnswers.waiting() || in.placing())
}

func (q *questions) placing() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.open) > 0 && recent(q.last)
}

// drawn reports the size when the terminal drew the last frame that asked.
func (in *keyInput) drawn() (width, height int) {
	if in == nil {
		return 0, 0
	}
	in.mu.Lock()
	defer in.mu.Unlock()
	if slices.Contains(in.open, false) {
		return 0, 0
	}
	return in.width, in.height
}

func (in *keyInput) syncs() bool {
	if in == nil {
		return false
	}
	in.mu.Lock()
	defer in.mu.Unlock()
	return in.atOnce
}

// placeMsg is where the cursor is, in a window of this size. Some terminals
// change it a while before they tell.
type placeMsg struct {
	row, column, width, height int
}

// heard takes a sequence if it's one of the answers.
func (in *keyInput) heard(seq string) bool {
	in.mu.Lock()
	defer in.mu.Unlock()
	if answer, ok := strings.CutPrefix(seq, "\x1b[?2026;"); ok {
		in.atOnce = answer == "1$y" || answer == "2$y"
		return true
	}
	args := strings.Split(strings.TrimPrefix(seq[:len(seq)-1], "\x1b["), ";")
	if len(in.open) == 0 || len(args) < 2 {
		return false
	}
	var n [3]int
	for i, arg := range args[:min(len(args), 3)] {
		n[i], _ = strconv.Atoi(arg)
	}
	switch place := slices.Index(in.open, true); {
	case seq[len(seq)-1] == 't' && n[0] == 8 && place == 0:
		in.at.width, in.at.height = n[2], n[1]
	case seq[len(seq)-1] == 't' && n[0] == 8:
		in.width, in.height, in.open = n[2], n[1], in.open[1:]
	case seq[len(seq)-1] == 'R' && place >= 0:
		in.at.row, in.at.column, in.came = n[0]-1, n[1]-1, true
		if in.open = in.open[place+1:]; !slices.Contains(in.open, true) {
			go in.send(in.at) // The program may be waiting for this read.
		}
	default:
		return false
	}
	return true
}

func (in *keyInput) Read(buf []byte) (int, error) {
	start := copy(buf, in.pending)
	in.pending = in.pending[start:]
	if start == len(buf) {
		return start, nil
	}
	from := in.from
	if from == nil {
		from = in.File
	}
	n, err := from.Read(buf[start:])
	if err != nil {
		return start + n, err
	}
	n = in.translate(buf[:start+n])
	// Outside Kitty and bracketed paste, a trailing ESC can also be a
	// standalone key. Don't wait for another keystroke to deliver it.
	if len(in.pending) == 1 && !in.kitty && !in.paste && !in.escapeContinues() {
		buf[n] = '\x1b'
		n++
		in.pending = nil
	}
	return n, nil
}

// Bubble Tea v1 doesn't decode CSI u. Translate just the extended keys it
// needs, leaving bracketed paste, mouse reports and other sequences intact.
func (in *keyInput) translate(buf []byte) int {
	out := buf[:0]
	for len(buf) > 0 {
		i := bytes.IndexByte(buf, '\x1b')
		if i < 0 {
			out = append(out, buf...)
			break
		}
		out = append(out, buf[:i]...)
		buf = buf[i:]
		if n, more := in.take(buf); more {
			in.pending = bytes.Clone(buf)
			break
		} else if n > 0 {
			buf = buf[n:]
			continue
		}
		if len(buf) > 1 && buf[1] != '[' {
			out = append(out, buf[0])
			buf = buf[1:]
			continue
		}
		seq, _, n, state := ansi.DecodeSequence(buf, 0, nil)
		if state != ansi.NormalState && len(buf) < 16 {
			in.pending = bytes.Clone(buf)
			break
		}
		buf = buf[n:]
		switch string(seq) {
		case ansi.BracketedPasteStart:
			in.paste = true
		case ansi.BracketedPasteEnd:
			in.paste = false
		case themeDark, themeLight:
			go in.send(themeMsg{})
			continue
		default:
			if in.heard(string(seq)) {
				continue
			}
			if !in.paste {
				if key := in.legacyKey(string(seq)); key != "" {
					out = append(out, key...)
					continue
				}
			}
		}
		out = append(out, seq...)
	}
	return len(out)
}

func (in *keyInput) legacyKey(seq string) string {
	switch seq {
	case "\x1b[13;2u", "\x1b[13;2~", "\x1b[27;2;13~":
		return "\n"
	}
	if !in.kitty || !strings.HasPrefix(seq, "\x1b[") || !strings.HasSuffix(seq, "u") {
		return ""
	}
	number, modifier, modified := strings.Cut(seq[2:len(seq)-1], ";")
	key, err := strconv.Atoi(number)
	if err != nil {
		return ""
	}
	mods := 0
	if modified {
		n, err := strconv.Atoi(modifier)
		if err != nil || n < 1 {
			return ""
		}
		mods = (n - 1) &^ (64 | 128) // Ignore Caps Lock and Num Lock.
	}
	const keypadEnter = 57414
	if key == keypadEnter {
		key = '\r'
	}
	switch mods {
	case 0:
		switch key {
		case '\r', '\t', '\x1b', '\x7f':
			return string(rune(key))
		}
	case 1, 2: // Shift or Alt
		if key == '\r' {
			return "\n"
		}
		if key == '\t' && mods == 1 {
			return "\x1b[Z"
		}
		if mods == 2 && (key == '\x7f' || key == 'b' || key == 'f') {
			return "\x1b" + string(rune(key))
		}
	case 4: // Ctrl
		if key >= 'a' && key <= 'z' {
			return string(rune(key - 'a' + 1))
		}
	}
	return ""
}
