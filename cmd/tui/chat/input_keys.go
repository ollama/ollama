package chat

import (
	"bytes"
	"os"
	"strconv"
	"strings"

	"github.com/charmbracelet/x/ansi"
)

// Keep the terminal file descriptor available for raw mode and interruptible reads.
type keyInput struct {
	*os.File
	colorAnswers
	kitty   bool
	paste   bool
	pending []byte
}

func (in *keyInput) Read(buf []byte) (int, error) {
	start := copy(buf, in.pending)
	in.pending = in.pending[start:]
	if start == len(buf) {
		return start, nil
	}
	n, err := in.File.Read(buf[start:])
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
		default:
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
