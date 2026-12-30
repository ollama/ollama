package chat

import (
	"bytes"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

// plainKeys is how the event loop reads keys on Windows. It gets those in ASCII,
// and the program gets pastes and other letters directly. It asks for more only
// after it sent what it has, so they stay in order.
type plainKeys struct {
	from *keyInput
	text []byte
}

func (in *plainKeys) Read(buf []byte) (int, error) {
	for {
		for !in.from.paste { // Until all of it is here, there's nothing to look for.
			key, used := wholeKey(in.text)
			if used == 0 {
				break
			}
			in.text = in.text[used:]
			in.from.send(key)
		}
		if n := copy(buf, in.text[:asciiKeys(in.text)]); n > 0 {
			in.text = in.text[n:]
			return n, nil
		}
		var more [4096]byte
		n, err := in.from.Read(more[:])
		if in.text = append(in.text, more[:n]...); err != nil {
			return 0, err
		}
	}
}

// wholeKey returns the paste or the other letters text starts with.
func wholeKey(text []byte) (key tea.KeyMsg, used int) {
	key.Type = tea.KeyRunes
	if paste, ok := bytes.CutPrefix(text, []byte(ansi.BracketedPasteStart)); ok {
		end := bytes.Index(paste, []byte(ansi.BracketedPasteEnd))
		if end < 0 {
			return key, 0
		}
		key.Paste, key.Runes = true, bytes.Runes(paste[:end])
		return key, len(text) - len(paste) + end + len(ansi.BracketedPasteEnd)
	}
	if len(text) > 1 && text[0] == '\x1b' && text[1] >= utf8.RuneSelf {
		key.Alt, used = true, 1
	}
	for used < len(text) && text[used] >= utf8.RuneSelf && utf8.FullRune(text[used:]) && !(key.Alt && len(key.Runes) > 0) {
		letter, size := utf8.DecodeRune(text[used:])
		key.Runes, used = append(key.Runes, letter), used+size
	}
	if len(key.Runes) == 0 {
		return key, 0
	}
	return key, used
}

// asciiKeys is how much of text goes into one read. It has room for 256 bytes, and
// one that fills them would wait for the next.
func asciiKeys(text []byte) int {
	const most = 255
	if bytes.HasPrefix(text, []byte(ansi.BracketedPasteStart)) {
		return 0
	}
	n := 0
	for n < len(text) && n < most && text[n] < utf8.RuneSelf {
		if text[n] == '\x1b' && n > 0 {
			break // What it starts can be a paste, or go on after this read.
		}
		n++
	}
	return n
}
