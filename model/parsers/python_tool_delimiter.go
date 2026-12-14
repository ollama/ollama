package parsers

import (
	"strings"
	"unicode/utf8"
)

// pythonToolDelimiter scans an append-only tool frame for a delimiter
// starting with '<' outside single- and double-quoted argument strings.
type pythonToolDelimiter struct {
	offset      int
	quote       byte
	escaped     bool
	startsQuote func(rune) bool // Optional grammar for bytes outside quotes.
}

func (s *pythonToolDelimiter) find(buf, delimiter string) int {
	for s.offset < len(buf) {
		rest := buf[s.offset:]
		c := rest[0]
		if s.quote != 0 {
			switch {
			case s.escaped:
				s.escaped = false
			case c == '\\':
				s.escaped = true
			case c == s.quote:
				s.quote = 0
			}
			s.offset++
			continue
		}
		if c == '<' {
			if strings.HasPrefix(rest, delimiter) {
				return s.offset
			}
			if strings.HasPrefix(delimiter, rest) {
				return -1
			}
		}
		width := 1
		quoted := c == '\'' || c == '"'
		if s.startsQuote != nil {
			if !utf8.FullRuneInString(rest) {
				return -1
			}
			r, size := utf8.DecodeRuneInString(rest)
			quoted = s.startsQuote(r)
			width = size
		}
		if quoted {
			s.quote = c
		}
		s.offset += width
	}
	return -1
}
