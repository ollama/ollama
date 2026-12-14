package parsers

import "strings"

// pythonToolDelimiter scans an append-only tool frame for a delimiter
// outside single- and double-quoted argument strings.
type pythonToolDelimiter struct {
	offset  int
	quote   byte
	escaped bool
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
		} else {
			switch c {
			case '\'', '"':
				s.quote = c
			case '<':
				if strings.HasPrefix(rest, delimiter) {
					return s.offset
				}
				if strings.HasPrefix(delimiter, rest) {
					return -1
				}
			}
		}
		s.offset++
	}
	return -1
}
