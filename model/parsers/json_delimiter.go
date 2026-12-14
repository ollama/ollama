package parsers

import "strings"

// jsonDelimiterScanner finds a delimiter outside JSON strings. It resumes
// from its previous offset as chunks are appended to the same frame.
type jsonDelimiterScanner struct {
	offset   int
	inString bool
	escaped  bool
}

func (s *jsonDelimiterScanner) find(buf, delimiter string) int {
	for s.offset < len(buf) {
		rest := buf[s.offset:]
		if s.inString {
			switch {
			case s.escaped:
				s.escaped = false
			case rest[0] == '\\':
				s.escaped = true
			case rest[0] == '"':
				s.inString = false
			}
		} else if rest[0] == delimiter[0] {
			if strings.HasPrefix(rest, delimiter) {
				return s.offset
			}
			if strings.HasPrefix(delimiter, rest) {
				return -1 // The next chunk may complete the delimiter.
			}
		} else if rest[0] == '"' {
			s.inString = true
		}
		s.offset++
	}
	return -1
}
