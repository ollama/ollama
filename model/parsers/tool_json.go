package parsers

import "strings"

// jsonBoundary tracks the closing brace of a streamed object or array.
// Only scan the newly appended bytes. A chunk can end inside an escape.
type jsonBoundary struct {
	scanned, depth    int
	inString, escaped bool
	end               int // byte offset after the closing delimiter, or zero while incomplete
}

func (j *jsonBoundary) findEnd(s string) int {
	if j.end != 0 {
		return j.end - 1
	}
	for i := j.scanned; i < len(s); i++ {
		c := s[i]
		if j.inString {
			switch {
			case j.escaped:
				j.escaped = false
			case c == '\\':
				j.escaped = true
			case c == '"':
				j.inString = false
			}
			continue
		}
		switch c {
		case '"':
			j.inString = true
		case '{', '[':
			j.depth++
		case '}', ']':
			j.depth--
			if j.depth == 0 {
				j.end = i + 1
				return i
			}
		}
	}
	j.scanned = len(s)
	return -1
}

// A tool call can span thousands of chunks. Move the first fragment into
// a builder only when a second chunk arrives.
type toolJSONBuffer struct {
	jsonBoundary
	data strings.Builder
}

func (b *toolJSONBuffer) append(first, chunk string) string {
	if b.data.Len() == 0 {
		b.data.WriteString(first)
	}
	b.data.WriteString(chunk)
	return b.data.String()
}
