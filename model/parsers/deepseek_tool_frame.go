package parsers

import (
	"encoding/json"
	"strings"
	"unicode"
)

// deepSeekToolFrame scans an individual call's JSON payload for the first
// structural closer. Its buffer may grow across chunks until the caller
// consumes the call or the list.
type deepSeekToolFrame struct {
	offset   int
	inString bool
	escaped  bool
}

func (f *deepSeekToolFrame) find(raw, callOpen, jsonHeader, callClose, listClose string) (start, callEnd, listEnd int) {
	open := strings.Index(raw, callOpen)
	if open < 0 {
		return -1, -1, strings.Index(raw, listClose)
	}
	start = open + len(callOpen)
	callEnd, listEnd = f.ends(raw[start:], jsonHeader, callClose, listClose)
	if callEnd < 0 {
		if before := strings.Index(raw[:open], listClose); before >= 0 {
			return -1, -1, before
		}
	}
	if callEnd >= 0 {
		callEnd += start
	}
	if listEnd >= 0 {
		listEnd += start
	}
	return start, callEnd, listEnd
}

// When malformed JSON obscures both closers, recover following content at EOF
// without producing a call from the malformed frame.
func deepSeekMalformedListEnd(raw, jsonHeader, jsonFooter, callClose, listClose string) int {
	_, payload, ok := strings.Cut(raw, jsonHeader)
	if !ok {
		return -1
	}
	var value json.RawMessage
	decoder := json.NewDecoder(strings.NewReader(payload))
	if decoder.Decode(&value) == nil && deepSeekClosingSequence(payload[decoder.InputOffset():], jsonFooter, callClose, listClose) {
		return -1
	}
	for from := len(raw) - len(payload); from < len(raw); {
		at := strings.Index(raw[from:], callClose)
		if at < 0 {
			return -1
		}
		from += at + len(callClose)
		after := strings.TrimLeftFunc(raw[from:], unicode.IsSpace)
		if strings.HasPrefix(after, listClose) {
			return len(raw) - len(after)
		}
	}
	return -1
}

// A complete JSON value followed by nothing or by the expected closing
// sequence may merely be incomplete. Do not recover at markers in its data.
func deepSeekClosingSequence(tail string, tags ...string) bool {
	for _, tag := range tags {
		if tag == "" {
			continue
		}
		tail = strings.TrimLeftFunc(tail, unicode.IsSpace)
		if strings.HasPrefix(tag, tail) {
			return true
		}
		rest, ok := strings.CutPrefix(tail, tag)
		if !ok {
			return false
		}
		tail = rest
	}
	return true
}

func (f *deepSeekToolFrame) ends(raw, jsonHeader, callClose, listClose string) (callEnd, listEnd int) {
	if f.offset == 0 {
		header := strings.Index(raw, jsonHeader)
		callEnd, listEnd = strings.Index(raw, callClose), strings.Index(raw, listClose)
		if header < 0 || (callEnd >= 0 && callEnd < header) || (listEnd >= 0 && listEnd < header) {
			return callEnd, listEnd
		}
		f.offset = header + len(jsonHeader)
	}

	for f.offset < len(raw) {
		rest := raw[f.offset:]
		if f.inString {
			switch {
			case f.escaped:
				f.escaped = false
			case rest[0] == '\\':
				f.escaped = true
			case rest[0] == '"':
				f.inString = false
			}
		} else {
			switch rest[0] {
			case '"':
				f.inString = true
			case '<':
				if strings.HasPrefix(rest, callClose) {
					listEnd := strings.Index(rest[len(callClose):], listClose)
					if listEnd >= 0 {
						listEnd += f.offset + len(callClose)
					}
					return f.offset, listEnd
				}
				if strings.HasPrefix(rest, listClose) {
					return -1, f.offset
				}
				if strings.HasPrefix(callClose, rest) || strings.HasPrefix(listClose, rest) {
					return -1, -1
				}
			}
		}
		f.offset++
	}
	return -1, -1
}
