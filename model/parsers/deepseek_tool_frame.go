package parsers

import "strings"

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
	if callEnd >= 0 {
		callEnd += start
	}
	if listEnd >= 0 {
		listEnd += start
	}
	return start, callEnd, listEnd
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
