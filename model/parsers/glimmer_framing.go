package parsers

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

func glimmerSpace(r rune) bool    { return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f }
func glimmerTrim(s string) string { return strings.TrimFunc(s, glimmerSpace) }
func glimmerWord(c byte) bool {
	return c == '_' || c >= '0' && c <= '9' || c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z'
}

// Return the recipient, length and whether more bytes could complete a header.
// The optional space belongs to the match and participates in the lookbehind.
func glimmerHeader(s string, word bool) (name string, n int, pending bool) {
	if word || len(s) == 0 {
		return
	}
	if s[0] == '<' {
		if !strings.HasPrefix(s, glimmerAssistantHeaderPrefix) {
			return "", 0, strings.HasPrefix(glimmerAssistantHeaderPrefix, s)
		}
		n = len(glimmerAssistantHeaderPrefix)
	}
	if r, w := utf8.DecodeRuneInString(s[n:]); glimmerSpace(r) {
		n += w
	}
	if !strings.HasPrefix(s[n:], "to=") {
		return "", 0, strings.HasPrefix("to=", s[n:])
	}
	n += 3
	begin := n
	for {
		b := n
		for n < len(s) && (glimmerWord(s[n]) || s[n] == '-') {
			n++
		}
		if n == b {
			return "", 0, n == len(s)
		}
		if n == len(s) || s[n] != '.' {
			break
		}
		n++
	}
	name = s[begin:n]
	const constraint = " constrain="
	if n < len(s) && s[n] == ' ' {
		if !strings.HasPrefix(s[n:], constraint) {
			return "", 0, strings.HasPrefix(constraint, s[n:])
		}
		n += len(constraint)
		b := n
		for n < len(s) && (glimmerWord(s[n]) || s[n] == '-') {
			n++
		}
		if n == b {
			return "", 0, n == len(s)
		}
	}
	if n == len(s) { // The last identifier can still grow.
		return name, 0, true
	}
	if !strings.HasPrefix(s[n:], glimmerMessageTag) {
		return "", 0, strings.HasPrefix(glimmerMessageTag, s[n:])
	}
	return name, n + len(glimmerMessageTag), false
}

// A fence is a property of a line, not a substring. In particular a short
// backtick run cannot close a longer one, nor can a run followed by prose.
type glimmerFence struct {
	indent, width int
	marker        byte
}

func glimmerFenceLineEnd(s string) int {
	end := len(s)
	for _, m := range []string{"\n", glimmerEndMessageTag, glimmerEndTurnTag} {
		if i := strings.Index(s[:end], m); i >= 0 {
			end = i
		}
	}
	return end
}

func (f *glimmerFence) scan(s string, final bool) bool {
	switch c := s[0]; c {
	case '\n':
		f.indent = 0
		return true
	case ' ':
		if f.indent < 4 {
			f.indent++
		}
		return true
	case '`', '~':
		if f.indent <= 3 {
			n := 1
			for n < len(s) && s[n] == c {
				n++
			}
			if n >= 3 || n == len(s) {
				end := n + glimmerFenceLineEnd(s[n:])
				if end == len(s) && !final {
					return false
				}
				suffix := s[n:end]
				if f.marker == 0 && n >= 3 && (c == '~' || !strings.Contains(suffix, "`")) {
					f.marker = c
					f.width = n
				} else if f.marker == c && n >= f.width && strings.Trim(suffix, " \t\r") == "" {
					f.marker = 0
				}
			}
		}
	}
	f.indent = 4
	return true
}

func (f *glimmerFence) span(s string, start, end int) {
	for i := start; i < end; i++ {
		f.scan(s[i:], true)
	}
}

const (
	glimmerInvoke    = "<atem:invoke"
	glimmerParam     = "<atem:parameter"
	glimmerParamEnd  = "</atem:parameter>"
	glimmerInvokeEnd = "</atem:invoke>"
)

func glimmerOpen(s, marker string) (name string, n int, pending bool) {
	if !strings.HasPrefix(s, marker) {
		return "", 0, strings.HasPrefix(marker, s)
	}
	tail := s[len(marker):]
	if tail == "" {
		return "", 0, true
	}
	rest := strings.TrimLeftFunc(tail, glimmerSpace)
	if rest == tail {
		return "", 0, false
	}
	const attr = `name="`
	if !strings.HasPrefix(rest, attr) {
		return "", 0, strings.HasPrefix(attr, rest)
	}
	name, rest, ok := strings.Cut(rest[len(attr):], `"`)
	if !ok {
		return "", 0, true
	}
	rest = strings.TrimLeftFunc(rest, glimmerSpace)
	if !strings.HasPrefix(rest, ">") {
		return "", 0, rest == ""
	}
	return name, len(s) - len(rest) + 1, false
}

// A parameter close followed by prose is data. Hold an ambiguous suffix until
// another parameter or the enclosing invoke resolves it. Return the next scan
// offset so one-byte chunks never rescan the full argument.
func glimmerParamClose(s string, from int, final bool) (int, int) {
	for {
		k := strings.Index(s[from:], glimmerParamEnd)
		if k < 0 {
			return -1, max(from, len(s)-len(glimmerParamEnd)+1)
		}
		k += from
		from = k + len(glimmerParamEnd)
		suffix := strings.TrimLeftFunc(s[from:], glimmerSpace)
		if strings.HasPrefix(suffix, glimmerParam) || strings.HasPrefix(suffix, glimmerInvokeEnd) || final && suffix == "" {
			return k, len(s) - len(suffix)
		}
		if !final && (strings.HasPrefix(glimmerParam, suffix) || strings.HasPrefix(glimmerInvokeEnd, suffix)) {
			return -1, k
		}
	}
}

// Incremental framing for plain text and the safe prefix of a tool turn.
// Keep only ambiguous suffixes. The buffered path scans the full turn instead.
type glimmerFrame struct {
	pending string
	held    strings.Builder
	waiting glimmerHold
	next    int

	fence               glimmerFence
	seen                [2]bool
	channel             int // 0: visible, 1: reasoning
	body, header, after bool
	word, invoke        bool
	spaces, post        strings.Builder
}

type glimmerHold uint8

const (
	glimmerHoldName glimmerHold = iota
	glimmerHoldPadding
	glimmerHoldIdentifier
	glimmerHoldFence
	glimmerHoldParameter
)

// An opener can have unbounded whitespace or a long quoted name. Other
// ambiguous prefixes are bounded by the lengths of the literal markers.
func (f *glimmerFrame) holdOpen(rest string) {
	last, _ := utf8.DecodeLastRuneInString(rest)
	if _, name, ok := strings.Cut(rest, `name="`); ok && !strings.Contains(name, `"`) {
		f.waiting = glimmerHoldName
	} else if glimmerSpace(last) {
		f.waiting = glimmerHoldPadding
	} else {
		return
	}
	f.held.WriteString(rest)
}

// Resume only when the new text can resolve the pending construct. The
// full span is then available for the ordinary grammar and literal output.
func (f *glimmerFrame) waitingForMore(s string) bool {
	switch f.waiting {
	case glimmerHoldName:
		return !strings.Contains(s, `"`)
	case glimmerHoldPadding:
		return glimmerTrim(s) == ""
	case glimmerHoldIdentifier:
		for i := 0; i < len(s); i++ {
			if !glimmerWord(s[i]) && s[i] != '-' {
				return false
			}
		}
		return true
	case glimmerHoldFence:
		rest := f.held.String()[f.next:]
		if glimmerFenceLineEnd(rest) < len(rest) {
			return false
		}
		f.next = max(0, f.held.Len()-len(glimmerEndMessageTag)+1)
		return true
	default: // glimmerHoldParameter
		if glimmerTrim(s) == "" {
			return true
		}
		k, next := glimmerParamClose(f.held.String(), f.next, false)
		f.next = next
		return k < 0
	}
}

func (f *glimmerFrame) feed(s string, final bool, emit func(thinking bool, text string)) {
	if f.held.Len() > 0 {
		f.held.WriteString(s)
		if !final && f.waitingForMore(s) {
			return
		}
		s = f.held.String()
		f.held.Reset()
	}
	s = f.pending + s
	f.pending = ""
	put := func(text string) {
		stable := strings.TrimRightFunc(text, glimmerSpace)
		if stable == "" {
			if f.after {
				f.post.WriteString(text)
			} else {
				f.spaces.WriteString(text)
			}
			return
		}
		if f.after {
			f.spaces.WriteString(f.post.String())
			f.post.Reset()
			f.after = false
		}
		suffix := text[len(stable):]
		stable = f.spaces.String() + stable
		f.spaces.Reset()
		f.spaces.WriteString(suffix)
		if !f.body {
			if f.channel == 0 {
				stable = strings.TrimLeftFunc(stable, glimmerSpace)
			}
			if f.seen[f.channel] {
				if f.channel == 0 {
					stable = "\n\n" + stable
				} else {
					stable = "\n" + stable
				}
			}
			f.body = true
			f.seen[f.channel] = true
		}
		emit(f.channel == 1, stable)
	}
	closeBlock := func() {
		if f.channel == 1 && f.body && f.spaces.Len() > 0 {
			emit(true, f.spaces.String())
		}
		f.spaces.Reset()
		f.post.Reset()
		f.after = false
		f.body = false
	}
	pos, start := 0, 0
	for pos < len(s) {
		rest := s[pos:]
		word := f.word
		if pos > 0 {
			word = glimmerWord(s[pos-1])
		}
		if rest[0] == '<' {
			if strings.HasPrefix(rest, glimmerInvokeEnd) {
				f.invoke = false
			} else if !final && strings.HasPrefix(glimmerInvokeEnd, rest) {
				break
			}
			if _, size, wait := glimmerOpen(rest, glimmerInvoke); size > 0 {
				f.invoke = true
				put(s[start : pos+size])
				f.fence.indent = 4
				pos += size
				start = pos
				continue
			} else if wait && !final {
				f.holdOpen(rest)
				break
			}
			if _, size, wait := glimmerOpen(rest, glimmerParam); size > 0 && f.invoke {
				cut, next := glimmerParamClose(rest, size, final)
				if cut < 0 && !final {
					f.held.WriteString(rest)
					f.waiting = glimmerHoldParameter
					f.next = next
					break
				}
				if cut < 0 {
					next = len(rest)
				}
				put(s[start : pos+next])
				f.fence.indent = 4
				pos += next
				start = pos
				continue
			} else if wait && !final {
				f.holdOpen(rest)
				break
			}
		}
		name, n, maybe := glimmerHeader(rest, word)
		if n > 0 {
			if f.fence.marker != 0 || f.header && !f.after {
				f.fence.span(s, pos, pos+n)
				pos += n
				continue
			}
			put(s[start:pos])
			closeBlock()
			f.channel = 0
			if name == "self" {
				f.channel = 1
			}
			f.header = true
			f.fence.indent = 0
			pos += n
			start = pos
			continue
		}
		if rest[0] == '<' {
			marker := ""
			partial := false
			for _, m := range glimmerControls {
				if strings.HasPrefix(rest, m) {
					marker = m
					break
				}
				if strings.HasPrefix(m, rest) {
					partial = true
				}
			}
			if (maybe || partial) && !final && name == "" {
				break
			}
			if final && strings.HasPrefix(rest, "<|") && (partial || maybe && (!f.header || f.after)) {
				put(s[start:pos])
				pos = len(s)
				start = pos
				break
			}
			if marker != "" && (!maybe || final) {
				quoted := f.fence.marker != 0
				f.fence.indent = 4
				if !quoted {
					put(s[start:pos])
					start = pos + len(marker)
					f.after = marker == glimmerEndMessageTag || marker == glimmerEndTurnTag
				}
				pos += len(marker)
				continue
			}
		}
		if maybe && !final {
			// A single optional space already belongs to the pending body
			// whitespace. No need to copy it into the next feed as well.
			r, w := utf8.DecodeRuneInString(rest)
			if name != "" {
				f.waiting = glimmerHoldIdentifier
				f.held.WriteString(rest)
				break
			}
			if w != len(rest) || !glimmerSpace(r) {
				break
			}
		}
		if !f.fence.scan(rest, final) {
			// Once a potential fence is pending, even an inline code run
			// waits for its line delimiter. Only rescan a split delimiter.
			f.held.WriteString(rest)
			f.waiting = glimmerHoldFence
			f.next = max(0, len(rest)-len(glimmerEndMessageTag)+1)
			break
		}
		r, w := utf8.DecodeRuneInString(rest)
		if f.after && !glimmerSpace(r) {
			// Prose resolves ownership of the post-end spaces, but is
			// not itself an emission boundary.
			f.after = false
			f.spaces.WriteString(f.post.String())
			f.post.Reset()
		}
		pos += w
	}
	put(s[start:pos])
	if pos > 0 {
		f.word = glimmerWord(s[pos-1])
	}
	if f.held.Len() == 0 {
		f.pending = s[pos:]
	}
	if final {
		closeBlock()
	}
}
