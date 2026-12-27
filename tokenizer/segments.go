package tokenizer

import (
	"strings"
	"unicode"
)

// EncodeLiteral preserves added-token boundaries but uses ordinary BPE
// for every span, including the spelling of each added token.
func (t *Tokenizer) EncodeLiteral(s string) []int32 {
	return t.encode(encodeInput{text: s, literal: true}, false)
}

// Segment is a piece of a prompt to encode. Literal text never matches added
// tokens. Tokens, if set, are Text's IDs and are used as they are.
type Segment struct {
	Text    string
	Literal bool
	Tokens  []int32
}

// EncodeSegments encodes segments as Encode would their concatenation,
// except that literal text never matches added tokens and given tokens are
// kept.
func (t *Tokenizer) EncodeSegments(segments []Segment, addBOS bool) []int32 {
	var ids []int32
	start := 0
	for i, seg := range segments {
		if seg.Tokens != nil {
			ids = append(ids, t.encode(encodeInput{segments: segments[start:i]}, addBOS)...)
			ids = append(ids, seg.Tokens...)
			addBOS = false
			start = i + 1
		}
	}
	tail := t.encode(encodeInput{segments: segments[start:]}, addBOS)
	if start == 0 {
		return tail
	}
	return append(ids, tail...)
}

func joinSegmentText(segments []Segment) string {
	if len(segments) == 1 {
		return segments[0].Text
	}
	var b strings.Builder
	n := 0
	for _, seg := range segments {
		n += len(seg.Text)
	}
	b.Grow(n)
	for _, seg := range segments {
		b.WriteString(seg.Text)
	}
	return b.String()
}

// Match across adjacent markup segments, even if an empty literal falls
// inside the marker. A nonempty literal always ends the run.
func cutSegmentRun(segments []Segment) (Segment, []Segment) {
	run := segments[0]
	i := 1
	for i < len(segments) && (segments[i].Text == "" || segments[i].Literal == run.Literal) {
		i++
	}
	run.Text = joinSegmentText(segments[:i])
	return run, segments[i:]
}

// Keep literal spans out of both matchers. Each pass can strip whitespace
// across segment boundaries, but must stop at the previous or next token.
func (t *Tokenizer) splitSegments(segments []Segment, normalized bool, emit func(encodeChunk)) {
	m := &t.specialTokenMatcher
	var prefix string
	if normalized {
		m = &t.normalizedTokenMatcher
		prefix = t.postNFCPrefix
	}

	pending := make([]Segment, 0, 4)
	flush := func(stripRight bool) {
		for stripRight && len(pending) > 0 {
			last := &pending[len(pending)-1]
			last.Text = strings.TrimRightFunc(last.Text, unicode.IsSpace)
			if last.Text != "" {
				break
			}
			pending = pending[:len(pending)-1]
		}
		if len(pending) == 0 {
			return
		}
		if !normalized && t.normalizedTokenMatcher.first != nil {
			// Literal boundaries affect matching, but the whole run between
			// added tokens shares a single prefix.
			for i := range pending {
				pending[i].Text = t.normalizePart(pending[i].Text, i == 0)
			}
			t.splitSegments(pending, true, emit)
		} else {
			text := joinSegmentText(pending)
			if !normalized {
				text = t.normalize(text)
			} else if len(pending) > 1 && t.hasNFC {
				// Recompose across literal boundaries, excluding any prefix
				// added after NFC. Only the first run can contain that prefix.
				text = prefix + normalizeNFC(text[len(prefix):])
			}
			emit(encodeChunk{text: text})
		}
		pending = pending[:0]
	}
	stripLeft := false
	add := func(seg Segment) {
		if stripLeft {
			seg.Text = strings.TrimLeftFunc(seg.Text, unicode.IsSpace)
		}
		if seg.Text != "" {
			stripLeft = false
			pending = append(pending, seg)
		}
	}
	var before string
	for len(segments) > 0 {
		var run Segment
		run, segments = cutSegmentRun(segments)
		if run.Literal {
			before = run.Text
			add(run)
			continue
		}
		var after string
		if len(segments) > 0 {
			after = segments[0].Text
		}
		for part := range m.splitBetween(run.Text, before, after, true) {
			if !part.isSpecial {
				add(Segment{Text: part.text})
				continue
			}
			flush(part.lstrip)
			emit(part)
			prefix = ""
			stripLeft = part.rstrip
		}
	}
	flush(false)
}
