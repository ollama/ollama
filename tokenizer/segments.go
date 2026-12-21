package tokenizer

import (
	"strings"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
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

// Only match added tokens inside markup. Join adjacent ordinary spans so
// BPE can still merge across a boundary between markup and user content.
func (t *Tokenizer) forEachSegmentPart(segments []Segment, emit func(encodeChunk)) {
	var pending string
	var joined strings.Builder
	var recompose bool
	flush := func() {
		if joined.Len() != 0 {
			pending = joined.String()
			joined.Reset()
			if recompose {
				pending = normalizeNFC(pending)
				recompose = false
			}
		}
		if pending != "" {
			emit(encodeChunk{text: pending})
			pending = ""
		}
	}
	add := func(part encodeChunk) {
		if part.isSpecial {
			flush()
			emit(part)
		} else if pending == "" {
			pending = part.text
		} else {
			// Two NFC strings can compose across their join. Recheck only
			// joins that can interact, after matching markup separately.
			if t.normalizeNFC && len(part.text) > 0 && part.text[0] >= utf8.RuneSelf && !norm.NFC.PropertiesString(part.text).BoundaryBefore() {
				recompose = true
			}
			if joined.Len() == 0 {
				joined.WriteString(pending)
			}
			joined.WriteString(part.text)
		}
	}
	for _, seg := range segments {
		if seg.Literal {
			add(encodeChunk{text: t.normalize(seg.Text)})
		} else {
			t.forEachAddedToken(seg.Text, false, add)
		}
	}
	flush()
}
