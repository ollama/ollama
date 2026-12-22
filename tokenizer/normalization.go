package tokenizer

import (
	"slices"
	"strings"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

// nfcBytes are ASCII, the first bytes of most Latin, Cyrillic, Han and Hangul
// letters, and the rest of any character. NFC never changes such a letter, or
// joins it to the text before it.
var nfcBytes = func() (t [256]bool) {
	for b := range t {
		t[b] = b < 0xcc || b == 0xd0 || b == 0xd1 || 0xe4 <= b && b <= 0xe9 || b == 0xeb || b == 0xec
	}
	return t
}()

// nfcStable adds other common characters that NFC leaves alone.
func nfcStable(r rune) bool {
	switch {
	case r < 0x300, 0x3b1 <= r && r < 0x483, 0x1e00 <= r && r < 0x1f00, 0xff00 <= r && r < 0xfff0, 0x1f000 <= r && r < 0x20000:
		return true
	case 0x483 <= r && r < 0x958, 0xe00 <= r && r < 0xf00, 0x2010 <= r && r < 0x2100, 0x2190 <= r && r < 0x2329, 0x232b <= r && r < 0x2adc, 0x3000 <= r && r < 0xd800:
		return properties(r)&isMark == 0
	}
	return false
}

// nextUnstable skips to the next character that needs a closer look.
func nextUnstable(s string, i int) int {
	for i < len(s) {
		if i+64 <= len(s) && asciiString(s[i:i+64]) {
			i += 64
			continue
		}
		for end := min(i+64, len(s)); i < end; {
			if nfcBytes[s[i]] {
				i++
				continue
			}
			r, size := utf8.DecodeRuneInString(s[i:])
			if !nfcStable(r) {
				return i
			}
			i += size
		}
	}
	return len(s)
}

func isNFC(s string) bool {
	for i := nextUnstable(s, 0); i < len(s); i = nextUnstable(s, i) {
		_, size := utf8.DecodeLastRuneInString(s[:i])
		start := i - size
		for i < len(s) && !nfcBytes[s[i]] {
			r, size := utf8.DecodeRuneInString(s[i:])
			if nfcStable(r) {
				break
			}
			i += size
		}
		if !norm.NFC.IsNormalString(s[start:i]) {
			return false
		}
	}
	return true
}

func normalizeNFC(s string) string {
	if isNFC(s) {
		return s
	}
	nfc := norm.NFC.String(s)
	// x/text inserts a grapheme joiner after 30 non-starters for stream
	// safety. Hugging Face uses unbounded NFC. Keep explicit joiners intact.
	if nfc == s || !strings.Contains(nfc, norm.GraphemeJoiner) || strings.Count(nfc, norm.GraphemeJoiner) == strings.Count(s, norm.GraphemeJoiner) {
		return nfc
	}

	// Only recompose the affected segments. A literal joiner always starts
	// a new segment and forms a boundary for canonical ordering.
	var out strings.Builder
	out.Grow(len(nfc))
	for len(s) > 0 {
		end := len(s)
		for i := range s {
			if i > 0 && norm.NFC.PropertiesString(s[i:]).BoundaryBefore() {
				end = i
				break
			}
		}
		part := s[:end]
		s = s[end:]
		if rest, ok := strings.CutPrefix(part, norm.GraphemeJoiner); ok {
			out.WriteString(norm.GraphemeJoiner)
			part = rest
		}
		if normalized := norm.NFC.String(part); strings.Contains(normalized, norm.GraphemeJoiner) {
			out.WriteString(composeLongSegment(part))
		} else {
			out.WriteString(normalized)
		}
	}
	return out.String()
}

func composeLongSegment(s string) string {
	// Decompose first so marks on opposite sides of an inserted joiner
	// can be put back in canonical order, including marks in a composite.
	type char struct {
		r   rune
		ccc uint8
	}
	nfd := strings.ReplaceAll(norm.NFD.String(s), norm.GraphemeJoiner, "")
	var chars []char
	for i, r := range nfd {
		chars = append(chars, char{r, norm.NFD.PropertiesString(nfd[i:]).CCC()})
	}
	for i := 0; i < len(chars); {
		if chars[i].ccc == 0 {
			i++
			continue
		}
		j := i + 1
		for j < len(chars) && chars[j].ccc != 0 {
			j++
		}
		slices.SortStableFunc(chars[i:j], func(a, b char) int { return int(a.ccc) - int(b.ccc) })
		i = j
	}

	// A retained mark of equal or higher class blocks composition.
	out := make([]rune, 0, len(chars))
	starter := -1
	var last uint8
	for _, c := range chars {
		if starter >= 0 && (last == 0 || last < c.ccc) {
			pair := norm.NFC.String(string(out[starter]) + string(c.r))
			if r, size := utf8.DecodeRuneInString(pair); size == len(pair) {
				out[starter] = r
				continue
			}
		}
		if c.ccc == 0 {
			starter = len(out)
		}
		out = append(out, c.r)
		last = c.ccc
	}
	return string(out)
}
