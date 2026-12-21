package tokenizer

import (
	"slices"
	"strings"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

func normalizeNFC(s string) string {
	if asciiString(s) {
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
