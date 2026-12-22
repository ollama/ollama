package tokenizer

import "math/bits"

// A bit in a mask describes the byte at that position in a 64-byte window.
// Zero in the classification table requests the full scanner (including
// non-ASCII bytes and apostrophes in patterns with contractions).
type wordMasks struct {
	lower, digit, punct, space, tab, newline, upper, slash uint64
}

func wordClasses(contractions bool) (table [128]byte) {
	for b := range table {
		switch {
		case 'a' <= b && b <= 'z':
			table[b] = 1
		case '0' <= b && b <= '9':
			table[b] = 2
		case b == ' ':
			table[b] = 4
		case b == '\t':
			table[b] = 5
		case b == '\n' || b == '\r':
			table[b] = 6
		case 'A' <= b && b <= 'Z':
			table[b] = 7
		case b == '/':
			table[b] = 8
		case '!' <= b && b <= '~':
			table[b] = 3
		}
	}
	if contractions {
		table['\''] = 0
	}
	return table
}

// starts applies the ASCII alternatives in words.go to a whole window.
// Shifting a mask left tests the preceding byte. Bit zero is always a
// candidate start, so a zero result unambiguously requests a scalar scan.
func (m wordMasks) starts(pattern wordPattern) uint64 {
	letters := m.lower | m.upper
	punct := m.punct | m.slash
	horiz := m.space | m.tab
	// The scalar scanner emits single digits directly, without cache
	// probes. Prefer it when digits occupy most of a window.
	if ^(letters|m.digit|punct|horiz|m.newline) != 0 || m.newline&(horiz<<1) != 0 || bits.OnesCount64(m.digit) > 32 {
		return 0
	}
	// Whitespace can extend to a later newline. If indentation after a
	// newline reaches beyond the window, defer the split until we see it all.
	if end := bits.Len64(^horiz); end <= wordStride+2 && (m.newline<<1)>>end != 0 {
		return 0
	}

	// Tekken's punctuation suffix accepts both newlines and slashes.
	// Treat a slash run after punctuation and newlines as part of that
	// suffix. Let the scalar scanner handle multiple runs or missing context.
	if pattern.slashSuffix() {
		start := m.slash & (m.newline << 1)
		if start&(start-1) != 0 {
			return 0
		}
		if start != 0 {
			prev := bits.Len64((start-1)&^m.newline) - 1
			if prev < 0 {
				return 0
			}
			if punct&(1<<prev) != 0 {
				// Adding the first bit carries through the run of ones.
				run := m.slash &^ (m.slash + start)
				if run>>wordStride != 0 {
					return 0
				}
				punct &^= run
				m.newline |= run
			}
		}
	}

	// A punctuation prefix joins a word only when it isn't already part
	// of a punctuation run (".foo" vs "..foo" or " .foo").
	prefix := punct &^ ((punct | m.space) << 1)
	joined := letters & ((letters | horiz | prefix) << 1)
	if pattern.splitsCase() {
		joined &^= m.upper & (m.lower << 1)
	}
	joined |= punct & ((punct | m.space) << 1)
	joined |= m.newline & ((punct | m.newline) << 1)

	// Leave the last horizontal space for the next word. DeepSeek has
	// already isolated digit runs at an earlier stage.
	next := horiz >> 1
	if pattern.isolated() {
		next |= m.digit >> 1
	}
	joined |= horiz & (horiz << 1) & next
	if pattern.leftTriples() || pattern == tekkenWords {
		// Four or more digits require grouping from the correct end.
		pairs := m.digit & (m.digit << 1)
		if pairs&(pairs<<2) != 0 {
			return 0
		}
		joined |= pairs
	}
	return ^joined
}

// Overlap by eight bytes. Three bytes of history cover the longest
// lookbehind and five bytes of lookahead keep short indentations local.
const wordStride = 56

func (e *encoder) words(s string, ids []int32) []int32 {
	pc := e.pieces
	e.tables = pc.tables.Load()
	if pc.spans {
		return e.spans(s, ids)
	}
	if pc.pattern == 0 {
		return e.sentencePieces(s, ids)
	}
	if len(s) < 128 {
		return e.scalarWords(s, ids)
	}
	table := &asciiClasses
	if pc.pattern == llamaWords || pc.pattern == qwenWords || pc.pattern == qwenMarkWords || pc.pattern.joinsContractions() {
		table = &contractionClasses
	}

	raw := []byte(s)
	entries := &e.tables.entries
	var blocks [8]wordMasks
	start, base := 0, 0
	for len(s)-base >= 64 {
		count := min(len(blocks), 1+(len(s)-base-64)/wordStride)
		classify(s[base:base+(count-1)*wordStride+64], table, &blocks)
		for i := range count {
			pos := base
			mask := blocks[i].starts(pc.pattern)
			if mask == 0 {
				// Re-scan the pending word through a safe restart point.
				// Group consecutive rejected windows so dense Unicode or
				// numeric text is scanned once per batch.
				for j := i + 1; j < count && blocks[j].starts(pc.pattern) == 0; j++ {
					pos += wordStride
				}
				end := e.cut(s, pos+64, len(s))
				if end < 0 {
					end = len(s)
				}
				ids = e.scalarWords(s[start:end], ids)
				start, base = end, end
				break
			}
			base += wordStride
			// Only the first window after a restart has no history.
			if pos == start {
				mask &^= 1
			} else {
				mask &^= 7
			}
			mask &= (1 << (wordStride + 3)) - 1
			for ; mask != 0; mask &= mask - 1 {
				end := pos + bits.TrailingZeros64(mask)
				n := end - start
				if n <= 8 && start+8 <= len(raw) {
					key, hash := shortKey(raw[start:start+8], n)
					entry := &entries[hash>>(64-shortBits)]
					if entry.key.Load() == key {
						ids = entry.appendIDs(ids)
					} else {
						ids = e.cacheMiss(s[start:end], key, hash, ids)
					}
				} else {
					ids = e.cachedPiece(s[start:end], ids)
				}
				start = end
			}
		}
	}
	return e.scalarWords(s[start:], ids)
}
