//go:build !arm64 || purego

package tokenizer

var (
	asciiClasses       = classBits(wordClasses(false))
	contractionClasses = classBits(wordClasses(true))
)

// One byte per class. Shifting the bit by the position in an eight-byte
// group lets us collect all eight classes with a single table lookup per byte.
func classBits(classes [128]byte) (table [256]uint64) {
	for b, class := range classes {
		if class != 0 {
			table[b] = 1 << (8 * (class - 1))
		}
	}
	return table
}

func group8(s string, t *[256]uint64) uint64 {
	_ = s[7]
	return t[s[0]] | t[s[1]]<<1 | t[s[2]]<<2 | t[s[3]]<<3 |
		t[s[4]]<<4 | t[s[5]]<<5 | t[s[6]]<<6 | t[s[7]]<<7
}

// Swap alternate lanes of a and b during the 8x8 byte transpose.
func transpose(a, b, mask uint64, width uint) (uint64, uint64) {
	return a&mask | (b&mask)<<width, (a>>width)&mask | b&^mask
}

func classify(s string, table *[256]uint64, dst *[8]wordMasks) {
	for i := 0; len(s) >= 64; i++ {
		// Group by class instead of byte position, first within pairs,
		// then groups of four, then the full window.
		const bytes = 0x00ff00ff00ff00ff
		const pairs = 0x0000ffff0000ffff
		const quads = 0x00000000ffffffff
		a, b := transpose(group8(s, table), group8(s[8:], table), bytes, 8)
		c, d := transpose(group8(s[16:], table), group8(s[24:], table), bytes, 8)
		e, f := transpose(group8(s[32:], table), group8(s[40:], table), bytes, 8)
		g, h := transpose(group8(s[48:], table), group8(s[56:], table), bytes, 8)
		a, c = transpose(a, c, pairs, 16)
		b, d = transpose(b, d, pairs, 16)
		e, g = transpose(e, g, pairs, 16)
		f, h = transpose(f, h, pairs, 16)
		a, e = transpose(a, e, quads, 32)
		b, f = transpose(b, f, quads, 32)
		c, g = transpose(c, g, quads, 32)
		d, h = transpose(d, h, quads, 32)
		dst[i] = wordMasks{a, b, c, d, e, f, g, h}
		s = s[wordStride:]
	}
}
