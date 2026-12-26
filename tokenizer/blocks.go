package tokenizer

import (
	"math"
	"math/bits"
	"strings"
	"unicode/utf8"
)

// A bit in a mask describes the byte at that position in a 64-byte window.
// Punctuation includes slashes. Bytes in other are left to addRunes.
type wordMasks struct {
	letter, upper, digit, punct, slash, horiz, space, newline, other uint64
}

// Four flags tell the classes apart. They are 16 bits apart, so shifting them
// by the position in a group collects the flags of 16 bytes.
type byteClasses [256]uint64

const (
	letterFlag uint64 = 1 << (16 * iota)
	otherFlag         // upper case, tab, slash or newline
	horizFlag
	punctFlag // digits and newlines have the last two
)

var asciiClasses = func() (t byteClasses) {
	for b := range t {
		switch {
		case 'a' <= b && b <= 'z':
			t[b] = letterFlag
		case 'A' <= b && b <= 'Z':
			t[b] = letterFlag | otherFlag
		case '0' <= b && b <= '9':
			t[b] = horizFlag | punctFlag
		case b == '\n' || b == '\r':
			t[b] = horizFlag | punctFlag | otherFlag
		case b == ' ':
			t[b] = horizFlag
		case b == '\t':
			t[b] = horizFlag | otherFlag
		case b == '/':
			t[b] = punctFlag | otherFlag
		case b == '\'':
			// contractions need a closer look
		case '!' <= b && b <= '~':
			t[b] = punctFlag
		}
	}
	return t
}()

func group8(s []byte, t *byteClasses) uint64 {
	_ = s[7]
	return t[s[0]] | t[s[1]]<<1 | t[s[2]]<<2 | t[s[3]]<<3 |
		t[s[4]]<<4 | t[s[5]]<<5 | t[s[6]]<<6 | t[s[7]]<<7
}

// classify writes one mask set per complete 64-byte window, 56 bytes
// apart. The caller passes text covering at most len(dst) windows.
func classify(s []byte, dst *[8]wordMasks) {
	t := &asciiClasses
	next := group8(s, t)
	for i := 0; len(s) >= 64; i++ {
		first := next
		next = group8(s[56:], t) // windows overlap by eight bytes
		a := first | group8(s[8:], t)<<8
		b := group8(s[16:], t) | group8(s[24:], t)<<8
		c := group8(s[32:], t) | group8(s[40:], t)<<8
		d := group8(s[48:], t) | next<<8
		// Collect each flag for the whole window.
		const even = 0x0000ffff0000ffff
		a, b = a&even|b&even<<16, a>>16&even|b&^even
		c, d = c&even|d&even<<16, c>>16&even|d&^even
		letter, horiz := uint64(uint32(a))|c<<32, a>>32|c>>32<<32
		other, punct := uint64(uint32(b))|d<<32, b>>32|d>>32<<32

		both := horiz & punct
		dst[i] = wordMasks{
			letter: letter, upper: letter & other,
			digit: both &^ other, newline: both & other,
			punct: punct &^ both, slash: punct &^ both & other,
			horiz: horiz &^ both, space: horiz &^ both &^ other,
			other: ^(letter | horiz | punct),
		}
		s = s[wordStride:]
	}
}

// A wordScanner applies the alternatives in words.go to whole windows. Each
// window repeats eight bytes of the one before it. The fields describe the first
// of those bytes where the result depends on earlier text.
type wordScanner struct {
	pattern wordPattern
	s       string

	suffix        uint64 // newlines and slashes that end punctuation
	groups        uint64 // starts of digit groups
	prefixed      uint64 // letters after punctuation
	joined, split uint64 // bytes of a contraction, and the byte after it
	history       uint64 // bytes that don't start a word
	lower         uint64 // lowercase letters in the first word, if any
}

// starts returns the bytes of a window where words start. Shifting a mask left
// tests the preceding byte. It returns false if the window needs the general
// splitter. Only the first window is known to start with a word.
func (w *wordScanner) starts(m *wordMasks, base int, first bool) (uint64, bool) {
	pattern := w.pattern
	var x runeMasks
	if m.other != 0 {
		var ok bool
		if x, ok = w.addRunes(m, base); !ok {
			return 0, false
		}
	}
	if pattern == gpt2Words {
		return w.gpt2Starts(m, &x, base, first), true
	}
	letters, punct, horiz, newline := m.letter, m.punct, m.horiz, m.newline
	lines := pattern == lagunaWords // every line break starts a word
	if lines && !w.lineBreaks(newline, base) || !w.indented(horiz, newline, base, lines) {
		return 0, false
	}

	// Runs of CJK are isolated at an earlier stage. Nothing joins across edge.
	edge := x.cjk ^ x.cjk<<1
	if !first {
		edge &^= 1
	}
	after := func(mask uint64) uint64 { return mask << 1 &^ edge }

	// Newlines can end punctuation, together with slashes in some patterns.
	blank := horiz & (newline >> 1)
	slash := m.slash
	if !pattern.slashSuffix() {
		slash = 0
	}
	if lines {
		blank = 0
	} else if blank|newline&(slash>>1)|newline>>wordStride&1|w.suffix != 0 {
		runs := newline | slash
		suffix := fill(newline&after(punct)|w.suffix&runs, runs)
		w.suffix = suffix >> wordStride
		punct &^= suffix
		newline |= suffix
		if blank != 0 {
			// Whitespace through its last newline is one piece.
			blank = bits.Reverse64(fill(bits.Reverse64(blank), bits.Reverse64(horiz)))
			blank = blank&after(horiz|newline&^suffix) | newline&after(horiz)
		}
	}

	// A punctuation prefix joins a word only when it isn't already part
	// of a punctuation run (".foo" vs "..foo" or " .foo").
	prefix := punct &^ after(punct|m.space) &^ x.rest
	if x.rest != 0 {
		prefix = x.lastBytes(prefix&^x.unsure | x.prefix)
	}
	joined := blank | letters&after(letters|horiz)
	if pattern == deepSeekWords {
		// Only ASCII punctuation joins, and only the ASCII letters after it.
		ascii := letters &^ x.letter
		start := ascii & (prefix << 1) &^ (x.rest << 1)
		joined |= start
		if !first {
			start = start&^7 | w.prefixed&^(w.prefixed<<1)&ascii
		}
		sum := ascii + start // carries to the byte after each word
		joined &^= sum & x.letter &^ x.rest
		w.prefixed = ascii &^ sum >> wordStride & 7
	} else {
		joined |= letters & after(prefix)
	}
	upper := m.upper | x.upper
	if pattern.splitsCase() {
		if !pattern.isolated() && x.mark&(punct<<1)&^(prefix<<1)&^x.rest != 0 {
			return 0, false // marks extend a run of punctuation
		}
		joined &^= upper &^ (upper << 1) & after(letters&^x.uncased)
		if capitals := upper & after(x.uncased) &^ x.rest; capitals != 0 {
			if x.quote|w.split != 0 {
				return 0, false
			}
			split, ok := w.capitals(capitals, upper, letters, x.uncased, edge, joined|x.rest, first)
			if !ok {
				return 0, false
			}
			joined &^= split
		}
	}
	joined |= punct & after(punct|m.space)
	joined |= newline & (newline << 1)
	if !lines {
		joined |= newline & after(punct)
	}

	// Leave the last horizontal space for the next word, unless an earlier
	// stage has isolated what follows.
	next := horiz >> 1
	switch {
	case pattern.isolated():
		next |= (m.digit | x.cjk) >> 1
	case lines:
		next |= newline >> 1
	}
	if m.digit != 0 || w.groups != 0 {
		groups, isolated, ok := w.digitGroups(m.digit, base, first)
		if !ok {
			return 0, false
		}
		next |= isolated >> 1
		joined |= m.digit &^ groups
	}
	joined |= horiz&(horiz<<1)&next | x.rest

	if x.quote|w.joined|w.split != 0 {
		joined = w.contractions(x.quote, after(letters), joined, base, first)
	}
	if pattern.splitsCase() {
		if !first {
			joined = joined&^7 | w.history
		}
		w.history = joined >> wordStride & 7
		lower := letters &^ (upper | x.uncased) & (1<<wordStride - 1)
		if starts := ^joined & (1<<(wordStride+1) - 1); starts != 0 {
			w.lower = 0
			lower >>= (bits.Len64(starts) - 1) & 63
		}
		w.lower |= lower
	}
	return ^joined, true
}

// In GPT-2's pattern only a space can come before a word, and numbers are words.
func (w *wordScanner) gpt2Starts(m *wordMasks, x *runeMasks, base int, first bool) uint64 {
	white := m.horiz | m.newline
	joined := x.rest | white&(white<<1)&(white>>1)
	joined |= m.letter & ((m.letter | m.space) << 1)
	joined |= m.punct & ((m.punct | m.space) << 1)
	joined |= m.digit & ((m.digit | m.space) << 1)
	return ^w.contractions(x.quote, m.letter<<1, joined, base, first)
}

// lineBreaks reports whether all newlines are \n or \r\n.
func (w *wordScanner) lineBreaks(newline uint64, base int) bool {
	for ; newline != 0; newline &= newline - 1 {
		if i := base + bits.TrailingZeros64(newline); w.s[i] == '\r' && (i+1 == len(w.s) || w.s[i+1] != '\n') {
			return false
		}
	}
	return true
}

// Whitespace joins a later newline. indented looks past the window for the end
// of its indentation, and returns false if that isn't text.
func (w *wordScanner) indented(horiz, newline uint64, base int, lines bool) bool {
	end := bits.Len64(^horiz)
	if end > wordStride+2 || (newline<<1)>>end == 0 {
		return true
	}
	for _, b := range []byte(w.s[min(base+64, len(w.s)):]) {
		if b != ' ' && b != '\t' {
			return b > ' ' && b < utf8.RuneSelf || lines && b == '\n'
		}
	}
	return true
}

// Letters without a case go either way. Capitals after them start a word if the
// word has a lowercase letter before them, or no letter after.
func (w *wordScanner) capitals(capitals, upper, letters, uncased, edge, joined uint64, first bool) (split uint64, ok bool) {
	if !first {
		joined = joined&^7 | w.history
	}
	for ; capitals != 0; capitals &= capitals - 1 {
		i := bits.TrailingZeros64(capitals)
		end := i + bits.TrailingZeros64(^(upper >> i))
		if end >= 64 {
			return 0, false
		}
		before := uint64(1)<<i - 1
		lower := letters &^ (upper | uncased) & before
		if start := bits.Len64(before &^ (joined &^ split)); start > 0 {
			lower >>= start - 1
		} else {
			lower |= w.lower
		}
		if lower != 0 || letters&^edge>>end&1 == 0 {
			split |= 1 << i
		}
	}
	return split, true
}

// contractions joins each one, and separates it from the text after it.
func (w *wordScanner) contractions(quotes, afterLetter, joined uint64, base int, first bool) uint64 {
	in, out := w.joined, w.split
	joined = joined&^out | in
	for ; quotes != 0; quotes &= quotes - 1 {
		i := bits.TrailingZeros64(quotes)
		if i < 3 && !first || i >= wordStride+3 {
			continue // part of another window
		}
		// It continues a word, or is one.
		if w.pattern.joinsContractions() {
			if afterLetter&^out>>i&1 == 0 {
				continue
			}
		} else if joined>>i&1 != 0 {
			continue
		}
		if n := w.pattern.contractionLen(w.s[base+i:]); n > 0 {
			in |= (1<<n - 2) << i
			if w.pattern.joinsContractions() {
				in |= 1 << i
			}
			out |= 1 << (i + n)
		}
	}
	w.joined, w.split = in>>wordStride, out>>wordStride
	return joined&^out | in
}

// digitGroups returns the digits that start a word, and which runs of digits an
// earlier stage isolates.
func (w *wordScanner) digitGroups(digit uint64, base int, first bool) (groups, isolated uint64, ok bool) {
	pairs := digit & (digit << 1)
	long := pairs&(pairs<<2) != 0 // four digits or more
	groups = digit &^ (digit << 1)
	switch {
	case w.pattern == northWords || long && w.pattern == tekkenWords:
		return w.alignedGroups(digit, base)
	case w.pattern.leftTriples():
		if long {
			if !first {
				groups = groups&^1 | w.groups
			}
			for t := groups; t != 0; groups |= t {
				t = t << 1 & digit
				t = t << 1 & digit
				t = t << 1 & digit
			}
		}
		w.groups = groups >> wordStride
	case w.pattern != tekkenWords:
		groups = digit
	}
	return groups, 0, true
}

// alignedGroups counts groups of three from the end of each run of digits. North
// isolates those runs, and counts from the start of others, before a letter.
func (w *wordScanner) alignedGroups(digit uint64, base int) (groups, isolated uint64, ok bool) {
	for t := digit &^ (digit << 1); t != 0; t &= t - 1 {
		first := base + bits.TrailingZeros64(t)
		start, end := first, first
		for start > 0 && w.s[start-1]-'0' < 10 {
			start--
		}
		for end < len(w.s) && w.s[end]-'0' < 10 {
			end++
		}
		before, _ := utf8.DecodeLastRuneInString(w.s[:start])
		next, _ := utf8.DecodeRuneInString(w.s[end:])
		if end-start > 64 || (properties(before)|properties(next))&isNumber != 0 {
			return 0, 0, false
		}
		at := start
		if w.pattern != northWords || end == len(w.s) || !wordRune(next) {
			at += (end-start-1)%3 + 1
			if w.pattern == northWords {
				isolated |= 1 << (first - base)
			}
		}
		groups |= 1 << (first - base)
		for ; at < end; at += 3 {
			if i := at - base; i >= 0 && i < 64 {
				groups |= 1 << i
			}
		}
	}
	return groups, isolated, true
}

// runeMasks describe the characters outside ASCII in a window. Every byte of a
// character has its class, and all but the first are in rest.
type runeMasks struct {
	rest, letter, upper, uncased, mark, cjk uint64
	unsure, prefix                          uint64 // punctuation at the start of the window, and if it can start a word
	quote                                   uint64 // apostrophes that can start a contraction
}

// lastBytes moves each bit from the first to the last byte of a character.
func (x *runeMasks) lastBytes(mask uint64) uint64 {
	for range utf8.UTFMax - 1 {
		mask |= mask << 1 & x.rest
	}
	return mask
}

// addRunes adds characters outside ASCII and apostrophes to the masks. It
// returns false for anything they can't describe.
func (w *wordScanner) addRunes(m *wordMasks, base int) (x runeMasks, ok bool) {
	p, s := w.pattern, w.s
	for left := m.other; left != 0; {
		i := bits.TrailingZeros64(left)
		first := base + i
		if s[first] == '\'' {
			m.punct |= 1 << i
			if p.contractions() {
				x.quote |= 1 << i
			}
			left &= left - 1
			continue
		}
		for i == 0 && first > max(0, base-3) && s[first]&0xc0 == 0x80 {
			first-- // starts before the window
		}
		var r rune
		size := 2
		if b := s[first:]; len(b) > 1 && b[0]-0xc2 < 0xe0-0xc2 && b[1]&0xc0 == 0x80 {
			r = rune(b[0]&0x1f)<<6 | rune(b[1]&0x3f)
		} else {
			r, size = utf8.DecodeRuneInString(b)
		}
		end := first + size - base
		if r < utf8.RuneSelf || size == 1 || end <= i {
			return x, false
		}
		span := uint64(1)<<end - 1<<i
		left &^= span
		x.rest |= span
		if first == base+i {
			x.rest &^= 1 << i
		}
		if p.isolated() && isolatedCJK(r) {
			x.cjk |= span
		}
		flags := properties(r)
		switch {
		case flags&isLetter != 0 || flags&isMark != 0 && p.joinsMarks():
			m.letter |= span
			x.letter |= span
			if flags&isUpper != 0 {
				x.upper |= span
			} else if flags&isLower == 0 {
				x.uncased |= span
			}
			if flags&isMark != 0 {
				x.mark |= span
			}
		case flags&(isNumber|isSpace) != 0 || p.isolated() && flags&isPunctuationOrSymbol == 0:
			return x, false
		default:
			m.punct |= span
			if i == 0 && first > 0 {
				before, _ := utf8.DecodeLastRuneInString(s[:first])
				flags := properties(before)
				if flags&isMark != 0 || before == '/' && p.slashSuffix() {
					return x, false // these can end a word or punctuation
				}
				x.unsure = span
				if flags&(isLetter|isNumber|isSpace) != 0 && before != ' ' || p.isolated() && isolatedCJK(r) != isolatedCJK(before) {
					x.prefix = span
				}
			}
		}
	}
	return x, true
}

// fill extends each start to the end of its run.
func fill(start, runs uint64) uint64 {
	for n := 1; n < 64; n *= 2 {
		start |= runs & (start << n)
		runs &= runs << n
	}
	return start
}

func (m *wordMasks) caseChanges() uint64 { return m.upper &^ (m.upper << 1) & (m.letter << 1) }

// Overlap by eight bytes. Three bytes of history cover the longest
// lookbehind and five bytes of lookahead keep short indentations local.
const wordStride = 56

// Text shorter than a window is padded with something that doesn't change how it
// ends.
var dots, spaces = padding("."), padding(" ")

func padding(s string) [64 + wordStride]byte {
	return [64 + wordStride]byte([]byte(strings.Repeat(s, 64+wordStride)))
}

func (e *encoder) words(s string, ids []int32) []int32 {
	pc := e.pieces
	if e.tables == nil {
		e.tables = pc.acquire()
	}
	if len(s) > math.MaxInt32 { // positions use 32 bits
		return e.generalWords(s, ids)
	}
	if pc.pattern == 0 {
		return e.sentencePieces(s, ids)
	}
	// Looking up ends can't tell parts of words from whole ones.
	cutCases := pc.joins != nil && !pc.pattern.splitsCase() && !e.ignoreMerges
	scanner := wordScanner{pattern: pc.pattern, s: s}
	blocks, ends := &e.blocks, &e.ends
	// Find the ends of many words before looking any of them up, so that
	// neither step depends on how many words a window has. Cuts inside the
	// last word wait for its end, because a new scan can't start at them.
	n, whole := 0, 0
	start, base := 0, 0
	for base < len(s) {
		left := len(s) - base
		count := min(len(blocks), 1+(left-64)/wordStride)
		if left >= 64 {
			classify([]byte(s[base:base+(count-1)*wordStride+64]), blocks)
		} else {
			tail := dots
			if last := s[len(s)-1]; last == ' ' || last == '\t' || pc.pattern == gpt2Words && last < ' ' {
				tail = spaces
			}
			copy(tail[:], s[base:])
			count = 1 + (left-1)/wordStride
			classify(tail[:64+(count-1)*wordStride], blocks)
		}
		last, ok := start, true
		for i := range count {
			// Only the first window after a restart has no history.
			first := base == last
			var mask uint64
			if mask, ok = scanner.starts(&blocks[i], base, first); !ok {
				break
			}
			known := uint64(7)
			if first {
				known = 1
			}
			const window = 1<<(wordStride+3) - 1
			mask = mask & window &^ known
			if left := len(s) - base; left < 64 {
				mask &= 1<<left - 1
			}
			var cuts uint64
			if cutCases && n < len(ends)/4 && base >= 4 && base+68 <= len(s) {
				changes := blocks[i].caseChanges()
				cuts = pc.joins.cuts(s[base-4:base+68], changes&^mask&^7&window)
			}
			if mask != 0 {
				last = base + bits.Len64(mask) - 1
				whole = n + bits.OnesCount64((mask|cuts)<<bits.LeadingZeros64(mask))
			}
			n = appendEnds(ends, n, mask|cuts, base)
			base += wordStride
		}
		if ok && base >= len(s) {
			ends[n] = uint32(len(s))
			n++
			whole = n
		}
		ids = e.encodeWords(s, start, ends[:whole], ids)
		start = last
		n = copy(ends[:], ends[whole:n])
		whole = 0
		if !ok {
			// Split the pending word through a safe restart point.
			end := e.cut(s, min(base+64, len(s)), len(s))
			if end < 0 {
				end = len(s)
			}
			ids = e.generalWords(s[start:end], ids)
			start, base, n = end, end, 0
			scanner = wordScanner{pattern: pc.pattern, s: s}
		}
	}
	return ids
}

// generalWords handles text that the masks can't describe.
func (e *encoder) generalWords(s string, ids []int32) []int32 {
	e.forEachPartChunk(s, func(c encodeChunk) { ids = e.word(c.text, len(c.text), ids) })
	return ids
}

// appendEnds stores the position of every bit in a mask. Groups of 16 avoid
// a branch that depends on the number of words.
func appendEnds(ends *[1024]uint32, n int, mask uint64, base int) int {
	count := bits.OnesCount64(mask)
	for i := 0; i < count; i += 16 {
		group := (*[16]uint32)(ends[n+i:])
		for j := range group {
			group[j] = uint32(base + bits.TrailingZeros64(mask))
			mask &= mask - 1
		}
	}
	return n + count
}

func (e *encoder) encodeWords(s string, start int, ends []uint32, ids []int32) []int32 {
	for {
		var n int
		ids, n = e.tables.hits(s, start, ends, ids)
		if n > 0 {
			start = int(ends[n-1])
		}
		if n == len(ends) {
			return ids
		}
		end := int(ends[n])
		if end-start > maxPieceKey {
			ids = e.longWord(s[start:], end-start, ids)
		} else {
			key, hash := e.tables.key(s[start:], end-start, 0)
			ids = e.cacheMiss(s[start:end], key, hash, ids)
		}
		start, ends = end, ends[n+1:]
	}
}
