package tokenizer

import (
	"encoding/binary"
	"hash/maphash"
	"math/bits"
	"math/rand/v2"
	"sync/atomic"
	"unicode/utf8"
)

// Entries belong to one tokenizer. Writers claim an empty slot, fill it,
// then publish it with an atomic store. Readers never wait or observe a
// partial value. A full set of probes falls back to ordinary ranked merges.
// Copy short spellings and IDs into fixed storage so no prompt is pinned.
// Long entries publish the length and wordPart in the low byte, and the number
// of IDs in the remaining bits.
const (
	pieceWriting  = 255
	pieceOverflow = 254 // use the long table when the IDs don't fit here
)

// A pieceKey holds up to 15 bytes, then the length in four bits and whether
// this is part of a word. Entries keep their number of IDs in the other three
// bits, which are zero in a key.
type pieceKey struct{ lo, hi uint64 }

const (
	maxPieceKey = 15
	pieceIDs    = 7 << 60
	wordPart    = 1 << 63
)

type pieceEntry struct {
	hi  atomic.Uint64 // published last
	lo  uint64
	ids [4]int32
}

type longEntry struct {
	ready atomic.Uint32
	text  [40]byte
	ids   [9]int32
}

const (
	initialPairs = 1 << 12 // 512 KiB across both tables
	fullPairs    = 1 << 17 // 16 MiB
)

type piecePairs [][2]pieceEntry // a pair fits in one cache line

func (p piecePairs) at(hash uint64) *[2]pieceEntry {
	// Take the high bits of the hash for either table size.
	i, _ := bits.Mul64(hash, uint64(len(p)))
	return &p[i]
}

// longSlot scales a hash to one of n long entries, and to the step to the
// next one to try. Dividing by a length that isn't constant costs more.
func longSlot(hash, n uint64) (at, step uint64) {
	at, _ = bits.Mul64(hash, n)
	step, _ = bits.Mul64(hash*0x9e3779b97f4a7c15, n-1)
	return at, step + 1
}

// Words up to 15 bytes use a packed key. Longer words and collisions
// use the second table, with exact byte checks. Both arrays are pointer-free.
type pieceTables struct {
	pairs piecePairs
	long  []longEntry
	mul   pieceKey // random hash multipliers
	// Lookups that found every slot taken. The small tables also count
	// their entries here.
	pressure atomic.Int64
	users    atomic.Int64
	spare    *pieceTables // previous full-size tables, possibly still in use
}

// limit is the pressure at which tables are replaced. The small ones grow
// when a quarter full, because crowded tables slow every lookup down.
func (t *pieceTables) limit() int64 {
	if len(t.pairs) == initialPairs {
		return initialPairs / 2
	}
	return fullPairs / 16
}

func newPieceTables() *pieceTables {
	return makePieceTables(initialPairs)
}

func makePieceTables(n int) *pieceTables {
	return &pieceTables{
		pairs: make(piecePairs, n),
		long:  make([]longEntry, n*64/80), // same byte budget as the pairs
		mul:   pieceKey{rand.Uint64() | 1, rand.Uint64() | 1},
	}
}

// Only full-size tables are reused. A replacement can race the first
// load, so check again after pinning them, before touching any entries.
func (pc *pieceCache) acquire() *pieceTables {
	for {
		t := pc.tables.Load()
		if len(t.pairs) == initialPairs {
			return t
		}
		t.users.Add(1)
		if t == pc.tables.Load() {
			return t
		}
		t.users.Add(-1)
	}
}

func (t *pieceTables) release() {
	if len(t.pairs) == fullPairs {
		t.users.Add(-1)
	}
}

// Only the caller that reaches the limit replaces the tables.
// Start small again after filling the large arrays. This lets other
// encoders finish with them before we need to clear them for reuse.
func (pc *pieceCache) replace(t *pieceTables) {
	var next *pieceTables
	switch {
	case len(t.pairs) == fullPairs:
		next = newPieceTables()
		next.spare = t
	case t.spare == nil:
		next = makePieceTables(fullPairs)
	case t.spare.users.Load() != 0:
		// Keep encoding with the small tables and retry on further pressure.
		t.pressure.Store(0)
		return
	default:
		next = t.spare
		clear(next.pairs)
		clear(next.long)
		next.pressure.Store(0)
		next.mul = pieceKey{rand.Uint64() | 1, rand.Uint64() | 1}
	}
	pc.tables.Store(next)
}

type pieceCache struct {
	pattern wordPattern
	pairs   *pairs // characters that tokens have together, without a pattern
	joins   *joins // nil if words are never cut
	tables  atomic.Pointer[pieceTables]
	seed    maphash.Seed
}

// preparePieces sets up the cache if the masks cover every stage of the
// pretokenizer.
func (t *Tokenizer) preparePieces() {
	pts := t.pretokenizer
	for _, pt := range pts {
		if pt.prefixSpace || pt.invert {
			return
		}
	}
	var pattern wordPattern
	switch {
	case t.inlineSpaces && t.spaceJoins != nil:
	case t.typ != TokenizerBPE || t.normalizeSpaces:
		return
	case len(pts) == 1 && pts[0].words != 0 && pts[0].words != numberTriples && pts[0].words != cjkRuns && !pts[0].words.isolated():
		pattern = pts[0].words
	case len(pts) == 3 && pts[0].words == numberTriples && pts[1].words == cjkRuns && pts[2].words.isolated():
		pattern = pts[2].words
	case len(pts) == 2 && pts[0].first == northWords && pts[1].words == o200kWords,
		len(pts) == 2 && pts[0].first == lagunaWords && pts[1].words == qwenWords:
		pattern = pts[0].first
	default:
		return
	}
	pc := &pieceCache{pattern: pattern, seed: maphash.MakeSeed()}
	pc.tables.Store(newPieceTables())
	t.pieces = pc
	if pattern == 0 {
		pc.pairs = newPairs(t.vocab)
	} else {
		pc.joins = t.newJoins()
	}
}

// pairs holds the characters that are next to each other in some token. As with
// spaceJoins, a merge can never join any others. The inline normalizer maps
// spaces to ▁.
type pairs struct {
	ascii [utf8.RuneSelf][utf8.RuneSelf]uint8 // 1 for pairs that are not in a token
	other joins                               // hashes of the rest
}

func newPairs(v *Vocabulary) *pairs {
	p := new(pairs)
	for a := range p.ascii {
		for b := range p.ascii[a] {
			p.ascii[a][b] = 1
		}
	}
	for spelling := range v.Reverse {
		prev := rune(-1)
		for _, r := range spelling {
			if r == '▁' {
				r = ' '
			}
			if prev >= 0 && prev|r < utf8.RuneSelf {
				p.ascii[prev][r] = 0
			} else if prev >= 0 {
				word, bit := joinBit(uint64(prev)<<32 | uint64(r))
				p.other[word] |= 1 << bit
			}
			prev = r
		}
	}
	return p
}

func (p *pairs) apart(a, b rune) bool {
	if a == '▁' {
		a = ' '
	}
	if b == '▁' {
		b = ' '
	}
	if a|b < utf8.RuneSelf {
		return p.ascii[a][b] != 0
	}
	word, bit := joinBit(uint64(a)<<32 | uint64(b))
	return p.other[word]>>bit&1 == 0
}

// joins tells where a merge might join the text on both sides of a position.
// Where none can, the sides encode separately. That cuts identifiers into known
// words, and text without spaces into short pieces. This is a set of hashes of
// the bytes around every place where a merge joins two such sides.
type joins [1 << 14]uint64

const (
	nearBytes = 0x00001f1f1f1f0000 // two on each side, if either side of the merge is shorter than three
	farBytes  = 0x00ffffffffffff00 // three on each side, for the rest
)

func joinBit(x uint64) (i, bit uint64) {
	h := x * 0x9e3779b97f4a7c15 >> 44
	return h >> 6, h & 63
}

// canCut reports whether words may be cut between two bytes: where the case
// changes, and next to characters of three or more bytes.
func canCut(a, b byte) bool {
	switch {
	case a-'a' < 26:
		return b-'A' < 26 || b >= 0xe0
	case a-'A' < 26:
		return b >= 0xe0
	default:
		return a >= 0x80 && (b >= 0xe0 || b-'a' < 26 || b-'A' < 26)
	}
}

// newJoins looks inside every token, since each merge makes one.
func (t *Tokenizer) newJoins() *joins {
	if t.vocab.aliased || !t.plainSymbols() {
		return nil
	}
	j := new(joins)
	for _, s := range t.vocab.Values {
		for i := 1; i < len(s); i++ {
			if canCut(s[i-1], s[i]) {
				j.add(s[:i], s[i:])
			}
		}
	}
	return j
}

func (j *joins) add(left, right string) {
	var text [8]byte
	copy(text[max(0, 4-len(left)):4], left[max(0, len(left)-4):])
	copy(text[4:], right)
	mask := uint64(farBytes)
	before, after := 1, 1
	if len(left) < 3 || len(right) < 3 {
		mask = nearBytes
		// Any byte can be next to a side that has only one.
		if len(left) == 1 {
			before = 32
		}
		if len(right) == 1 {
			after = 32
		}
	}
	x := binary.LittleEndian.Uint64(text[:]) & mask
	for i := range before {
		for k := range after {
			word, bit := joinBit(x | uint64(i)<<16 | uint64(k)<<40)
			j[word] |= 1 << bit
		}
	}
}

// has takes the four bytes on each side of a position.
func (j *joins) has(x uint64) uint64 {
	i1, b1 := joinBit(x & nearBytes)
	i2, b2 := joinBit(x & farBytes)
	return (j[i1]>>b1 | j[i2]>>b2) & 1
}

// wide reports whether text may have characters of three or more bytes.
func wide(s string) bool {
	for ; len(s) >= 8; s = s[8:] {
		if x := binary.LittleEndian.Uint64([]byte(s[:8])); x&(x<<1)&(x<<2)&0x8080808080808080 != 0 {
			return true
		}
	}
	for i := range len(s) {
		if s[i] >= 0xe0 {
			return true
		}
	}
	return false
}

// longWord cuts a word of 16 bytes or more next to wide characters.
func (e *encoder) longWord(s string, n int, ids []int32) []int32 {
	j := e.pieces.joins
	if j == nil || !wide(s[:n]) {
		return e.cachedPiece(s[:n], 0, ids)
	}
	var inner uint64
	if e.ignoreMerges {
		// A token that no merges produce only replaces a whole word.
		inner = wordPart
	}
	start := 0
	for i := 1; i < n; i++ {
		if !canCut(s[i-1], s[i]) {
			continue
		}
		// The text before the last cut no longer matters.
		at := min(max(i-4, start), len(s)-8)
		x := binary.LittleEndian.Uint64([]byte(s[at : at+8]))
		x = x << (8 * max(at-i+4, 0)) >> (8 * max(i-4-at, 0))
		if j.has(x) == 0 {
			ids = e.lookup(s[start:], i-start, inner, ids)
			start = i
		}
	}
	if start == 0 {
		return e.cachedPiece(s[:n], 0, ids)
	}
	return e.lookup(s[start:], n-start, inner, ids)
}

// cuts returns the case changes that no merge can cross. The text starts
// four bytes before the window and ends four bytes after it.
func (j *joins) cuts(text string, changes uint64) (cuts uint64) {
	text = text[:72]
	// Few windows have more than two. Checking two every time avoids a
	// branch that depends on the text.
	for i := 0; i < 2 || changes != 0; i++ {
		at := bits.TrailingZeros64(changes)
		x := binary.LittleEndian.Uint64([]byte(text[at : at+8]))
		cuts |= changes & -changes &^ -j.has(x)
		changes &= changes - 1
	}
	return cuts
}

// cut finds a position where the text on both sides encodes separately. This is
// at the start of whitespace, or after a newline, outside any added token or NFC
// composition. Punctuation can absorb newlines.
func (t *Tokenizer) cut(s string, i, limit int) int {
	pattern := t.pieces.pattern
	for ; i < limit; i++ {
		a, b := s[i-1], s[i]
		if b != ' ' && b != '\t' && b != '\n' && a != '\n' {
			continue
		}
		prev, _ := utf8.DecodeLastRuneInString(s[:i])
		next, _ := utf8.DecodeRuneInString(s[i:])
		if a == '\n' && pattern != gpt2Words {
			// A slash can extend punctuation.
			if b == '/' || properties(next)&isSpace != 0 {
				continue
			}
		} else if properties(prev)&isSpace != 0 || a < ' ' || a == 127 {
			continue
		}
		if pattern == 0 {
			if !t.pieces.pairs.apart(prev, next) {
				continue
			}
		} else if b == '\n' && properties(prev)&(isLetter|isNumber) == 0 {
			continue
		}
		return i
	}
	return -1
}

// Plain text can be cut before its added tokens are found, unless they
// contain or strip whitespace. Apply Prepend before splitting so workers
// don't each add a prefix to their span.
func (p *parallelEncode) splitInput(input encodeInput, n int) bool {
	p.raw = !input.literal && input.segments == nil && !p.tok.hasPrepend &&
		!p.tok.specialTokenMatcher.spaces && !p.tok.normalizedTokenMatcher.spaces
	if p.raw {
		return p.splitText(input.text, n)
	}
	ok := true
	p.tok.forEachPart(input, func(c encodeChunk) {
		if ok && c.isSpecial {
			p.chunks = append(p.chunks, c)
		} else if ok {
			ok = p.splitText(c.text, n)
		}
	})
	return ok
}

// splitText returns false if there is no safe cut near a target. Then one worker
// encodes the whole input.
func (p *parallelEncode) splitText(s string, n int) bool {
	// Aim for four spans per worker and at least 2 KiB per span.
	n = min(4*n, len(s)/2048)
	start := 0
	for i := 1; i < n; i++ {
		pos := i * (len(s) / n)
		cut := p.tok.cut(s, pos, min(len(s), pos+1024))
		if cut < 0 {
			clear(p.chunks)
			p.chunks = p.chunks[:0]
			return false
		}
		p.chunks = append(p.chunks, encodeChunk{text: s[start:cut]})
		start = cut
	}
	p.chunks = append(p.chunks, encodeChunk{text: s[start:]})
	return true
}

// keyMasks clears the text after a word of each length.
var keyMasks = func() (masks [maxPieceKey + 1]pieceKey) {
	for n := range masks {
		masks[n] = pieceKey{1<<(8*min(n, 8)) - 1, 1<<(8*max(n-8, 0)) - 1}
	}
	return masks
}()

// key packs s[:n]. It reads 16 bytes, so it is faster with the text after the
// word as well.
func (t *pieceTables) key(s string, n int, part uint64) (key pieceKey, hash uint64) {
	var buf [16]byte
	var raw []byte
	if len(s) >= len(buf) {
		raw = []byte(s[:len(buf)])
	} else {
		copy(buf[:], s)
		raw = buf[:]
	}
	m := &keyMasks[n&maxPieceKey]
	key.lo = binary.LittleEndian.Uint64(raw) & m.lo
	key.hi = binary.LittleEndian.Uint64(raw[8:])&m.hi | uint64(n)<<56 | part
	return key, key.lo*t.mul.lo + key.hi*t.mul.hi
}

func (c *pieceEntry) matches(key pieceKey) bool {
	return (c.hi.Load()^key.hi)&^pieceIDs == 0 && c.lo == key.lo
}

func (c *pieceEntry) appendIDs(ids []int32) []int32 {
	n := int(c.hi.Load() >> 60 & 7)
	// A fixed-size copy avoids a branch on the number of IDs.
	if j := len(ids); j+len(c.ids) <= cap(ids) {
		*(*[4]int32)(ids[j : j+len(c.ids)]) = c.ids
		return ids[:j+n]
	}
	return append(ids, c.ids[:n]...)
}

// hits appends the IDs of consecutive words until one is not in the first
// pair it hashes to, and returns how many it found. Without calls, the loop
// keeps its state in registers.
func (t *pieceTables) hits(s string, from int, ends []uint32, ids []int32) ([]int32, int) {
	j, out := len(ids), ids[:cap(ids)]
	mul, pairs := t.mul, t.pairs
	start := uint32(from)
	for i, end := range ends {
		n, at := end-start, int(start)
		if n > maxPieceKey || at+16 > len(s) || j+4 > len(out) {
			return out[:j], i
		}
		raw := []byte(s[at : at+16])
		m := &keyMasks[n]
		lo := binary.LittleEndian.Uint64(raw) & m.lo
		hi := binary.LittleEndian.Uint64(raw[8:])&m.hi | uint64(n)<<56
		pair := pairs.at(lo*mul.lo + hi*mul.hi)
		c := &pair[0]
		state := c.hi.Load()
		if (state^hi)&^pieceIDs != 0 || c.lo != lo {
			c = &pair[1]
			state = c.hi.Load()
			if (state^hi)&^pieceIDs != 0 || c.lo != lo {
				return out[:j], i
			}
		}
		// A fixed-size copy avoids a branch on the number of IDs.
		*(*[4]int32)(out[j : j+4]) = c.ids
		j += int(state >> 60 & 7)
		start = end
	}
	return out[:j], len(ends)
}

// word encodes s[:n].
func (e *encoder) word(s string, n int, ids []int32) []int32 {
	if n == 1 && s[0] < 128 {
		return e.appendID(ids, e.vocab.byteIDs[s[0]])
	}
	if n > maxPieceKey {
		return e.longWord(s, n, ids)
	}
	return e.lookup(s, n, 0, ids)
}

func (e *encoder) lookup(s string, n int, part uint64, ids []int32) []int32 {
	if n > maxPieceKey {
		return e.cachedPiece(s[:n], part, ids)
	}
	key, hash := e.tables.key(s, n, part)
	if c := &e.tables.pairs.at(hash)[0]; c.matches(key) {
		return c.appendIDs(ids)
	}
	return e.cacheMiss(s[:n], key, hash, ids)
}

// cacheMiss tries two pairs of entries, and adds the word if there is room.
func (e *encoder) cacheMiss(s string, key pieceKey, hash uint64, ids []int32) []int32 {
	for range 2 {
		pair := e.tables.pairs.at(hash)
		for i := range pair {
			c := &pair[i]
			if c.matches(key) {
				return c.appendIDs(ids)
			}
			switch c.hi.Load() {
			case 0:
				return e.addPiece(c, key, s, ids)
			case pieceOverflow:
				return e.cachedPiece(s, key.hi&wordPart, ids)
			}
		}
		hash = (hash ^ hash>>32) * 0x9e3779b97f4a7c15
	}
	return e.cachedPiece(s, key.hi&wordPart, ids)
}

func (e *encoder) addPiece(c *pieceEntry, key pieceKey, s string, ids []int32) []int32 {
	old := len(ids)
	ids = e.encodeUncached(s, key.hi&wordPart, ids)
	if n := len(ids) - old; n > len(c.ids) {
		// A short word can still need five or more tokens. Avoid
		// repeating its merges on every occurrence.
		c.hi.CompareAndSwap(0, pieceOverflow)
	} else if c.hi.CompareAndSwap(0, pieceWriting) {
		c.lo = key.lo
		copy(c.ids[:], ids[old:])
		c.hi.Store(key.hi | uint64(n)<<60)
		e.added()
	}
	return ids
}

func (e *encoder) cachedPiece(s string, part uint64, ids []int32) []int32 {
	if len(s) == 0 || len(s) > len(longEntry{}.text) {
		return e.encodeUncached(s, part, ids)
	}
	long := e.tables.long
	slots := uint64(len(long))
	size := uint32(len(s)) | uint32(part>>56)
	// A step of its own for each word avoids clustering when many
	// identifiers share the same first entry.
	at, step := longSlot(maphash.String(e.pieces.seed, s), slots)
	for range 16 {
		c := &long[at]
		n := c.ready.Load()
		if n == 0 {
			old := len(ids)
			ids = e.encodeUncached(s, part, ids)
			if k := len(ids) - old; k <= len(c.ids) && c.ready.CompareAndSwap(0, pieceWriting) {
				copy(c.text[:], s)
				copy(c.ids[:], ids[old:])
				c.ready.Store(size | uint32(k)<<8)
				e.added()
			}
			return ids
		}
		if n&0xff == size && s == string(c.text[:len(s)]) {
			return append(ids, c.ids[:n>>8]...)
		}
		if at += step; at >= slots {
			at -= slots
		}
	}
	e.pressed()
	return e.encodeUncached(s, part, ids)
}

// added counts an entry of the small tables.
func (e *encoder) added() {
	if len(e.tables.pairs) == initialPairs {
		e.pressed()
	}
}

// pressed replaces tables that reach their limit. Tables that were replaced
// get no better, so the encoder moves on to the new ones.
func (e *encoder) pressed() {
	t := e.tables
	if t.pressure.Add(1) == t.limit() {
		e.pieces.replace(t)
	}
	if e.pieces.tables.Load() != t {
		t.release()
		e.tables = e.pieces.acquire()
	}
}

func (e *encoder) encodeUncached(s string, part uint64, ids []int32) []int32 {
	if part != 0 {
		return e.encodeBPEMerge(s, ids)
	}
	return e.encodeChunkInto(s, ids)
}

// sentencePieces cuts text between characters that no token has together.
func (e *encoder) sentencePieces(s string, ids []int32) []int32 {
	if s == "" {
		return ids
	}
	p, ends := e.pieces.pairs, &e.ends
	prev, size := utf8.DecodeRuneInString(s)
	start, n := 0, 0
	for i := size; i < len(s); {
		if n == len(ends) {
			ids = e.encodeWords(s, start, ends[:], ids)
			start, n = int(ends[n-1]), 0
		}
		for limit := min(len(s), i+len(ends)-n); i < limit && s[i-1]|s[i] < utf8.RuneSelf; i++ {
			ends[n] = uint32(i)
			n += int(p.ascii[s[i-1]][s[i]])
		}
		if i == len(s) || n == len(ends) {
			continue
		}
		if s[i-1] < utf8.RuneSelf {
			prev = rune(s[i-1])
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		if p.apart(prev, r) {
			ends[n] = uint32(i)
			n++
		}
		prev = r
		i += size
	}
	ids = e.encodeWords(s, start, ends[:n], ids)
	if n > 0 {
		start = int(ends[n-1])
	}
	return e.word(s[start:], len(s)-start, ids)
}

func (t *Tokenizer) encodePieces(input encodeInput, ids []int32) []int32 {
	e := t.newEncoder()
	defer e.release()
	t.forEachPart(input, func(c encodeChunk) {
		if c.isSpecial {
			ids = e.appendEncodedChunk(ids, c)
		} else {
			ids = e.words(c.text, ids)
		}
	})
	return ids
}
