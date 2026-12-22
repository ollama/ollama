package tokenizer

import (
	"encoding/binary"
	"hash/maphash"
	"math"
	"strings"
	"sync/atomic"
)

// Entries belong to one tokenizer. Writers claim an empty slot, fill it,
// then publish it with an atomic store. Readers never wait or observe a
// partial value. A full set of probes falls back to ordinary ranked merges.
// Copy short spellings and IDs into fixed storage so no prompt is pinned.
// Short entries publish the key itself. Long entries publish the length
// in the low byte and the number of IDs in the remaining bits.
const (
	pieceWriting  = 255
	pieceOverflow = 254 // use the long table when the IDs don't fit here
)

type pieceEntry struct {
	key   atomic.Uint64
	ids   [3]int32
	count int32
}

type longEntry struct {
	ready atomic.Uint32
	text  [40]byte
	ids   [9]int32
}

const shortBits = 18 // hash bits that select a short entry

// The two tables total 16 MiB. Words up to eight bytes use a packed key.
// Longer words and collisions use the second table, with exact byte checks.
type pieceTables struct {
	entries [1 << shortBits]pieceEntry
	long    [1 << 17]longEntry
	misfits atomic.Int32 // lookups that found every slot taken
}

type pieceCache struct {
	pattern wordPattern
	spans   bool // cache whole spans between cuts instead of words
	filter  [1 << 14]uint64
	edges   [256][256]byte
	pairs   [128][128]bpeMerge
	early   *[128][128]earlyPair
	tables  atomic.Pointer[pieceTables]
	seed    maphash.Seed
}

// Only use raw text boundaries for isolated splits whose entire pipeline is
// known. An added token containing a separator could cross such a boundary.
func (t *Tokenizer) preparePieces() {
	pts := t.pretokenizer
	for _, pt := range pts {
		if pt.prefixSpace || pt.invert {
			return
		}
	}
	var pattern wordPattern
	var spans bool
	switch {
	case t.inlineSpaces && t.spaceJoins != nil:
	case t.typ != TokenizerBPE || t.normalizeSpaces:
		return
	case len(pts) == 1:
		pattern = pts[0].words
		switch pattern {
		case qwenWords, qwenMarkWords, llamaWords, tekkenWords, tekkenSingleNumberWords, o200kWords:
		default:
			return
		}
	case len(pts) == 3 && pts[0].words == numberTriples && pts[1].words == cjkRuns && pts[2].words.isolated():
		pattern = pts[2].words
	case len(pts) == 2 && pts[0].whitespaceCuts && (pts[1].words == qwenWords || pts[1].words == o200kWords):
		pattern, spans = pts[1].words, true
	default:
		return
	}
	for s := range t.specialTokens {
		if strings.ContainsAny(s, " \t\n") {
			return
		}
	}
	pc := &pieceCache{
		pattern: pattern,
		spans:   spans,
		seed:    maphash.MakeSeed(),
	}
	pc.tables.Store(new(pieceTables))
	t.pieces = pc
	for key := range t.vocab.mergeRules {
		i, bits := pairHash(key[0], key[1])
		pc.filter[i] |= bits
	}
	if pattern == 0 {
		// As with spaceJoins, a merge can never bridge a pair absent from every
		// vocabulary spelling. The inline normalizer maps ASCII spaces to ▁.
		for spelling := range t.vocab.Reverse {
			prev := rune(-1)
			for _, r := range spelling {
				if r == '▁' {
					r = ' '
				}
				if prev >= 0 && prev < 128 && r < 128 {
					pc.edges[prev][r] = joinBytes
				}
				prev = r
			}
		}
	} else {
		for a := range pc.edges {
			for b := range pc.edges[a] {
				pc.edges[a][b] = pattern.transition(byte(a), byte(b))
			}
		}
	}
	for a := range pc.pairs {
		for b := range pc.pairs[a] {
			m, ok := t.vocab.mergeRules[[2]int32{t.vocab.byteIDs[a], t.vocab.byteIDs[b]}]
			if !ok {
				m.rank = -1
			}
			pc.pairs[a][b] = m
		}
	}
	if pattern != 0 {
		pc.prepareEarlyPairs(t.vocab)
	}
}

// left and right are the best possible competing ranks at a byte
// boundary. In "abc", left at ab includes every rule (X, b) with X
// ending in a. Right at bc includes every (b, Y) with Y starting in c.
type earlyPair struct {
	bpeMerge
	left, right int32
}

func (pc *pieceCache) prepareEarlyPairs(v *Vocabulary) {
	// Decoded first and last bytes must track the input even through
	// multi-step merges. Aliased IDs and missing bytes can violate this.
	for b, id := range v.byteIDs[:128] {
		if uint(id) >= uint(len(v.Values)) || v.Values[id] != string(rune(b)) {
			return
		}
	}
	table := new([128][128]earlyPair)
	for i := range table {
		for j := range table[i] {
			table[i][j] = earlyPair{left: math.MaxInt32, right: math.MaxInt32}
		}
	}
	firstUse := make([]int32, len(v.Values))
	for i := range firstUse {
		firstUse[i] = math.MaxInt32
	}
	for key, m := range v.mergeRules {
		x, y := key[0], key[1]
		if uint(x) >= uint(len(v.Values)) || uint(y) >= uint(len(v.Values)) || uint(m.id) >= uint(len(v.Values)) {
			return
		}
		l, r, z := v.Values[x], v.Values[y], v.Values[m.id]
		if l == "" || r == "" || z == "" || l[0] != z[0] || r[len(r)-1] != z[len(z)-1] {
			return
		}
		firstUse[x] = min(firstUse[x], m.rank)
		firstUse[y] = min(firstUse[y], m.rank)
		a, b := l[len(l)-1], r[0]
		if a >= 128 || b >= 128 {
			continue
		}
		p := &table[a][b]
		if y == v.byteIDs[b] {
			p.left = min(p.left, m.rank)
		}
		if x == v.byteIDs[a] {
			p.right = min(p.right, m.rank)
		}
	}
	for a := range table {
		for b, m := range pc.pairs[a] {
			// Forming a product early must not make a higher priority
			// rule available before it would normally run.
			if m.rank < 0 || firstUse[m.id] <= m.rank {
				m.rank = math.MaxInt32
			}
			table[a][b].bpeMerge = m
		}
	}
	pc.early = table
}

// Start at the first byte of a whitespace run, outside any UTF-8 sequence,
// added token or NFC composition. Punctuation can absorb newlines.
func (t *Tokenizer) cut(s string, i, limit int) int {
	for ; i < limit; i++ {
		b := s[i]
		if b != ' ' && b != '\t' && b != '\n' {
			continue
		}
		prev := s[i-1]
		if prev < 33 || prev >= 127 || t.stripAfter[prev] {
			continue
		}
		if t.pieces.pattern == 0 {
			if t.pieces.edges[prev][b] == joinBytes {
				continue
			}
		} else if b == '\n' && asciiWordClasses[prev] == symbol {
			continue
		}
		return i
	}
	return -1
}

// Plain text can be cut before its added tokens are found. Markup and
// literal text have to be told apart first.
func (p *parallelEncode) splitInput(input encodeInput, n int) bool {
	p.raw = !input.literal && input.segments == nil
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

// Search only near the target cuts. Long unsplittable inputs use the
// existing stream of pretokenized pieces instead.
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

func (e *encoder) piece(s string, ids []int32) []int32 {
	if len(s) == 1 && (e.typ == TokenizerBPE || s[0] < 128) {
		return e.appendID(ids, e.vocab.byteIDs[s[0]])
	}
	return e.cachedPiece(s, ids)
}

// The first byte must be nonzero ASCII. After shifting, its position
// determines the length, and no valid key can equal a reserved state.
func shortKey(raw []byte, n int) (key, hash uint64) {
	key = binary.LittleEndian.Uint64(raw) << ((uint(-n) * 8) & 63)
	hash = (key ^ key>>29) * 0x9e37000085eb
	return key, hash
}

func (c *pieceEntry) appendIDs(ids []int32) []int32 {
	// A fixed-size copy avoids a branch on the token count for every hit.
	if j := len(ids); j+len(c.ids) <= cap(ids) {
		*(*[3]int32)(ids[j : j+len(c.ids)]) = c.ids
		return ids[:j+int(c.count)]
	}
	return append(ids, c.ids[:c.count]...)
}

func (e *encoder) cacheMiss(s string, key, hash uint64, ids []int32) []int32 {
	idx := hash >> (64 - shortBits)
	for range 4 {
		c := &e.tables.entries[idx%(1<<shortBits)]
		state := c.key.Load()
		if state == pieceOverflow {
			return e.cachedPiece(s, ids)
		}
		if state == 0 {
			old := len(ids)
			ids = e.encodeUncached(s, ids)
			if k := len(ids) - old; k > len(c.ids) {
				// A short word can still need four or more tokens. Avoid
				// repeating its merges on every occurrence.
				c.key.CompareAndSwap(0, pieceOverflow)
			} else if c.key.CompareAndSwap(0, pieceWriting) {
				c.count = int32(k)
				copy(c.ids[:], ids[old:])
				c.key.Store(key)
			}
			return ids
		}
		if state == key {
			return c.appendIDs(ids)
		}
		idx += hash>>24 | 1
	}
	return e.cachedPiece(s, ids)
}

// word encodes s[:n]. A packed key reads eight bytes, so it needs the
// text after the word as well.
func (e *encoder) word(s string, n int, ids []int32) []int32 {
	if n > 8 || n == 1 || len(s) < 8 || s[0]-1 >= 127 {
		return e.piece(s[:n], ids)
	}
	key, hash := shortKey([]byte(s[:8]), n)
	entry := &e.tables.entries[hash>>(64-shortBits)]
	if entry.key.Load() == key {
		return entry.appendIDs(ids)
	}
	return e.cacheMiss(s[:n], key, hash, ids)
}

func (e *encoder) cachedPiece(s string, ids []int32) []int32 {
	if len(s) == 0 || len(s) > len(longEntry{}.text) {
		return e.encodeUncached(s, ids)
	}
	hash := maphash.String(e.pieces.seed, s)
	// An odd step avoids clustering and visits distinct slots even when
	// many identifiers share the same initial bucket.
	step := hash>>32 | 1
	for range 16 {
		c := &e.tables.long[hash%uint64(len(e.tables.long))]
		n := c.ready.Load()
		if n == 0 {
			old := len(ids)
			ids = e.encodeUncached(s, ids)
			if k := len(ids) - old; k <= len(c.ids) && c.ready.CompareAndSwap(0, pieceWriting) {
				copy(c.text[:], s)
				copy(c.ids[:], ids[old:])
				c.ready.Store(uint32(len(s) | k<<8))
			}
			return ids
		}
		if int(byte(n)) == len(s) && s == string(c.text[:len(s)]) {
			return append(ids, c.ids[:n>>8]...)
		}
		hash += step
	}
	// Start over once this keeps happening, so new words can be cached again.
	// Encoders already using the old tables finish with them.
	if e.tables.misfits.Add(1) == 1<<13 {
		e.pieces.tables.Store(new(pieceTables))
	}
	return e.encodeUncached(s, ids)
}

func (e *encoder) encodeUncached(s string, ids []int32) []int32 {
	if !e.pieces.spans {
		return e.encodeChunkInto(s, ids)
	}
	e.forEachPartChunk(s, func(c encodeChunk) { ids = e.encodeChunkInto(c.text, ids) })
	return ids
}

// Stages without a scanner still split independently at every cut. Text
// between cuts repeats often enough to cache the whole span.
func (e *encoder) spans(s string, ids []int32) []int32 {
	for len(s) > 0 {
		end := e.cut(s, 1, len(s))
		if end < 0 {
			end = len(s)
		}
		ids = e.word(s, end, ids)
		s = s[end:]
	}
	return ids
}

func (e *encoder) sentencePieces(s string, ids []int32) []int32 {
	start := 0
	for i := 1; i < len(s); i++ {
		v := s[i]
		if v >= 128 || s[i-1] >= 128 {
			end := e.cut(s, i+1, len(s))
			if end < 0 {
				end = len(s)
			}
			e.forEachPartChunk(s[start:end], func(c encodeChunk) { ids = e.piece(c.text, ids) })
			start = end
			i = end
			continue
		}
		if e.pieces.edges[s[i-1]][v] != joinBytes {
			ids = e.word(s[start:], i-start, ids)
			start = i
		}
	}
	if start < len(s) {
		ids = e.word(s[start:], len(s)-start, ids)
	}
	return ids
}

func (t *Tokenizer) encodePieces(input encodeInput, ids []int32) []int32 {
	e := encoder{Tokenizer: t}
	t.forEachPart(input, func(c encodeChunk) {
		if c.isSpecial {
			ids = e.appendEncodedChunk(ids, c)
		} else {
			ids = e.words(c.text, ids)
		}
	})
	return ids
}

const (
	splitBytes byte = iota
	joinBytes
	prefixOnly
	checkWord
)

// An ASCII pair usually determines the next boundary. A punctuation
// prefix joins a letter only at the start of a word, as in ".foo" vs "..foo".
// Defer decisions requiring more context to the original word scanner.
func (p wordPattern) transition(a, b byte) byte {
	if a >= 128 || b >= 128 {
		return checkWord
	}
	x, y := asciiWordClasses[a], asciiWordClasses[b]
	if p.isolated() && (x == symbol && (a < '!' || a == 127) || y == symbol && (b < '!' || b == 127)) {
		return checkWord
	}
	if a == '\'' && !p.splitsCase() && p != deepSeekWords || b == '\'' && x == letter && p.joinsContractions() {
		return checkWord
	}
	switch x {
	case number:
		if y == number && (p.leftTriples() || p == tekkenWords) {
			return checkWord
		}
	case letter:
		if y == letter && (!p.splitsCase() || a-'a' >= 26 || b-'A' >= 26) {
			return joinBytes
		}
	case symbol:
		if y == symbol || b == '\n' || b == '\r' {
			return joinBytes
		}
		if y == letter {
			return prefixOnly
		}
	case space:
		if y == space || p.slashSuffix() && (a == '\r' || a == '\n') && b == '/' {
			return checkWord
		}
		if a != '\r' && a != '\n' && (y == letter || a == ' ' && y == symbol) {
			return joinBytes
		}
	}
	return splitBytes
}

func (e *encoder) scalarWords(s string, ids []int32) []int32 {
	pc := e.pieces
	for len(s) > 1 {
		code := pc.edges[s[0]][s[1]]
		if code == splitBytes {
			ids = e.appendID(ids, e.vocab.byteIDs[s[0]])
			s = s[1:]
			continue
		}
		n := 2
		if code != checkWord {
			for n < len(s) && pc.edges[s[n-1]][s[n]] == joinBytes {
				n++
			}
			code = splitBytes
			if n < len(s) {
				code = pc.edges[s[n-1]][s[n]]
			}
			// Punctuation already consumed the newline suffix. Further
			// horizontal whitespace starts a new piece.
			if n < len(s) && code == checkWord && (s[n-1] == '\r' || s[n-1] == '\n') && (s[n] == ' ' || s[n] == '\t') {
				code = splitBytes
			}
		}
		if code == checkWord {
			n = pc.pattern.ambiguousLen(s)
			if n == 0 || n < len(s) && s[n] >= 128 {
				end := e.cut(s, 1, len(s))
				if end < 0 {
					end = len(s)
				}
				e.forEachPartChunk(s[:end], func(c encodeChunk) { ids = e.piece(c.text, ids) })
				s = s[end:]
				continue
			}
		}
		ids = e.word(s, n, ids)
		s = s[n:]
	}
	if len(s) > 0 {
		ids = e.piece(s, ids)
	}
	return ids
}

// Zero requests the complete splitter through the next independent span.
// Tekken groups digits from the right. DeepSeek isolates numbers and CJK
// before the word pattern, which also changes where whitespace ends.
func (p wordPattern) ambiguousLen(s string) int {
	if s[0] >= 128 || p == tekkenWords && s[0]-'0' < 10 {
		return 0
	}
	if p.leftTriples() && s[0]-'0' < 10 {
		n := 1
		for n < min(3, len(s)) && s[n]-'0' < 10 {
			n++
		}
		return n
	}
	if asciiWordClasses[s[0]] == space && s[1] < 128 && asciiWordClasses[s[1]] == space {
		i, last := 0, 0
		for i < len(s) && s[i] < 128 && asciiWordClasses[s[i]] == space {
			if s[i] == '\n' || s[i] == '\r' {
				last = i + 1
			}
			i++
		}
		if i < len(s) && s[i] >= 128 {
			return 0
		}
		if last > 0 {
			return last
		}
		if i == len(s) || p.isolated() && s[i]-'0' < 10 {
			return i
		}
		return i - 1
	}
	if !p.isolated() {
		return p.next(s)
	}
	return 0
}

// A blocked Bloom filter rules out missing merges with one table read.
// A positive result always goes through the exact pair map.
func pairHash(a, b int32) (uint32, uint64) {
	h := uint32(a)*0x9e3779b1 + uint32(b)*0x85ebca6b
	return h >> 18, 1<<(h&63) | 1<<((h>>6)&63)
}

func (e *encoder) lookupMerge(a, b int32) (bpeMerge, bool) {
	i, f := pairHash(a, b)
	if e.pieces.filter[i]&f != f {
		return bpeMerge{}, false
	}
	m, ok := e.vocab.mergeRules[[2]int32{a, b}]
	return m, ok
}
