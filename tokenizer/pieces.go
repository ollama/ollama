package tokenizer

import (
	"encoding/binary"
	"hash/maphash"
	"strings"
	"sync"
	"sync/atomic"
)

// Entries belong to one tokenizer. Writers claim an empty slot, fill it,
// then publish it with an atomic store. Readers never wait or observe a
// partial value. A full set of probes falls back to ordinary ranked merges.
// Copy short spellings and IDs into fixed storage so no prompt is pinned.
// The low byte of ready is zero when empty, pieceWriting while claimed,
// then the word length. The remaining bits hold the number of token IDs.
const (
	pieceWriting  = 255
	pieceOverflow = 254 // use the long table when the IDs don't fit here
)

type pieceEntry struct {
	ready atomic.Uint32
	ids   [3]int32
	key   uint64
}

type longEntry struct {
	ready atomic.Uint32
	text  [40]byte
	ids   [9]int32
}

// The two tables total 4 MiB. Words up to eight bytes use a packed key.
// Longer words and collisions use the second table, with exact byte checks.
type pieceCache struct {
	once    sync.Once
	pattern wordPattern
	filter  [1 << 14]uint64
	edges   [256][256]byte
	pairs   [128][128]bpeMerge
	entries *[1 << 16]pieceEntry
	long    *[1 << 15]longEntry
	seed    maphash.Seed
}

// Allocate the bounded word cache only on the first substantial prompt.
func (c *pieceCache) init() {
	c.entries = new([1 << 16]pieceEntry)
	c.long = new([1 << 15]longEntry)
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
	switch {
	case t.inlineSpaces && t.spaceJoins != nil:
	case t.typ != TokenizerBPE || t.normalizeSpaces:
		return
	case len(pts) == 1:
		pattern = pts[0].words
		switch pattern {
		case qwenWords, qwenMarkWords, llamaWords, tekkenWords, tekkenSingleNumberWords:
		default:
			return
		}
	case len(pts) == 3 && pts[0].words == numberTriples && pts[1].words == cjkRuns && pts[2].words == deepSeekWords:
		pattern = deepSeekWords
	default:
		return
	}
	for s := range t.specialTokens {
		if strings.ContainsAny(s, " \t\n") {
			return
		}
	}
	pc := &pieceCache{pattern: pattern, seed: maphash.MakeSeed()}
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

// Shift away any following bytes. The word and its length form an exact
// key even when the word contains zero bytes.
func (pc *pieceCache) short(s string, n int) (*pieceEntry, uint64, uint64) {
	key := binary.LittleEndian.Uint64([]byte(s[:8])) << (uint(8-n) * 8)
	hash := (key ^ key>>35 ^ uint64(n)*0x9e3779b9) * 0x9e3779b97f4a7c15
	return &pc.entries[uint16(hash>>48)], key, hash
}

func (c *pieceEntry) appendIDs(ids []int32, n int) []int32 {
	// A fixed-size copy avoids a branch on the token count for every hit.
	if j := len(ids); cap(ids)-j >= len(c.ids) {
		copy(ids[j:j+len(c.ids)], c.ids[:])
		return ids[:j+n]
	}
	return append(ids, c.ids[:n]...)
}

func (e *encoder) cacheMiss(s string, key, hash uint64, ids []int32) []int32 {
	idx := uint16(hash >> 48)
	for range 4 {
		c := &e.pieces.entries[idx]
		n := c.ready.Load()
		if n == pieceOverflow {
			return e.cachedPiece(s, ids)
		}
		if n == 0 {
			old := len(ids)
			ids = e.encodeChunkInto(s, ids)
			if k := len(ids) - old; k > len(c.ids) {
				// A short word can still need four or more tokens. Avoid
				// repeating its merges on every occurrence.
				c.ready.CompareAndSwap(0, pieceOverflow)
			} else if c.ready.CompareAndSwap(0, pieceWriting) {
				c.key = key
				copy(c.ids[:], ids[old:])
				c.ready.Store(uint32(len(s) | k<<8))
			}
			return ids
		}
		if int(byte(n)) == len(s) && key == c.key {
			return c.appendIDs(ids, int(n>>8))
		}
		idx += uint16(hash>>24) | 1
	}
	return e.cachedPiece(s, ids)
}

func (e *encoder) cachedPiece(s string, ids []int32) []int32 {
	if len(s) == 0 || len(s) > len(longEntry{}.text) {
		return e.encodeChunkInto(s, ids)
	}
	hash := maphash.String(e.pieces.seed, s)
	// An odd step avoids clustering and visits distinct slots even when
	// many identifiers share the same initial bucket.
	step := hash>>32 | 1
	for range 16 {
		c := &e.pieces.long[hash%uint64(len(e.pieces.long))]
		n := c.ready.Load()
		if n == 0 {
			old := len(ids)
			ids = e.encodeChunkInto(s, ids)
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
	return e.encodeChunkInto(s, ids)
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
			ids = e.piece(s[start:i], ids)
			start = i
		}
	}
	if start < len(s) {
		ids = e.piece(s[start:], ids)
	}
	return ids
}

func (t *Tokenizer) encodeText(s string, ids []int32) []int32 {
	e := encoder{Tokenizer: t}
	t.forEachAddedToken(s, false, func(c encodeChunk) {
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
	tek := p == tekkenWords || p == tekkenSingleNumberWords
	if p == deepSeekWords && (x == symbol && (a < '!' || a == 127) || y == symbol && (b < '!' || b == 127)) {
		return checkWord
	}
	if a == '\'' && !tek && p != deepSeekWords {
		return checkWord
	}
	switch x {
	case number:
		if y == number && (p == deepSeekWords || p == llamaWords || p == tekkenWords) {
			return checkWord
		}
	case letter:
		if y == letter && (!tek || a-'a' >= 26 || b-'A' >= 26) {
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
		if y == space || tek && (a == '\r' || a == '\n') && b == '/' {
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
		if n <= 8 && len(s) >= 8 {
			entry, key, hash := pc.short(s, n)
			if state := entry.ready.Load(); int(byte(state)) == n && entry.key == key {
				ids = entry.appendIDs(ids, int(state>>8))
			} else {
				ids = e.cacheMiss(s[:n], key, hash, ids)
			}
		} else {
			ids = e.piece(s[:n], ids)
		}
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
	if (p == deepSeekWords || p == llamaWords) && s[0]-'0' < 10 {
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
		if i == len(s) || p == deepSeekWords && s[i]-'0' < 10 {
			return i
		}
		return i - 1
	}
	if p != deepSeekWords {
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
