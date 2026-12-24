package tokenizer

import (
	"encoding/binary"
	"math"
	"math/bits"
	"slices"
	"sync"
	"unicode/utf8"
)

type bpeMerge struct {
	rank int32
	id   int32
}

type bpeMergeNode struct {
	prev, next int
	id         int32
	rank       int32 // rank of the current pair with next, or -1
}

type bpePair struct {
	left int
	bpeMerge
}

type bpePairHeap []bpePair

// Each encoder belongs to one worker. Its scratch space is reused across
// calls, since clearing it costs as much as encoding a short prompt.
type encoder struct {
	*Tokenizer
	tables  *pieceTables
	blocks  [8]wordMasks
	ends    [1024]uint32 // positions where words end
	symbols [maxSmallMerge]int32
	merges  [maxSmallMerge]bpeMerge
}

var encoders = sync.Pool{New: func() any { return new(encoder) }}

func (t *Tokenizer) newEncoder() *encoder {
	e := encoders.Get().(*encoder)
	e.Tokenizer = t
	return e
}

// release drops references to the model.
func (e *encoder) release() {
	if e.tables != nil {
		e.tables.release()
	}
	e.Tokenizer, e.tables = nil, nil
	encoders.Put(e)
}

const maxSmallMerge = 64 // bits in a mask

// Longer pieces and unsplit runs borrow larger arrays without increasing the
// stack cost of every call.
type mergeBuffer struct {
	symbols []int32
	nodes   []bpeMergeNode
	pairs   bpePairHeap
}

var mergeBuffers = sync.Pool{New: func() any { return new(mergeBuffer) }}

func (h bpePairHeap) less(i, j int) bool {
	return h[i].rank < h[j].rank || (h[i].rank == h[j].rank && h[i].left < h[j].left)
}

// Store pairs by value so each candidate merge does not allocate separately.
func (h bpePairHeap) push(pair bpePair) bpePairHeap {
	h = append(h, pair)
	for i := len(h) - 1; i > 0; {
		parent := (i - 1) / 2
		if !h.less(i, parent) {
			break
		}
		h[i], h[parent] = h[parent], h[i]
		i = parent
	}
	return h
}

func (h bpePairHeap) pop() (bpePairHeap, bpePair) {
	pair := h[0]
	last := len(h) - 1
	h[0] = h[last]
	h = h[:last]
	for i := 0; 2*i+1 < len(h); {
		child := 2*i + 1
		if child+1 < len(h) && h.less(child+1, child) {
			child++
		}
		if !h.less(child, i) {
			break
		}
		h[i], h[child] = h[child], h[i]
		i = child
	}
	return h, pair
}

// Negative IDs preserve unknown runes until merging finishes. Only unmerged
// unknowns need byte fallback, including malformed UTF-8 read as RuneError.
func (v *Vocabulary) runeID(r rune) int32 {
	if r < 256 {
		return v.byteIDs[r]
	}
	if id, ok := v.Reverse[string(r)]; ok {
		return id
	}
	return ^r
}

func (t *Tokenizer) appendID(ids []int32, id int32) []int32 {
	if id >= 0 {
		return append(ids, id)
	}
	return t.appendByteFallback(ids, string(^id))
}

// appendSymbols starts with a symbol per byte, or per rune for SentencePiece.
func (t *Tokenizer) appendSymbols(symbols []int32, s string) []int32 {
	if t.typ == TokenizerBPE {
		for i := range len(s) {
			symbols = append(symbols, t.vocab.byteIDs[s[i]])
		}
	} else {
		for _, r := range s {
			symbols = append(symbols, t.vocab.runeID(r))
		}
	}
	return symbols
}

// encodeBPEMerge merges the lowest-rank valid pair, breaking ties left to right.
// Only neighboring pairs need to be rechecked after each merge.
func (t *encoder) encodeBPEMerge(s string, ids []int32) []int32 {
	if len(s) > maxSmallMerge && (t.typ == TokenizerBPE || utf8.RuneCountInString(s) > maxSmallMerge) {
		return t.mergeLong(s, ids)
	}
	return t.smallMerge(t.initialSymbols(s), ids)
}

func (t *encoder) mergeLong(s string, ids []int32) []int32 {
	buf := mergeBuffers.Get().(*mergeBuffer)
	buf.symbols = t.appendSymbols(slices.Grow(buf.symbols[:0], len(s)), s)
	symbols, done := t.vocab.compactPairs(buf.symbols)
	// Merges can only shorten the result. Only byte fallback can need
	// more space than the remaining symbol count.
	ids = slices.Grow(ids, len(symbols))
	if done {
		for _, id := range symbols {
			ids = t.appendID(ids, id)
		}
	} else {
		n := len(symbols)
		buf.nodes = slices.Grow(buf.nodes[:0], n)[:n]
		for i, id := range symbols {
			buf.nodes[i] = bpeMergeNode{prev: i - 1, next: i + 1, id: id}
		}
		ids, buf.pairs = t.merge(ids, buf.nodes, slices.Grow(buf.pairs[:0], n))
	}
	// Stale candidates can grow the heap past n before it drains.
	if cap(buf.symbols) <= 256*1024 && cap(buf.nodes) <= 32*1024 && cap(buf.pairs) <= 48*1024 {
		mergeBuffers.Put(buf)
	}
	return ids
}

// On repetitive pieces the heap can hold a candidate for nearly every
// symbol. Apply the best rule left to right in one pass. Limit total
// scanning to a constant multiple of the input, then use the heap.
func (v *Vocabulary) compactPairs(s []int32) ([]int32, bool) {
	budget := 4 * len(s)
	for len(s) <= budget {
		budget -= len(s)
		// With many distinct pairs the heap wins. For a small alphabet,
		// look up each distinct pair just once per pass.
		var distinct [8][2]int32
		seen := distinct[:0]
		var pair [2]int32
		var best bpeMerge
		found := false
		for i := 1; i < len(s); i++ {
			key := [2]int32{s[i-1], s[i]}
			if slices.Contains(seen, key) {
				continue
			}
			if len(seen) == cap(seen) {
				return s, false
			}
			seen = append(seen, key)
			if m, ok := v.mergeRules[key]; ok {
				if found && m.rank == best.rank {
					// Native ranks can have multiple splits of the same
					// token. Let the heap break ties by input position.
					return s, false
				}
				if !found || m.rank < best.rank {
					pair, best, found = key, m, true
				}
			}
		}
		if !found {
			return s, true
		}
		s = v.mergeOccurrences(s, pair, best)
	}
	return s, false
}

// mergeOccurrences compacts s in place. Only the two neighbors of a
// newly merged ID can take priority over the next occurrence. Resolve
// them first, preferring the left neighbor on a tie.
func (v *Vocabulary) mergeOccurrences(s []int32, pair [2]int32, best bpeMerge) []int32 {
	out := s[:0]
	for len(s) > 0 {
		if len(s) < 2 || s[0] != pair[0] || s[1] != pair[1] {
			out, s = append(out, s[0]), s[1:]
			continue
		}
		s = s[2:]
		id := best.id
		for {
			var left, right bpeMerge
			var hasLeft, hasRight bool
			if len(out) > 0 {
				left, hasLeft = v.mergeRules[[2]int32{out[len(out)-1], id}]
			}
			if len(s) > 0 {
				right, hasRight = v.mergeRules[[2]int32{id, s[0]}]
			}
			if hasLeft && left.rank <= best.rank && (!hasRight || left.rank <= right.rank) {
				id, out = left.id, out[:len(out)-1]
			} else if hasRight && right.rank <= best.rank {
				id, s = right.id, s[1:]
			} else {
				break
			}
		}
		out = append(out, id)
	}
	return out
}

func (t *encoder) merge(ids []int32, nodes []bpeMergeNode, pairs bpePairHeap) ([]int32, bpePairHeap) {
	n := len(nodes)
	// The rank identifies the result token. Remember the current rank on
	// the left node to discard candidates invalidated by a neighboring merge.
	update := func(left int) {
		if left < 0 {
			return
		}
		nodes[left].rank = -1
		right := nodes[left].next
		if right < n {
			if merge, ok := t.vocab.lookupMerge(nodes[left].id, nodes[right].id); ok {
				nodes[left].rank = merge.rank
				pairs = pairs.push(bpePair{left: left, bpeMerge: merge})
			}
		}
	}
	for i := range n - 1 {
		update(i)
	}

	for len(pairs) > 0 {
		var pair bpePair
		pairs, pair = pairs.pop()
		left := pair.left
		if nodes[left].rank != pair.rank {
			continue
		}
		right := nodes[left].next
		nodes[right].rank = -1
		nodes[left].id = pair.id
		nodes[left].next = nodes[right].next
		if next := nodes[left].next; next < n {
			nodes[next].prev = left
		}
		update(nodes[left].prev)
		update(left)
	}

	for i := 0; i < n; i = nodes[i].next {
		ids = t.appendID(ids, nodes[i].id)
	}
	return ids, pairs
}

func (t *Tokenizer) appendByteFallback(ids []int32, token string) []int32 {
	if t.typ == TokenizerBPE {
		for _, r := range token {
			if b, ok := decodeByteLevelRune(r); ok {
				if id := t.vocab.byteTokens[b]; id >= 0 {
					ids = append(ids, id)
				}
			}
		}
		return ids
	}

	// SentencePiece fallback uses the UTF-8 bytes for <0xNN> tokens.
	for _, b := range []byte(token) {
		if id := t.vocab.byteTokens[b]; id >= 0 {
			ids = append(ids, id)
		}
	}
	return ids
}

func asciiString(s string) bool {
	for len(s) >= 8 {
		if binary.LittleEndian.Uint64([]byte(s[:8]))&0x8080808080808080 != 0 {
			return false
		}
		s = s[8:]
	}
	for i := range len(s) {
		if s[i] >= 128 {
			return false
		}
	}
	return true
}

// Collapse disjoint pairs that must win on both sides, even if a
// neighbor first merges with something farther away. On a tie the
// leftmost pair wins, so only the left comparison is strict.
func (e *encoder) initialSymbols(s string) []int32 {
	table := e.vocab.early
	if table == nil || e.typ == TokenizerSentencePiece && !asciiString(s) {
		return e.appendSymbols(e.symbols[:0], s)
	}
	left := int32(math.MaxInt32)
	n := 0
	for i := 0; i < len(s); n++ {
		if i+1 < len(s) {
			p := &table[s[i]][s[i+1]]
			if p.rank < left && (i+2 == len(s) || p.rank <= table[s[i+1]][s[i+2]].right) {
				e.symbols[n] = p.id
				i += 2
				if i < len(s) {
					left = table[s[i-1]][s[i]].left
				}
				continue
			}
			left = p.left
		}
		e.symbols[n] = e.vocab.byteIDs[s[i]]
		i++
	}
	return e.symbols[:n]
}

// For short pieces a linear scan over the remaining pairs costs less than
// maintaining a heap. Only the two neighbors of the winning pair change.
// Strict comparison keeps the leftmost pair on equal ranks.
func (e *encoder) smallMerge(symbols, ids []int32) []int32 {
	// One bit per original position. A set bit in pairs marks the left
	// symbol of a candidate merge with the next live symbol.
	var pairs uint64
	merges := &e.merges
	for i := range len(symbols) - 1 {
		if m, ok := e.vocab.lookupMerge(symbols[i], symbols[i+1]); ok {
			merges[i] = m
			pairs |= 1 << i
		}
	}
	alive := uint64(1)<<len(symbols) - 1
	for pairs != 0 {
		best := bits.TrailingZeros64(pairs)
		for next := pairs & (pairs - 1); next != 0; next &= next - 1 {
			i := bits.TrailingZeros64(next)
			if merges[i].rank < merges[best].rank {
				best = i
			}
		}

		// Replace the left symbol and remove the first live bit to its right.
		// Only the two pairs touching the replacement need new ranks.
		id := merges[best].id
		symbols[best] = id
		left := alive & (uint64(1)<<best - 1)
		right := alive &^ (uint64(2)<<best - 1)
		dead := right & -right
		right &^= dead
		alive &^= dead
		pairs &^= dead | 1<<best
		if left != 0 {
			i := bits.Len64(left) - 1
			pairs &^= 1 << i
			if m, ok := e.vocab.lookupMerge(symbols[i], id); ok {
				pairs |= 1 << i
				merges[i] = m
			}
		}
		if right != 0 {
			i := bits.TrailingZeros64(right)
			if m, ok := e.vocab.lookupMerge(id, symbols[i]); ok {
				pairs |= 1 << best
				merges[best] = m
			}
		}
	}
	for alive != 0 {
		i := bits.TrailingZeros64(alive)
		ids = e.appendID(ids, symbols[i])
		alive &= alive - 1
	}
	return ids
}

// A blocked Bloom filter rules out missing merges with one table read.
// A positive result always goes through the exact pair map.
func pairHash(a, b int32) (uint32, uint64) {
	h := uint32(a)*0x9e3779b1 + uint32(b)*0x85ebca6b
	return h >> 18, 1<<(h&63) | 1<<((h>>6)&63)
}

func (v *Vocabulary) lookupMerge(a, b int32) (bpeMerge, bool) {
	i, f := pairHash(a, b)
	if v.filter[i]&f != f {
		return bpeMerge{}, false
	}
	m, ok := v.mergeRules[[2]int32{a, b}]
	return m, ok
}

// left and right are the best possible competing ranks at a byte
// boundary. In "abc", left at ab includes every rule (X, b) with X
// ending in a. Right at bc includes every (b, Y) with Y starting in c.
type earlyPair struct {
	bpeMerge
	left, right int32
}

func (v *Vocabulary) prepareFilter() {
	for key := range v.mergeRules {
		i, bits := pairHash(key[0], key[1])
		v.filter[i] |= bits
	}
}

// plainSymbols reports whether symbols spell the bytes they stand for.
func (t *Tokenizer) plainSymbols() bool {
	v := t.vocab
	for b, id := range v.byteIDs {
		if t.typ == TokenizerSentencePiece && b >= utf8.RuneSelf {
			break // these are characters instead of bytes
		}
		if id >= 0 && (int(id) >= len(v.Values) || v.Values[id] != string([]byte{byte(b)})) {
			return false
		}
	}
	return true
}

// prepareEarlyPairs needs the first and last bytes of every symbol to track the
// input, even through multi-step merges. Aliased IDs can violate this.
func (t *Tokenizer) prepareEarlyPairs() {
	v := t.vocab
	if !t.plainSymbols() {
		return
	}
	table := new([256][256]earlyPair)
	for i := range table {
		for j := range table[i] {
			table[i][j] = earlyPair{bpeMerge{rank: math.MaxInt32}, math.MaxInt32, math.MaxInt32}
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
		p := &table[l[len(l)-1]][r[0]]
		first, second := x == v.byteIDs[l[len(l)-1]], y == v.byteIDs[r[0]]
		if second {
			p.left = min(p.left, m.rank)
		}
		if first {
			p.right = min(p.right, m.rank)
		}
		if first && second {
			p.bpeMerge = m
		}
	}
	for a := range table {
		for b := range table[a] {
			// Forming a product early must not make a higher priority
			// rule available before it would normally run.
			if p := &table[a][b]; p.rank < math.MaxInt32 && firstUse[p.id] <= p.rank {
				p.rank = math.MaxInt32
			}
		}
	}
	v.early = table
}
