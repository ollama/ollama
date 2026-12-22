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

// Each encoder belongs to one worker. Reuse its scratch space across
// pieces without sharing mutable state between concurrent Encode calls.
type encoder struct {
	*Tokenizer
	tables *pieceTables
	nodes  [64]bpeMergeNode
	pairs  [64]bpePair
}

// Most pieces fit in encoder. Longer identifiers and unsplit runs can
// borrow larger arrays without increasing the stack cost of every call.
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

// encodeBPEMerge merges the lowest-rank valid pair, breaking ties left to right.
// Only neighboring pairs need to be rechecked after each merge.
func (t *encoder) encodeBPEMerge(s string, ids []int32) []int32 {
	n := len(s)
	if t.typ == TokenizerSentencePiece {
		n = utf8.RuneCountInString(s)
	}
	if n < 2 || len(t.vocab.mergeRules) == 0 {
		if t.typ == TokenizerBPE {
			for i := range len(s) {
				ids = t.appendID(ids, t.vocab.byteIDs[s[i]])
			}
		} else {
			for _, r := range s {
				ids = t.appendID(ids, t.vocab.runeID(r))
			}
		}
		return ids
	}

	if n <= len(t.nodes) {
		nodes := t.nodes[:n]
		if t.typ == TokenizerBPE {
			for i := range len(s) {
				nodes[i] = bpeMergeNode{prev: i - 1, next: i + 1, id: t.vocab.byteIDs[s[i]]}
			}
		} else {
			i := 0
			for _, r := range s {
				nodes[i] = bpeMergeNode{prev: i - 1, next: i + 1, id: t.vocab.runeID(r)}
				i++
			}
		}
		ids, _ = t.merge(ids, nodes, t.pairs[:0])
		return ids
	}
	return t.mergeLong(s, n, ids)
}

func (t *encoder) mergeLong(s string, n int, ids []int32) []int32 {
	buf := mergeBuffers.Get().(*mergeBuffer)
	buf.symbols = slices.Grow(buf.symbols[:0], n)[:n]
	if t.typ == TokenizerBPE {
		for i := range len(s) {
			buf.symbols[i] = t.vocab.byteIDs[s[i]]
		}
	} else {
		i := 0
		for _, r := range s {
			buf.symbols[i] = t.vocab.runeID(r)
			i++
		}
	}

	symbols, done := t.vocab.compactPairs(buf.symbols)
	// Merges can only shorten the result. Only byte fallback can need
	// more space than the remaining symbol count.
	ids = slices.Grow(ids, len(symbols))
	if done {
		for _, id := range symbols {
			ids = t.appendID(ids, id)
		}
	} else {
		n = len(symbols)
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
			key := [2]int32{nodes[left].id, nodes[right].id}
			if merge, ok := t.vocab.mergeRules[key]; ok {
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

const smallMergeLimit = 32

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
func (e *encoder) initialSymbols(s string, symbols *[smallMergeLimit]int32) int {
	table := e.pieces.early
	left := int32(math.MaxInt32)
	n := 0
	for i := 0; i < len(s); n++ {
		if i+1 < len(s) {
			p := table[s[i]][s[i+1]]
			if p.rank < left && (i+2 == len(s) || p.rank <= table[s[i+1]][s[i+2]].right) {
				symbols[n] = p.id
				i += 2
				if i < len(s) {
					left = table[s[i-1]][s[i]].left
				}
				continue
			}
			left = p.left
		}
		symbols[n] = e.vocab.byteIDs[s[i]]
		i++
	}
	return n
}

// For short ASCII pieces a linear scan over the remaining pairs costs
// less than maintaining a heap. Only the two neighbors of the winning
// pair change. Strict comparison keeps the leftmost pair on equal ranks.
func (e *encoder) smallMerge(s string, ids []int32) []int32 {
	// One bit per original position. A set bit in pairs marks the left
	// symbol of a candidate merge with the next live symbol.
	var symbols [smallMergeLimit]int32
	var merges [smallMergeLimit]bpeMerge
	n := len(s)
	var pairs uint32
	if e.pieces.early != nil {
		n = e.initialSymbols(s, &symbols)
		for i := 0; i+1 < n; i++ {
			if m, ok := e.lookupMerge(symbols[i], symbols[i+1]); ok {
				merges[i] = m
				pairs |= 1 << i
			}
		}
	} else {
		for i := range n {
			symbols[i] = e.vocab.byteIDs[s[i]]
			if i+1 < n {
				m := e.pieces.pairs[s[i]][s[i+1]]
				merges[i] = m
				if m.rank >= 0 {
					pairs |= 1 << i
				}
			}
		}
	}
	alive := uint32(1)<<n - 1
	for pairs != 0 {
		best := bits.TrailingZeros32(pairs)
		for next := pairs & (pairs - 1); next != 0; next &= next - 1 {
			i := bits.TrailingZeros32(next)
			if merges[i].rank < merges[best].rank {
				best = i
			}
		}

		// Replace the left symbol and remove the first live bit to its right.
		// Only the two pairs touching the replacement need new ranks.
		id := merges[best].id
		symbols[best] = id
		left := alive & (uint32(1)<<best - 1)
		right := alive &^ (uint32(2)<<best - 1)
		dead := right & -right
		right &^= dead
		alive &^= dead
		pairs &^= dead | 1<<best
		if left != 0 {
			i := bits.Len32(left) - 1
			pairs &^= 1 << i
			if m, ok := e.lookupMerge(symbols[i], id); ok {
				pairs |= 1 << i
				merges[i] = m
			}
		}
		if right != 0 {
			i := bits.TrailingZeros32(right)
			if m, ok := e.lookupMerge(id, symbols[i]); ok {
				pairs |= 1 << best
				merges[best] = m
			}
		}
	}
	for alive != 0 {
		i := bits.TrailingZeros32(alive)
		ids = e.appendID(ids, symbols[i])
		alive &= alive - 1
	}
	return ids
}
