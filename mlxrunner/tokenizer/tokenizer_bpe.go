package tokenizer

import "unicode/utf8"

type bpeMergeNode struct {
	start int
	prev  int
	next  int
	token string
	id    int32 // vocabulary ID of token, or -1 if it is not in the vocabulary
}

type bpePair struct {
	left  int
	right int
	rank  int
	id    int32 // vocabulary ID of the merged token
	end   int   // byte offset just past the merged token
}

// bpeMerge is a merge rule for a pair of token IDs.
type bpeMerge struct {
	rank int32
	id   int32
}

func bpePairKey(left, right int32) uint64 {
	return uint64(uint32(left))<<32 | uint64(uint32(right))
}

// pairMerges returns Merges keyed by the IDs of the two tokens each rule
// joins, so the merge loop can find a pair's rank and merged ID with one
// integer-keyed lookup instead of building and hashing "left right" and the
// merged string. Rules whose tokens are not all in the vocabulary are left
// out; the merge loop looks those up by string as before. It returns nil, and
// the merge loop uses strings throughout, if two tokens share an ID.
func (v *Vocabulary) pairMerges() map[uint64]bpeMerge {
	v.buildMergeIndex()
	return v.pairMergesByID
}

// runeID returns the vocabulary ID of the single-rune token r, or -1.
// buildMergeIndex must have run.
func (v *Vocabulary) runeID(token string, r rune) int32 {
	if r >= 0 && int(r) < len(v.runeIDs) {
		return v.runeIDs[r]
	}
	if id, ok := v.Reverse[token]; ok {
		return id
	}
	return -1
}

// lowRuneIDs is the size of the rune table: it covers every GPT-2 byte-level
// rune (all below U+0144) and the Latin, Greek and Cyrillic runes common in
// SentencePiece input. Other runes are looked up in Reverse.
const lowRuneIDs = 0x400

// buildMergeIndex builds runeIDs and pairMergesByID from Reverse and Merges.
// The loaders call it once those are complete.
func (v *Vocabulary) buildMergeIndex() {
	v.mergeIndexOnce.Do(func() {
		v.runeIDs = make([]int32, lowRuneIDs)
		for r := range v.runeIDs {
			id, ok := v.Reverse[string(rune(r))]
			if !ok {
				id = -1
			}
			v.runeIDs[r] = id
		}

		seen := make(map[int32]struct{}, len(v.Reverse))
		for _, id := range v.Reverse {
			if _, dup := seen[id]; dup {
				return
			}
			seen[id] = struct{}{}
		}

		pairs := make(map[uint64]bpeMerge, len(v.Merges))
		for key, rank := range v.Merges {
			// Tokens can contain spaces, so try each split of the key, as the
			// string lookup would match any of them.
			for i := range len(key) {
				if key[i] != ' ' {
					continue
				}
				left, right := key[:i], key[i+1:]
				leftID, ok := v.Reverse[left]
				if !ok {
					continue
				}
				rightID, ok := v.Reverse[right]
				if !ok {
					continue
				}
				id, ok := v.Reverse[left+right]
				if !ok {
					continue
				}
				pairs[bpePairKey(leftID, rightID)] = bpeMerge{rank: int32(rank), id: id}
			}
		}
		v.pairMergesByID = pairs
	})
}

type bpePairHeap []bpePair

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
	h[last] = bpePair{}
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

// encodeBPEMerge merges the lowest-rank valid pair, breaking ties left to right.
// Only neighboring pairs need to be rechecked after each merge.
func (t *Tokenizer) encodeBPEMerge(encoded string, ids []int32) []int32 {
	if encoded == "" {
		return ids
	}

	// Normalize malformed UTF-8 to replacement runes before using byte offsets.
	if !utf8.ValidString(encoded) {
		encoded = string([]rune(encoded))
	}
	pairMerges := t.vocab.pairMerges()

	// Most pretokenized pieces fit here; append grows for longer pieces.
	nodes := make([]bpeMergeNode, 0, 32)
	for offset, r := range encoded {
		i := len(nodes)
		token := encoded[offset : offset+utf8.RuneLen(r)]
		id := t.vocab.runeID(token, r)
		nodes = append(nodes, bpeMergeNode{
			start: offset,
			prev:  i - 1,
			next:  i + 1,
			token: token,
			id:    id,
		})
	}

	pairwise := func(left, right int) (bpePair, bool) {
		if left < 0 || right >= len(nodes) {
			return bpePair{}, false
		}
		if nodes[left].token == "" || nodes[right].token == "" {
			return bpePair{}, false
		}

		// Merged tokens remain contiguous spans of the encoded input.
		end := nodes[right].start + len(nodes[right].token)
		if pairMerges != nil && nodes[left].id >= 0 && nodes[right].id >= 0 {
			merge, ok := pairMerges[bpePairKey(nodes[left].id, nodes[right].id)]
			if !ok {
				return bpePair{}, false
			}
			return bpePair{left: left, right: right, rank: int(merge.rank), id: merge.id, end: end}, true
		}

		rank, ok := t.vocab.Merges[nodes[left].token+" "+nodes[right].token]
		if !ok {
			return bpePair{}, false
		}
		id, ok := t.vocab.Reverse[encoded[nodes[left].start:end]]
		if !ok {
			return bpePair{}, false
		}
		return bpePair{left: left, right: right, rank: rank, id: id, end: end}, true
	}

	pairs := make(bpePairHeap, 0, 32)
	for i := range len(nodes) - 1 {
		if pair, ok := pairwise(i, i+1); ok {
			pairs = pairs.push(pair)
		}
	}

	for len(pairs) > 0 {
		var pair bpePair
		pairs, pair = pairs.pop()
		left, right := nodes[pair.left], nodes[pair.right]
		if left.token == "" || right.token == "" {
			continue
		}
		if left.next != pair.right || right.prev != pair.left {
			continue
		}
		// The right token has grown since this pair was queued.
		if right.start+len(right.token) != pair.end {
			continue
		}

		nodes[pair.left].token = encoded[left.start:pair.end]
		nodes[pair.left].id = pair.id
		nodes[pair.right].token = ""
		nodes[pair.left].next = right.next
		if right.next < len(nodes) {
			nodes[right.next].prev = pair.left
		}

		if pair, ok := pairwise(nodes[pair.left].prev, pair.left); ok {
			pairs = pairs.push(pair)
		}
		if pair, ok := pairwise(pair.left, nodes[pair.left].next); ok {
			pairs = pairs.push(pair)
		}
	}

	for _, node := range nodes {
		if node.token == "" {
			continue
		}

		if node.id >= 0 {
			ids = append(ids, node.id)
			continue
		}

		ids = t.appendByteFallback(ids, node.token)
	}

	return ids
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

func decodeByteLevelRune(r rune) (byte, bool) {
	switch {
	case r >= 0x00 && r <= 0xFF:
		return byte(r), true
	case r == 0x0100:
		return 0x00, true
	case r == 0x0143:
		return 0x00ad, true
	case r > 0x0100 && r <= 0x0120:
		return byte(r - 0x0100), true
	case r > 0x0120 && r <= 0x0142:
		return byte(r - 0x00a2), true
	default:
		return 0, false
	}
}
