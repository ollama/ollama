package llm

import (
	"errors"
	"log/slog"
	"slices"
	"strings"

	"github.com/ollama/ollama/fs/gguf"
)

type specialTokenNode struct {
	edgeStart uint32
	edgeEnd   uint32
	terminal  bool
}

type specialTokenEdge struct {
	b    byte
	next uint32
}

// specialTokens holds the texts llama-server matches as special tokens.
type specialTokens struct {
	texts  map[string]struct{}
	root   [256]uint32 // 1-based index into nodes; 0 means no token starts with this byte
	second [256]bool   // bytes that appear as the second byte of any special token
	starts []byte      // sorted distinct first bytes
	nodes  []specialTokenNode
	edges  []specialTokenEdge
	maxLen int
}

// specialTokenIDKeys name tokens llama.cpp may mark as control at load even
// when the GGUF types them as normal.
var specialTokenIDKeys = []string{
	"tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
	"tokenizer.ggml.eom_token_id", "tokenizer.ggml.unknown_token_id", "tokenizer.ggml.seperator_token_id",
	"tokenizer.ggml.padding_token_id", "tokenizer.ggml.mask_token_id", "tokenizer.ggml.cls_token_id",
	"tokenizer.ggml.fim_pre_token_id", "tokenizer.ggml.fim_suf_token_id", "tokenizer.ggml.fim_mid_token_id",
	"tokenizer.ggml.fim_pad_token_id", "tokenizer.ggml.fim_rep_token_id", "tokenizer.ggml.fim_sep_token_id",
}

// readSpecialTokens reads the tokens llama.cpp parses as special from a
// GGUF: those typed unknown, control or user-defined, and those named by the
// special token IDs.
func readSpecialTokens(path string) (*specialTokens, error) {
	m, err := gguf.ReadFileMetadata(path, -1)
	if err != nil {
		return nil, err
	}
	tokens := m.KeyValue("tokenizer.ggml.tokens").Strings()
	types := m.KeyValue("tokenizer.ggml.token_type").Ints()
	if len(tokens) == 0 || len(types) != len(tokens) {
		return nil, errors.New("no token types")
	}
	var texts []string
	for id, typ := range types {
		switch typ {
		case 2, 3, 4: // unknown, control, user-defined
			texts = append(texts, tokens[id])
		}
	}
	for _, key := range specialTokenIDKeys {
		if kv := m.KeyValue(key); kv.Valid() {
			if id := kv.Value.Uint(); id < uint64(len(tokens)) {
				texts = append(texts, tokens[id])
			}
		}
	}
	return newSpecialTokens(texts), nil
}

func newSpecialTokens(texts []string) *specialTokens {
	t := &specialTokens{texts: make(map[string]struct{}, len(texts))}
	sorted := make([]string, 0, len(texts))
	for _, text := range texts {
		if text == "" {
			continue
		}
		if _, dup := t.texts[text]; dup {
			continue
		}
		t.texts[text] = struct{}{}
		sorted = append(sorted, text)
		if len(text) > t.maxLen {
			t.maxLen = len(text)
		}
		if len(text) > 1 {
			t.second[text[1]] = true
		}
	}
	if len(sorted) == 0 {
		return t
	}
	slices.Sort(sorted)
	// Index 0 is the sentinel for "no transition".
	t.nodes = make([]specialTokenNode, 1, len(sorted)+1)
	for i := 0; i < len(sorted); {
		b := sorted[i][0]
		start := i
		for i < len(sorted) && sorted[i][0] == b {
			i++
		}
		t.starts = append(t.starts, b)
		t.root[b] = t.buildTrie(sorted[start:i], 1)
	}
	return t
}

// buildTrie inserts a sorted, non-empty group of unique tokens sharing the
// same prefix of length depth and returns the node's 1-based index.
func (t *specialTokens) buildTrie(group []string, depth int) uint32 {
	nodeIdx := uint32(len(t.nodes))
	t.nodes = append(t.nodes, specialTokenNode{})

	i := 0
	if len(group[0]) == depth {
		t.nodes[nodeIdx].terminal = true
		i = 1
	}

	edgeStart := uint32(len(t.edges))
	for j := i; j < len(group); {
		b := group[j][depth]
		for j < len(group) && group[j][depth] == b {
			j++
		}
		t.edges = append(t.edges, specialTokenEdge{b: b})
	}
	edgeEnd := uint32(len(t.edges))
	t.nodes[nodeIdx].edgeStart = edgeStart
	t.nodes[nodeIdx].edgeEnd = edgeEnd

	edgeIdx := edgeStart
	for j := i; j < len(group); {
		b := group[j][depth]
		start := j
		for j < len(group) && group[j][depth] == b {
			j++
		}
		child := t.buildTrie(group[start:j], depth+1)
		t.edges[edgeIdx].next = child
		edgeIdx++
	}
	return nodeIdx
}

func (t *specialTokens) step(nodeIdx uint32, b byte) uint32 {
	n := t.nodes[nodeIdx]
	for _, e := range t.edges[n.edgeStart:n.edgeEnd] {
		if e.b >= b {
			if e.b == b {
				return e.next
			}
			return 0
		}
	}
	return 0
}

// matchTail continues a trie match from nodeIdx (after matching one byte)
// starting at segments[segIdx].Text[pos]. A terminal match counts only once
// the scan has reached segment firstContentIdx or later.
func (t *specialTokens) matchTail(nodeIdx uint32, segments []PromptSegment, segIdx, pos, firstContentIdx int) bool {
	s := segments[segIdx].Text
	for {
		for pos < len(s) {
			nodeIdx = t.step(nodeIdx, s[pos])
			if nodeIdx == 0 {
				return false
			}
			if segIdx >= firstContentIdx && t.nodes[nodeIdx].terminal {
				return true
			}
			pos++
		}
		segIdx++
		if segIdx >= len(segments) {
			return false
		}
		s = segments[segIdx].Text
		pos = 0
	}
}

func (t *specialTokens) overlapsPrecedingBoundary(segments []PromptSegment, contentIdx int) bool {
	if t.maxLen <= 1 {
		return false
	}
	rem := t.maxLen - 1
	for j := contentIdx - 1; j >= 0 && rem > 0; j-- {
		prev := segments[j].Text
		if prev == "" {
			continue
		}
		if segments[j].Content {
			break
		}
		take := min(len(prev), rem)
		for off := len(prev) - take; off < len(prev); off++ {
			nodeIdx := t.root[prev[off]]
			if nodeIdx == 0 {
				continue
			}
			if t.matchTail(nodeIdx, segments, j, off+1, contentIdx) {
				return true
			}
		}
		rem -= take
	}
	return false
}

func (t *specialTokens) scanContentSegment(segments []PromptSegment, segIdx int) bool {
	s := segments[segIdx].Text
	if len(t.starts) <= 4 {
		for _, b0 := range t.starts {
			nodeIdx := t.root[b0]
			if t.nodes[nodeIdx].terminal {
				if strings.IndexByte(s, b0) >= 0 {
					return true
				}
				continue
			}
			for pos := 0; pos < len(s); {
				idx := strings.IndexByte(s[pos:], b0)
				if idx < 0 {
					break
				}
				pos += idx
				if pos+1 < len(s) && !t.second[s[pos+1]] {
					pos++
					continue
				}
				if t.matchTail(nodeIdx, segments, segIdx, pos+1, segIdx) {
					return true
				}
				pos++
			}
		}
		return false
	}

	for pos := 0; pos < len(s); pos++ {
		nodeIdx := t.root[s[pos]]
		if nodeIdx == 0 {
			continue
		}
		if t.nodes[nodeIdx].terminal {
			return true
		}
		if pos+1 < len(s) && !t.second[s[pos+1]] {
			continue
		}
		if t.matchTail(nodeIdx, segments, segIdx, pos+1, segIdx) {
			return true
		}
	}
	return false
}

// overlapsContent reports whether a special token's text in the joined
// segments overlaps message content, so tokenizing the prompt whole could
// turn message text into a special token.
func (t *specialTokens) overlapsContent(segments []PromptSegment) bool {
	if len(t.starts) == 0 {
		return false
	}
	for i, seg := range segments {
		if !seg.Content || seg.Text == "" {
			continue
		}
		if t.overlapsPrecedingBoundary(segments, i) {
			return true
		}
		if t.scanContentSegment(segments, i) {
			return true
		}
	}
	return false
}

// specials returns the model's special tokens, or nil if they can't be read.
func (s *llamaServerRunner) specials() *specialTokens {
	s.specialOnce.Do(func() {
		if s.special != nil || s.launch.modelPath == "" {
			return
		}
		special, err := readSpecialTokens(s.launch.modelPath)
		if err != nil {
			slog.Debug("could not read special tokens; tokenizing message content separately", "error", err)
			return
		}
		s.special = special
	})
	return s.special
}
