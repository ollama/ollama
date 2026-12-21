package tokenizer

import (
	"iter"
	"strings"
)

// The first byte is checked at every input position. Use a direct table for
// the root and sparse maps for the remaining prefixes of added tokens.
type addedTokenMatcher struct {
	first  *[256]*addedTokenNode
	starts string
}

type addedTokenNode struct {
	children map[byte]*addedTokenNode
	token    string // Original content, even when the matching spelling is normalized.
}

func (m *addedTokenMatcher) add(pattern, token string) {
	if pattern == "" {
		return
	}
	if m.first == nil {
		m.first = new([256]*addedTokenNode)
	}
	if m.first[pattern[0]] == nil {
		m.first[pattern[0]] = &addedTokenNode{}
		m.starts += pattern[:1]
	}
	node := m.first[pattern[0]]
	for i := 1; i < len(pattern); i++ {
		if node.children == nil {
			node.children = make(map[byte]*addedTokenNode)
		}
		if node.children[pattern[i]] == nil {
			node.children[pattern[i]] = &addedTokenNode{}
		}
		node = node.children[pattern[i]]
	}
	if node.token == "" {
		node.token = token
	}
}

func (m *addedTokenMatcher) split(s string) iter.Seq[encodeChunk] {
	return func(yield func(encodeChunk) bool) {
		if m.first == nil {
			if s != "" {
				yield(encodeChunk{text: s})
			}
			return
		}
		start := 0
		// IndexByte can skip long stretches of ordinary text. Remember the
		// next match for each prefix so a common one never forces a rescan
		// of the entire suffix for an absent one.
		next := [2]int{-1, -1}
		for i := 0; i < len(s); {
			if len(m.starts) <= 2 {
				at := len(s)
				for k := range len(m.starts) {
					if next[k] < i {
						j := strings.IndexByte(s[i:], m.starts[k])
						if j < 0 {
							next[k] = len(s)
						} else {
							next[k] = i + j
						}
					}
					at = min(at, next[k])
				}
				if at == len(s) {
					break
				}
				i = at
			}
			end, token := i, ""
			node := m.first[s[i]]
			for j := i + 1; node != nil; j++ {
				if node.token != "" {
					end, token = j, node.token
				}
				if j == len(s) {
					break
				}
				node = node.children[s[j]]
			}
			if token == "" {
				i++
				continue
			}
			// Keep the longest match at the earliest position.
			if start < i && !yield(encodeChunk{text: s[start:i]}) {
				return
			}
			if !yield(encodeChunk{text: token, isSpecial: true}) {
				return
			}
			i, start = end, end
		}
		if start < len(s) {
			yield(encodeChunk{text: s[start:]})
		}
	}
}
