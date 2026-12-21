package tokenizer

import "iter"

// The first byte is checked at every input position. Use a direct table for
// the root and sparse maps for the remaining prefixes of added tokens.
type addedTokenMatcher struct {
	first *[256]*addedTokenNode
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
		for i := 0; i < len(s); {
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
