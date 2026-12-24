package tokenizer

import (
	"cmp"
	"iter"
	"strings"
	"unicode"
	"unicode/utf8"
)

// The first byte is checked at every input position. Use a direct table for
// the root and sparse nodes for the remaining prefixes of added tokens.
type addedTokenMatcher struct {
	first  *[256]*addedTokenNode
	starts string
	second [256]bool // possible second bytes across all added tokens
	spaces bool      // some token contains or strips whitespace
}

type addedTokenNode struct {
	// Most prefixes have only one continuation. Store it directly and
	// allocate a map only for additional branches.
	child  *addedTokenNode
	others map[byte]*addedTokenNode
	token  string // Original content, even when the matching spelling is normalized.
	key    byte   // Byte leading to child.
	addedTokenOptions
}

type addedTokenOptions struct {
	SingleWord bool `json:"single_word"`
	LStrip     bool `json:"lstrip"`
	RStrip     bool `json:"rstrip"`
}

func (m *addedTokenMatcher) add(pattern, token string, options addedTokenOptions) {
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
	if len(pattern) > 1 {
		m.second[pattern[1]] = true
	}
	m.spaces = m.spaces || options.LStrip || options.RStrip || strings.ContainsAny(pattern, " \t\n")
	node := m.first[pattern[0]]
	for i := 1; i < len(pattern); i++ {
		b := pattern[i]
		if node.child == nil {
			node.key, node.child = b, &addedTokenNode{}
		}
		if node.key == b {
			node = node.child
			continue
		}
		if node.others == nil {
			node.others = make(map[byte]*addedTokenNode)
		}
		if node.others[b] == nil {
			node.others[b] = &addedTokenNode{}
		}
		node = node.others[b]
	}
	if node.token == "" {
		node.token = token
		node.addedTokenOptions = options
	}
}

// AddedToken uses Unicode word characters, including join controls, on
// either side of the match, even for a token that starts with punctuation.
func wholeWord(before, after string) bool {
	left, _ := utf8.DecodeLastRuneInString(before)
	right, _ := utf8.DecodeRuneInString(after)
	return (properties(left)|properties(right))&isWord == 0 &&
		!unicode.Is(unicode.Join_Control, left) && !unicode.Is(unicode.Join_Control, right)
}

func (m *addedTokenMatcher) split(s string, literal bool) iter.Seq[encodeChunk] {
	return m.splitBetween(s, "", "", literal)
}

// Only s can match a token. The adjacent text still counts for single_word.
func (m *addedTokenMatcher) splitBetween(s, before, after string, preserveSpace bool) iter.Seq[encodeChunk] {
	return func(yield func(encodeChunk) bool) {
		i := 0
		if len(m.starts) == 1 {
			i = strings.IndexByte(s, m.starts[0])
		}
		if m.first == nil || i < 0 {
			if s != "" {
				yield(encodeChunk{text: s})
			}
			return
		}
		start := 0
		stripLeft := false
		// IndexByte can skip long stretches of ordinary text. Remember the
		// next match for each prefix so a common one never forces a rescan
		// of the entire suffix for an absent one.
		next := [2]int{-1, -1}
		for i < len(s) {
			node := m.first[s[i]]
			if node == nil {
				if len(m.starts) > len(next) {
					i++
					continue
				}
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
				node = m.first[s[i]]
			}
			// A run of prefix bytes like "<<<" shouldn't need a trie
			// lookup at every position. Single-byte tokens still match.
			if node.token == "" && (i+1 == len(s) || !m.second[s[i+1]]) {
				i++
				continue
			}
			end := i
			var match *addedTokenNode
			for j := i + 1; node != nil; j++ {
				if node.token != "" {
					end, match = j, node
				}
				if j == len(s) || node.child == nil {
					break
				}
				if node.key == s[j] {
					node = node.child
				} else {
					node = node.others[s[j]]
				}
			}
			if match == nil {
				i++
				continue
			}
			// Hugging Face applies single_word after choosing the longest
			// match. A rejected match stays in the ordinary text.
			if match.SingleWord && !wholeWord(cmp.Or(s[:i], before), cmp.Or(s[end:], after)) {
				i = end
				continue
			}
			// EncodeLiteral keeps whitespace. Segmented encoding trims
			// the entire gap, which can span several segments.
			if start < i {
				gap := s[start:i]
				if stripLeft {
					gap = strings.TrimLeftFunc(gap, unicode.IsSpace)
				}
				if match.LStrip && !preserveSpace {
					gap = strings.TrimRightFunc(gap, unicode.IsSpace)
				}
				if gap != "" && !yield(encodeChunk{text: gap}) {
					return
				}
			}
			if !yield(encodeChunk{text: match.token, isSpecial: true, lstrip: match.LStrip, rstrip: match.RStrip}) {
				return
			}
			stripLeft = match.RStrip && !preserveSpace
			i, start = end, end
		}
		tail := s[start:]
		if stripLeft {
			tail = strings.TrimLeftFunc(tail, unicode.IsSpace)
		}
		if tail != "" {
			yield(encodeChunk{text: tail})
		}
	}
}
