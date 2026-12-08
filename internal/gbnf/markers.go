package gbnf

import (
	"slices"
	"strings"
)

// MarkerScan tracks the longest suffix that is a proper prefix of a marker.
// State zero is the empty prefix. If several markers match, input order wins.
type MarkerScan struct {
	markers  []string
	prefixes []string
	index    map[string]int
	alphabet []rune
}

func NewMarkerScan(markers []string) *MarkerScan {
	scan := &MarkerScan{markers: markers, prefixes: []string{""}, index: map[string]int{"": 0}}
	for _, marker := range markers {
		for i, r := range marker {
			prefix := marker[:i]
			if _, ok := scan.index[prefix]; !ok {
				scan.index[prefix] = len(scan.prefixes)
				scan.prefixes = append(scan.prefixes, prefix)
			}
			if !slices.Contains(scan.alphabet, r) {
				scan.alphabet = append(scan.alphabet, r)
			}
		}
	}
	slices.Sort(scan.alphabet)
	return scan
}

func (s *MarkerScan) States() int { return len(s.prefixes) }

func (s *MarkerScan) Alphabet() []rune { return s.alphabet }

// Next reports the next state and the matched marker index, or -1 if none.
func (s *MarkerScan) Next(state int, r rune) (to, marker int) {
	suffix := s.prefixes[state] + string(r)
	for i, marker := range s.markers {
		if strings.HasSuffix(suffix, marker) {
			return 0, i
		}
	}
	for i := range suffix {
		if to, ok := s.index[suffix[i:]]; ok {
			return to, -1
		}
	}
	return 0, -1
}
