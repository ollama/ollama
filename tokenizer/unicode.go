package tokenizer

import (
	"fmt"
	"regexp/syntax"
	"strings"
	"unicode"

	"golang.org/x/text/unicode/rangetable"
)

// Changes to the word categories between Go's Unicode 15.0 tables and
// Unicode 16.0 in tokenizers 0.22.2. Both scanners and the regexp fallback
// use these ranges. Remove the supplement once the Go tables catch up.
var unicodeAdditions = map[string][][2]rune{
	"Lu": {
		{0x1c89, 0x1c89},
		{0xa7cb, 0xa7cc},
		{0xa7da, 0xa7da},
		{0xa7dc, 0xa7dc},
		{0x10d50, 0x10d65},
	},
	"Ll": {{0x1c8a, 0x1c8a}, {0xa7cd, 0xa7cd}, {0xa7db, 0xa7db}, {0x10d70, 0x10d85}},
	"Lm": {{0x10d4e, 0x10d4e}, {0x10d6f, 0x10d6f}, {0x16d40, 0x16d42}, {0x16d6b, 0x16d6c}},
	"Lo": {
		{0x105c0, 0x105f3},
		{0x10d4a, 0x10d4d},
		{0x10d4f, 0x10d4f},
		{0x10ec2, 0x10ec4},
		{0x11380, 0x11389},
		{0x1138b, 0x1138b},
		{0x1138e, 0x1138e},
		{0x11390, 0x113b5},
		{0x113b7, 0x113b7},
		{0x113d1, 0x113d1},
		{0x113d3, 0x113d3},
		{0x11bc0, 0x11be0},
		{0x13460, 0x143fa},
		{0x16100, 0x1611d},
		{0x16d43, 0x16d6a},
		{0x18cff, 0x18cff},
		{0x1e5d0, 0x1e5ed},
		{0x1e5f0, 0x1e5f0},
		{0x2ebf0, 0x2ee5d},
	},
	"Mc": {
		{0x113b8, 0x113ba},
		{0x113c2, 0x113c2},
		{0x113c5, 0x113c5},
		{0x113c7, 0x113ca},
		{0x113cc, 0x113cd},
		{0x113cf, 0x113cf},
		{0x1171e, 0x1171e},
		{0x1612a, 0x1612c},
	},
	"Mn": {
		{0x0897, 0x0897},
		{0x10d69, 0x10d6d},
		{0x10efc, 0x10efc},
		{0x113bb, 0x113c0},
		{0x113ce, 0x113ce},
		{0x113d0, 0x113d0},
		{0x113d2, 0x113d2},
		{0x113e1, 0x113e2},
		{0x11f5a, 0x11f5a},
		{0x1611e, 0x16129},
		{0x1612d, 0x1612f},
		{0x1e5ee, 0x1e5ef},
	},
	"Nd": {
		{0x10d40, 0x10d49},
		{0x116d0, 0x116e3},
		{0x11bf0, 0x11bf9},
		{0x16130, 0x16139},
		{0x16d70, 0x16d79},
		{0x1ccf0, 0x1ccf9},
		{0x1e5f1, 0x1e5fa},
	},
	"Pd": {{0x10d6e, 0x10d6e}},
	"Po": {
		{0x1b4e, 0x1b4f},
		{0x1b7f, 0x1b7f},
		{0x113d4, 0x113d5},
		{0x113d7, 0x113d8},
		{0x11be1, 0x11be1},
		{0x16d6d, 0x16d6f},
		{0x1e5ff, 0x1e5ff},
	},
	"Sm": {{0x10d8e, 0x10d8f}},
	"So": {
		{0x2427, 0x2429},
		{0x2ffc, 0x2fff},
		{0x31e4, 0x31e5},
		{0x31ef, 0x31ef},
		{0x1cc00, 0x1ccef},
		{0x1cd00, 0x1ceb3},
		{0x1f8b2, 0x1f8bb},
		{0x1f8c0, 0x1f8c1},
		{0x1fa89, 0x1fa89},
		{0x1fa8f, 0x1fa8f},
		{0x1fabe, 0x1fabe},
		{0x1fac6, 0x1fac6},
		{0x1fadc, 0x1fadc},
		{0x1fadf, 0x1fadf},
		{0x1fae9, 0x1fae9},
		{0x1fbcb, 0x1fbef},
	},
}

// A single lookup supplies all the properties used by the word scanners.
// Allocate pages only for ranges that occur, shared by all tokenizers.
type runeFlags uint8

const (
	isLetter runeFlags = 1 << iota
	isMark
	isUpper
	isLower
	isNumber
	isWord
	isPunctuationOrSymbol
	isSpace
)

var runePages = func() (pages [unicode.MaxRune/256 + 1]*[256]runeFlags) {
	for category, flags := range map[string]runeFlags{
		"L": isLetter | isWord, "M": isMark | isWord,
		"Lu": isUpper, "Lt": isUpper, "Ll": isLower,
		"N": isNumber, "Nd": isWord, "Nl": isWord, "Pc": isWord,
		"P": isPunctuationOrSymbol, "S": isPunctuationOrSymbol,
		"White_Space": isSpace, "Other_Alphabetic": isWord,
	} {
		set := func(r rune) {
			if pages[r>>8] == nil {
				pages[r>>8] = new([256]runeFlags)
			}
			pages[r>>8][byte(r)] |= flags
		}
		table := unicode.Categories[category]
		if table == nil {
			table = unicode.Properties[category]
		}
		rangetable.Visit(table, set)
		for name, ranges := range unicodeAdditions {
			if strings.HasPrefix(name, category) {
				for _, span := range ranges {
					for r := span[0]; r <= span[1]; r++ {
						set(r)
					}
				}
			}
		}
	}
	return pages
}()

func properties(r rune) runeFlags {
	if page := runePages[r>>8]; page != nil {
		return page[byte(r)]
	}
	return 0
}

// Format only the added ranges for inclusion in RE2 character classes.
var extraRanges = func() map[string]string {
	extra := make(map[string]string)
	for category, ranges := range unicodeAdditions {
		var b strings.Builder
		for _, span := range ranges {
			b.WriteRune(span[0])
			if span[0] != span[1] {
				b.WriteByte('-')
				b.WriteRune(span[1])
			}
		}
		extra[category] = b.String()
		extra[category[:1]] += b.String()
	}
	return extra
}()

// propertyClass extends \pL or \p{Lu} with the same categories as the
// scanners. Leave properties without changes to the regexp parser.
func propertyClass(s string) (string, int, error) {
	if len(s) == 0 {
		return "", 0, nil
	}
	name, n := s[:1], 1
	if s[0] == '{' {
		var ok bool
		name, _, ok = strings.Cut(s[1:], "}")
		if !ok {
			return "", 0, nil
		}
		n = len(name) + 2
	}
	extra := extraRanges[name]
	if extra == "" {
		return "", 0, nil
	}
	class := `\p{` + name + "}"
	// U+1171E moved from Mn to Mc in Unicode 16.
	if name == "Mn" {
		var err error
		class, err = complement(`\P{Mn}\x{1171e}`)
		if err != nil {
			return "", 0, err
		}
	}
	return class + extra, n, nil
}

// Expand a negated property inside a larger class such as [\P{L}_].
func complement(class string) (string, error) {
	re, err := syntax.Parse("[^"+class+"]", syntax.Perl)
	if err != nil {
		return "", err
	}
	if re.Op != syntax.OpCharClass {
		return "", fmt.Errorf("expected a Unicode character class, got %q", re)
	}
	var b strings.Builder
	for i := 0; i < len(re.Rune); i += 2 {
		fmt.Fprintf(&b, `\x{%x}-\x{%x}`, re.Rune[i], re.Rune[i+1])
	}
	return b.String(), nil
}
