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
var extraRanges = func() map[string]string {
	r := map[string]string{
		"Lu": "\u1c89\ua7cb-\ua7cc\ua7da\ua7dc\U00010d50-\U00010d65",
		"Ll": "\u1c8a\ua7cd\ua7db\U00010d70-\U00010d85",
		"Lm": "\U00010d4e\U00010d6f\U00016d40-\U00016d42\U00016d6b-\U00016d6c",
		"Lo": "\U000105c0-\U000105f3\U00010d4a-\U00010d4d\U00010d4f\U00010ec2-\U00010ec4" +
			"\U00011380-\U00011389\U0001138b\U0001138e\U00011390-\U000113b5\U000113b7\U000113d1" +
			"\U000113d3\U00011bc0-\U00011be0\U00013460-\U000143fa\U00016100-\U0001611d" +
			"\U00016d43-\U00016d6a\U00018cff\U0001e5d0-\U0001e5ed\U0001e5f0\U0002ebf0-\U0002ee5d",
		"Mc": "\U000113b8-\U000113ba\U000113c2\U000113c5\U000113c7-\U000113ca\U000113cc-\U000113cd" +
			"\U000113cf\U0001171e\U0001612a-\U0001612c",
		"Mn": "\u0897\U00010d69-\U00010d6d\U00010efc\U000113bb-\U000113c0\U000113ce\U000113d0" +
			"\U000113d2\U000113e1-\U000113e2\U00011f5a\U0001611e-\U00016129\U0001612d-\U0001612f" +
			"\U0001e5ee-\U0001e5ef",
		"Nd": "\U00010d40-\U00010d49\U000116d0-\U000116e3\U00011bf0-\U00011bf9" +
			"\U00016130-\U00016139\U00016d70-\U00016d79\U0001ccf0-\U0001ccf9" +
			"\U0001e5f1-\U0001e5fa",
		"Pd": "\U00010d6e",
		"Po": "\u1b4e-\u1b4f\u1b7f\U000113d4-\U000113d5\U000113d7-\U000113d8\U00011be1" +
			"\U00016d6d-\U00016d6f\U0001e5ff",
		"Sm": "\U00010d8e-\U00010d8f",
		"So": "\u2427-\u2429\u2ffc-\u2fff\u31e4-\u31e5\u31ef\U0001cc00-\U0001ccef" +
			"\U0001cd00-\U0001ceb3\U0001f8b2-\U0001f8bb\U0001f8c0-\U0001f8c1\U0001fa89\U0001fa8f" +
			"\U0001fabe\U0001fac6\U0001fadc\U0001fadf\U0001fae9\U0001fbcb-\U0001fbef",
	}
	for name, extra := range r {
		if len(name) == 2 {
			r[name[:1]] += extra
		}
	}
	return r
}()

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
		// The supplement contains only individual runes and inclusive a-b ranges.
		for extra := []rune(extraRanges[category]); len(extra) > 0; {
			lo, hi := extra[0], extra[0]
			extra = extra[1:]
			if len(extra) >= 2 && extra[0] == '-' {
				hi, extra = extra[1], extra[2:]
			}
			for r := lo; r <= hi; r++ {
				set(r)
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
