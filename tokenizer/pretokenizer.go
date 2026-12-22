package tokenizer

import (
	"encoding/json"
	"fmt"
	"iter"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

const defaultBPEPattern = contractions + `| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`

type pretokenizer struct {
	re                  *regexp.Regexp
	words               wordPattern
	whitespaceGroup     int
	numberGroup         int
	requireWordBoundary bool
	whitespaceCuts      bool // splits the same on both sides of a cut
	behavior            string
	invert              bool
	prefixSpace         bool
	byteLevel           bool
}

func loadPretokenizers(data json.RawMessage) ([]pretokenizer, error) {
	if len(data) == 0 || string(data) == "null" {
		pt, err := compileSplit(defaultBPEPattern, "Isolated", false)
		return []pretokenizer{pt}, err
	}
	var all []pretokenizer
	pending := []json.RawMessage{data}
	for len(pending) > 0 {
		data := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		var raw struct {
			Type          string            `json:"type"`
			Pretokenizers []json.RawMessage `json:"pretokenizers"`
			Pattern       struct {
				Regex  string  `json:"Regex"`
				String *string `json:"String"`
			} `json:"pattern"`
			Behavior       string `json:"behavior"`
			Invert         bool   `json:"invert"`
			UseRegex       *bool  `json:"use_regex"`
			AddPrefixSpace bool   `json:"add_prefix_space"`
		}
		if err := json.Unmarshal(data, &raw); err != nil {
			return nil, fmt.Errorf("invalid pretokenizer: %w", err)
		}
		var pt pretokenizer
		var err error
		switch raw.Type {
		case "Sequence":
			// Stack children in reverse to retain their published execution order.
			for i := len(raw.Pretokenizers) - 1; i >= 0; i-- {
				pending = append(pending, raw.Pretokenizers[i])
			}
			continue
		case "Split":
			pattern := raw.Pattern.Regex
			if raw.Pattern.String != nil {
				pattern = regexp.QuoteMeta(*raw.Pattern.String)
			}
			pt, err = compileSplit(pattern, raw.Behavior, raw.Invert)
		case "ByteLevel":
			if raw.UseRegex == nil || *raw.UseRegex {
				pt, err = compileSplit(defaultBPEPattern, "Isolated", false)
			}
			pt.prefixSpace = raw.AddPrefixSpace
			pt.byteLevel = true
		default:
			return nil, fmt.Errorf("unsupported pretokenizer %q", raw.Type)
		}
		if err != nil {
			return nil, err
		}
		all = append(all, pt)
	}
	for i, pt := range all {
		// Byte mapping happens in encodeChunkInto, after the splitting pipeline.
		if pt.byteLevel {
			if i != len(all)-1 {
				return nil, fmt.Errorf("ByteLevel must be the final pretokenizer")
			}
			if pt.re == nil && pt.words == 0 && !pt.prefixSpace {
				all = all[:i]
			}
		}
	}
	return all, nil
}

func compileSplit(pattern, behavior string, invert bool) (pretokenizer, error) {
	// Only substitute the scanner for exact, isolated publisher patterns.
	// All other patterns and delimiter behaviors use the general splitter.
	if behavior == "" || behavior == "Isolated" {
		if words := wordPatterns[pattern]; words != 0 {
			return pretokenizer{words: words, behavior: behavior, invert: invert}, nil
		}
	}
	return compileRegexSplit(pattern, behavior, invert)
}

func compileRegexSplit(pattern, behavior string, invert bool) (pretokenizer, error) {
	pt := pretokenizer{behavior: behavior, invert: invert, whitespaceGroup: -1}
	switch behavior {
	case "", "Isolated", "Removed", "MergedWithPrevious", "MergedWithNext", "Contiguous":
	default:
		return pt, fmt.Errorf("unsupported split behavior %q", behavior)
	}
	// RE2 cannot express these lookaheads. Capture maximal number runs
	// and split them into groups of three from the right in matches.
	switch pattern {
	case `\d{1,3}(?=(?:\d{3})*\b)`:
		pt.numberGroup = 1
		pt.requireWordBoundary = true
		pt.whitespaceCuts = behavior == "" || behavior == "Isolated"
		pattern = `(\p{Nd}+)`
	case `(?:\r?\n)+(?!\r?\n)`:
		// A maximal newline run already satisfies the negative lookahead.
		pattern = `(?:\r?\n)+`
		pt.whitespaceCuts = behavior == "MergedWithNext"
	}
	// Only the matched trailing-whitespace alternative may backtrack. Other
	// alternatives that consume whitespace keep their original boundaries.
	const whitespaceSuffix = `\s+(?!\S)|\s+`
	prefix, trailingWhitespace := strings.CutSuffix(pattern, whitespaceSuffix)
	trailingWhitespace = trailingWhitespace && startsAlternative(prefix)
	if trailingWhitespace {
		pattern = prefix + `(\s+)|\s+`
	}
	// Native Tekken patterns can include other alternatives and captures.
	// Only the number alternative is grouped from the right.
	before, after, numbers := strings.Cut(pattern, tekkenNumbers)
	numbers = numbers && startsAlternative(before) && (after == "" || after[0] == '|')
	groups := pattern
	if numbers {
		groups = before + after
	}
	// Only noncapturing groups and the publisher contraction groups are
	// supported here. Oniguruma's other flag groups can differ from RE2:
	// full case folding matches ss to ß, and m changes dot/newline behavior.
	groups = strings.ReplaceAll(strings.ReplaceAll(groups, foldedContractions, ""), "(?:", "")
	if strings.Contains(groups, "(?") {
		return pt, fmt.Errorf("unsupported pretokenizer group in %q", pattern)
	}
	if numbers {
		pattern = before + `(?P<numbers>\p{N}+)` + after
	}
	// Oniguruma's whitespace class is Unicode; Go's \s is ASCII only.
	const spaces = `\p{Z}\x{85}\x{9}-\x{D}`
	var rewritten strings.Builder
	inClass := false
	for i := 0; i < len(pattern); i++ {
		switch pattern[i] {
		case '[':
			if inClass {
				return pt, fmt.Errorf("unsupported nested character class in %q", pattern)
			}
			inClass = true
		case ']':
			inClass = false
		case '&':
			if inClass && i+1 < len(pattern) && pattern[i+1] == '&' {
				return pt, fmt.Errorf("unsupported character-class intersection in %q", pattern)
			}
		case '^', '$':
			if !inClass {
				return pt, fmt.Errorf("unsupported pretokenizer anchor in %q", pattern)
			}
		case '\\':
			if i+1 < len(pattern) {
				next := pattern[i+1]
				var class string
				switch next {
				case 's', 'S':
					class = spaces
				case 'd', 'D':
					class = `\p{Nd}` + extraRanges["Nd"]
				case 'w', 'W':
					class = `\p{L}\p{M}\p{N}\p{Pc}` + extraRanges["L"] + extraRanges["M"] + extraRanges["N"]
				case 'p', 'P':
					var n int
					var err error
					class, n, err = propertyClass(pattern[i+2:])
					if err != nil {
						return pt, err
					}
					i += n
				}
				if class != "" {
					negated := next >= 'A' && next <= 'Z'
					if negated && inClass {
						// An inner ^ would negate the entire surrounding class.
						inverse, err := complement(class)
						if err != nil {
							return pt, err
						}
						class = inverse
					}
					if !inClass {
						rewritten.WriteByte('[')
						if negated {
							rewritten.WriteByte('^')
						}
					}
					rewritten.WriteString(class)
					if !inClass {
						rewritten.WriteByte(']')
					}
					i++
					continue
				}
				if next == 'b' || next == 'B' || next == 'A' || next == 'z' {
					return pt, fmt.Errorf("unsupported pretokenizer boundary in %q", pattern)
				}
				rewritten.WriteByte(pattern[i])
				rewritten.WriteByte(next)
				i++
				continue
			}
		}
		rewritten.WriteByte(pattern[i])
	}
	var err error
	pt.re, err = regexp.Compile(rewritten.String())
	if err != nil {
		return pt, fmt.Errorf("unsupported pretokenizer regex %q: %w", pattern, err)
	}
	if pt.re.MatchString("") {
		return pt, fmt.Errorf("pretokenizer regex %q matches empty input", pattern)
	}
	if trailingWhitespace {
		pt.whitespaceGroup = pt.re.NumSubexp()
	}
	if group := pt.re.SubexpIndex("numbers"); group > 0 {
		pt.numberGroup = group
	}
	return pt, nil
}

// startsAlternative reports whether an alternative starts after prefix. An odd
// number of backslashes makes the pipe a literal.
func startsAlternative(prefix string) bool {
	s, ok := strings.CutSuffix(prefix, "|")
	return prefix == "" || ok && (len(s)-len(strings.TrimRight(s, `\`)))%2 == 0
}

// numberGroups splits a run of Unicode numbers into right-aligned triples.
func numberGroups(run string) iter.Seq2[int, int] {
	return func(yield func(int, int) bool) {
		remaining := (utf8.RuneCountInString(run)-1)%3 + 1
		start := 0
		for i, r := range run {
			remaining--
			if remaining == 0 {
				end := i + utf8.RuneLen(r)
				if !yield(start, end) {
					return
				}
				start, remaining = end, 3
			}
		}
	}
}

// Oniguruma uses its Latin-1 word table for the first 256 code points.
// Beyond it, alphabetic symbols also count as word characters, while
// non-decimal numbers such as circled digits need not be word characters.
func wordRune(r rune) bool {
	if r <= unicode.MaxLatin1 {
		return unicode.IsLetter(r) || unicode.IsNumber(r) || r == '_'
	}
	return properties(r)&isWord != 0
}

func (p pretokenizer) matches(text string) iter.Seq2[int, int] {
	return func(yield func(int, int) bool) {
		for offset := 0; offset < len(text); {
			loc := p.re.FindStringSubmatchIndex(text[offset:])
			if loc == nil {
				break
			}
			start, end := offset+loc[0], offset+loc[1]
			if g := 2 * p.numberGroup; g > 0 && loc[g] == loc[0] && loc[g+1] == loc[1] {
				r, _ := utf8.DecodeRuneInString(text[end:])
				if !p.requireWordBoundary || end == len(text) || !wordRune(r) {
					for left, right := range numberGroups(text[start:end]) {
						if !yield(start+left, start+right) {
							return
						}
					}
				}
				offset = end
				continue
			}
			if p.whitespaceGroup > 0 && loc[2*p.whitespaceGroup] >= 0 && end < len(text) {
				_, size := utf8.DecodeLastRuneInString(text[start:end])
				if end-start > size {
					end -= size
				}
			}
			if !yield(start, end) {
				return
			}
			offset = end
		}
	}
}

// split emits slices of the original text. Keeping just the pending start
// lets adjacent delimiters merge without copying or concatenating strings.
func (p pretokenizer) split(text string, yield func(string)) {
	if text == "" {
		return
	}
	if p.prefixSpace && !strings.HasPrefix(text, " ") {
		text = " " + text
	}
	if p.words != 0 {
		p.words.split(text, yield)
		return
	}
	if p.re == nil {
		yield(text)
		return
	}

	pending := -1
	previousDelimiter := false
	emit := func(start, end int, delimiter bool) {
		var join bool
		switch p.behavior {
		case "Removed":
			if !delimiter {
				yield(text[start:end])
			}
			return
		case "MergedWithPrevious":
			join = delimiter && !previousDelimiter
		case "MergedWithNext":
			join = !delimiter && previousDelimiter
		case "Contiguous":
			join = delimiter == previousDelimiter
		default:
			yield(text[start:end])
			return
		}
		if pending < 0 {
			pending = start
		} else if !join {
			yield(text[pending:start])
			pending = start
		}
		previousDelimiter = delimiter
	}
	offset := 0
	for start, end := range p.matches(text) {
		if start > offset {
			emit(offset, start, p.invert)
		}
		emit(start, end, !p.invert)
		offset = end
	}
	if offset < len(text) {
		emit(offset, len(text), p.invert)
	}
	if pending >= 0 {
		yield(text[pending:])
	}
}
