package tokenizer

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// Scanning the alternatives in priority order avoids a regexp search and
// capture allocation per piece. Isolated splits also emit unmatched spans.
type wordPattern int

const (
	gpt2Words wordPattern = iota + 1
	llamaWords
	qwenWords
	qwenMarkWords
	tekkenWords
	tekkenSingleNumberWords
	numberTriples
	cjkRuns
	deepSeekWords
	o200kWords
	o200kIsolatedWords
)

// Words end where an uppercase letter follows a lowercase one.
func (p wordPattern) splitsCase() bool {
	return p == tekkenWords || p == tekkenSingleNumberWords || p.joinsContractions()
}

// A contraction extends the word before it instead of standing alone.
func (p wordPattern) joinsContractions() bool {
	return p == o200kWords || p == o200kIsolatedWords
}

// Punctuation can end with slashes as well as newlines.
func (p wordPattern) slashSuffix() bool {
	return p == tekkenWords || p == tekkenSingleNumberWords || p == o200kWords
}

// Earlier stages isolate numbers and CJK before the word pattern runs.
func (p wordPattern) isolated() bool {
	return p == deepSeekWords || p == o200kIsolatedWords
}

// Digits group in threes from the left.
func (p wordPattern) leftTriples() bool {
	return p == llamaWords || p == o200kWords || p.isolated()
}

const (
	contractions       = "'s|'t|'re|'ve|'m|'ll|'d"
	foldedContractions = "(?i:" + contractions + ")"

	tekkenPrefix  = `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|`
	tekkenSuffix  = `| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	tekkenNumbers = `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}`
	tekkenPattern = tekkenPrefix + tekkenNumbers + tekkenSuffix

	o200kPrefix = `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+` + foldedContractions + `?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*` + foldedContractions + `?`

	// DeepSeek's published pattern contains literal CR and LF characters.
	deepSeekPattern = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
)

var contractionPrefixes = strings.Split(contractions, "|")

var wordPatterns = map[string]wordPattern{
	`\p{N}{1,3}`:                               numberTriples,
	"[一-龥\u3040-\u309f\u30a0-\u30ff]+":         cjkRuns,
	deepSeekPattern:                            deepSeekWords,
	tekkenPattern:                              tekkenWords,
	tekkenPrefix + `\p{N}` + tekkenSuffix:      tekkenSingleNumberWords,
	defaultBPEPattern:                          gpt2Words,
	o200kPrefix + `|\p{N}{1,3}` + tekkenSuffix: o200kWords,
	o200kPrefix + `| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`:                                                      o200kIsolatedWords,
	foldedContractions + `|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`:        llamaWords,
	foldedContractions + `|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`:             qwenWords,
	foldedContractions + `|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`: qwenMarkWords,
}

type wordClass uint8

const (
	letter wordClass = iota
	number
	space
	symbol
	unmatched
)

// Classify ASCII once for the common word patterns. DeepSeek also
// distinguishes punctuation from unmatched control bytes.
var asciiWordClasses = func() (table [utf8.RuneSelf]wordClass) {
	for i := range table {
		table[i] = gpt2Words.unicodeClass(rune(i))
	}
	return table
}()

func (p wordPattern) class(r rune) wordClass {
	if r < utf8.RuneSelf {
		return asciiWordClasses[r]
	}
	return p.unicodeClass(r)
}

func (p wordPattern) unicodeClass(r rune) wordClass {
	flags := properties(r)
	switch {
	case flags&isLetter != 0 || p == qwenMarkWords && flags&isMark != 0:
		return letter
	case flags&isNumber != 0:
		return number
	case flags&isSpace != 0:
		return space
	default:
		return symbol
	}
}

// Tekken's first two alternatives match upper* lower+ or upper+ lower*.
// Uncased letters and combining marks belong to both sets. The first
// alternative wins even when it leaves trailing capitals for the next word.
func tekkenWordLen(s string) int {
	end, lastLower := 0, 0
	lowercase := false
	for i, r := range s {
		flags := properties(r)
		if flags&(isLetter|isMark) == 0 {
			break
		}
		upper := flags&isUpper != 0
		if upper && lowercase {
			break
		}
		end = i + utf8.RuneLen(r)
		if !upper {
			lastLower = end
			lowercase = lowercase || flags&isLower != 0
		}
	}
	if lastLower > 0 {
		return lastLower
	}
	return end
}

// One rune other than a letter, number or newline can precede a word.
func (p wordPattern) casedWord(s string, r rune, size int) int {
	start := 0
	if properties(r)&(isLetter|isMark) == 0 {
		start = size
	}
	n := tekkenWordLen(s[start:])
	if n == 0 {
		return 0
	}
	n += start
	if p.joinsContractions() {
		n += p.contractionLen(s[n:])
	}
	return n
}

func (p wordPattern) split(text string, yield func(string)) {
	switch p {
	case numberTriples, cjkRuns:
		p.splitRuns(text, yield)
		return
	case deepSeekWords, o200kIsolatedWords:
		p.splitIsolated(text, yield)
		return
	}
	for len(text) > 0 {
		n := p.next(text)
		piece := text[:n]
		text = text[n:]
		// Scan a number once, then group it from the right. Looking ahead
		// for the end of the run at every triple would be quadratic.
		if p == tekkenWords && n > 3 {
			if r, _ := utf8.DecodeRuneInString(piece); properties(r)&isNumber != 0 {
				for start, end := range numberGroups(piece) {
					yield(piece[start:end])
				}
				continue
			}
		}
		yield(piece)
	}
}

func (p wordPattern) contractionLen(s string) int {
	if s == "" || s[0] != '\'' {
		return 0
	}
	// Contractions have one or two letters. Compare whole runes since
	// case folding can match letters with different UTF-8 widths.
	_, first := utf8.DecodeRuneInString(s[1:])
	_, second := utf8.DecodeRuneInString(s[1+first:])
	for _, prefix := range contractionPrefixes {
		end := 1 + first
		if len(prefix) == 3 {
			end += second
		}
		if s[:end] == prefix || p != gpt2Words && strings.EqualFold(s[:end], prefix) {
			return end
		}
	}
	return 0
}

func (p wordPattern) next(s string) int {
	splitsCase := p.splitsCase()
	if !splitsCase {
		if n := p.contractionLen(s); n > 0 {
			return n
		}
	}

	r, end := rune(s[0]), 1
	if r >= utf8.RuneSelf {
		r, end = utf8.DecodeRuneInString(s)
	}
	kind := p.class(r)
	if splitsCase && kind != number && r != '\r' && r != '\n' {
		if n := p.casedWord(s, r, end); n > 0 {
			return n
		}
	}
	// A space can prefix punctuation or a word. Llama and Qwen also
	// accept one non-number, non-newline prefix before a word.
	if end < len(s) && (r == ' ' || p != gpt2Words && r != '\r' && r != '\n' && kind != letter && kind != number) {
		next, width := utf8.DecodeRuneInString(s[end:])
		k := p.class(next)
		if k == letter || r == ' ' && (k == symbol || p == gpt2Words && k == number) {
			kind = k
			end += width
		}
	}

	if kind == space {
		return whitespaceLen(s, p != gpt2Words)
	}

	limit := len(s)
	if kind == number && p != gpt2Words && p != tekkenWords {
		if !p.leftTriples() {
			return end
		}
		limit = 3
	}
	start, count := end, 1
	end = len(s)
	for i, next := range s[start:] {
		if count == limit || p.class(next) != kind {
			end = start + i
			break
		}
		count++
	}
	if kind == symbol && p != gpt2Words {
		for end < len(s) && (s[end] == '\r' || s[end] == '\n' || p.slashSuffix() && s[end] == '/') {
			end++
		}
	}
	return end
}

// Prefer all whitespace through the last newline. Otherwise the trailing
// lookahead gives back one rune before non-whitespace.
func whitespaceLen(s string, groupNewlines bool) int {
	lastNewline, last := 0, 0
	for i, r := range s {
		if !unicode.IsSpace(r) {
			if lastNewline != 0 {
				return lastNewline
			}
			if last != 0 {
				return last
			}
			return i
		}
		last = i
		if groupNewlines && (r == '\r' || r == '\n') {
			lastNewline = i + 1
		}
	}
	if lastNewline != 0 {
		return lastNewline
	}
	return len(s)
}

// Isolate left-aligned triples of numbers or whole runs of Han and kana.
// The ranges are the publisher's exact character class, not all CJK scripts.
func (p wordPattern) splitRuns(s string, yield func(string)) {
	start, count := 0, 0
	for i, r := range s {
		var match bool
		if p == numberTriples {
			match = properties(r)&isNumber != 0
		} else {
			match = '一' <= r && r <= '龥' || '\u3040' <= r && r <= '\u30ff'
		}
		if match != (count > 0) || p == numberTriples && count == 3 {
			if i > start {
				yield(s[start:i])
			}
			start, count = i, 0
		}
		if match {
			count++
		}
	}
	if start < len(s) {
		yield(s[start:])
	}
}

func deepSeekClass(r rune) wordClass {
	if r < utf8.RuneSelf {
		k := asciiWordClasses[r]
		if k == number || k == symbol && (r < '!' || r == 0x7f) {
			return unmatched
		}
		return k
	}
	flags := properties(r)
	switch {
	case flags&(isLetter|isMark) != 0:
		return letter
	case flags&isPunctuationOrSymbol != 0:
		return symbol
	case flags&isSpace != 0:
		return space
	default:
		return unmatched
	}
}

func (p wordPattern) splitIsolated(s string, yield func(string)) {
	// Consecutive unmatched runes, such as an isolated triple of digits,
	// form one piece up to the start of the next match.
	start := 0
	for i := 0; i < len(s); {
		n := p.isolatedMatch(s[i:])
		if n == 0 {
			_, size := utf8.DecodeRuneInString(s[i:])
			i += size
			continue
		}
		if start < i {
			yield(s[start:i])
		}
		yield(s[i : i+n])
		i += n
		start = i
	}
	if start < len(s) {
		yield(s[start:])
	}
}

func (p wordPattern) isolatedMatch(s string) int {
	r, size := utf8.DecodeRuneInString(s)
	kind := deepSeekClass(r)
	if p == o200kIsolatedWords {
		if r != '\r' && r != '\n' && properties(r)&isNumber == 0 {
			if n := p.casedWord(s, r, size); n > 0 {
				return n
			}
		}
		if r == ' ' && size < len(s) {
			if next, _ := utf8.DecodeRuneInString(s[size:]); deepSeekClass(next) == symbol {
				kind = symbol
			}
		}
		return isolatedRun(s, kind, size)
	}
	// ASCII punctuation followed by ASCII letters takes priority over a
	// general punctuation run. Stop before any non-ASCII letter.
	if kind == symbol && r < utf8.RuneSelf {
		end := 1
		for end < len(s) && s[end] < utf8.RuneSelf && asciiWordClasses[s[end]] == letter {
			end++
		}
		if end > 1 {
			return end
		}
	}
	if (kind == space || kind == unmatched) && r != '\r' && r != '\n' && size < len(s) {
		next, _ := utf8.DecodeRuneInString(s[size:])
		if k := deepSeekClass(next); k == letter || r == ' ' && k == symbol {
			kind = k
		}
	}
	return isolatedRun(s, kind, size)
}

func isolatedRun(s string, kind wordClass, size int) int {
	switch kind {
	case unmatched:
		return 0
	case space:
		return whitespaceLen(s, true)
	}

	end := len(s)
	for i, next := range s[size:] {
		if deepSeekClass(next) != kind {
			end = size + i
			break
		}
	}
	if kind == symbol {
		for end < len(s) && (s[end] == '\r' || s[end] == '\n') {
			end++
		}
	}
	return end
}
