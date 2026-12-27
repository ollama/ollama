package tokenizer

import (
	"strings"
	"unicode/utf8"
)

// A wordPattern is a pretokenizer that the masks in blocks.go also implement.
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
	northWords  // o200kWords after a stage that groups digits
	lagunaWords // qwenWords after a stage that splits lines
)

// Words end where an uppercase letter follows a lowercase one.
func (p wordPattern) splitsCase() bool {
	return p == tekkenWords || p == tekkenSingleNumberWords || p.joinsContractions()
}

// A contraction extends the word before it instead of standing alone.
func (p wordPattern) joinsContractions() bool {
	return p == o200kWords || p == o200kIsolatedWords || p == northWords
}

func (p wordPattern) contractions() bool {
	return p == gpt2Words || p == llamaWords || p == qwenWords || p == qwenMarkWords || p == lagunaWords || p.joinsContractions()
}

// Combining marks are part of a word.
func (p wordPattern) joinsMarks() bool {
	return p != gpt2Words && p != llamaWords && p != qwenWords && p != lagunaWords
}

// Punctuation can end with slashes as well as newlines.
func (p wordPattern) slashSuffix() bool {
	return p == tekkenWords || p == tekkenSingleNumberWords || p == o200kWords || p == northWords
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

// contractionLen returns the length of a contraction at an apostrophe.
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

// The ranges are the publisher's exact character class, not all CJK scripts.
func isolatedCJK(r rune) bool { return '一' <= r && r <= '龥' || '\u3040' <= r && r <= '\u30ff' }
