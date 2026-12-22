package tokenizer

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"
)

const rightAlignedDigitsPretokenizer = `{
  "type": "Sequence",
  "pretokenizers": [
    {"type":"Split","pattern":{"Regex":"\\d{1,3}(?=(?:\\d{3})*\\b)"},"behavior":"Isolated","invert":false},
    {"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
    {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
  ]
}`

const tekkenPretokenizer = `{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated"}`

const mergedNewlinesPretokenizer = `{
  "type": "Sequence",
  "pretokenizers": [
    {"type":"Split","pattern":{"Regex":"(?:\\r?\\n)+(?!\\r?\\n)"},"behavior":"MergedWithNext","invert":false},
    {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
    {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
  ]
}`

// Split expectations were checked with Hugging Face tokenizers 0.22.2.
func TestPretokenizerSplits(t *testing.T) {
	for _, tc := range []struct {
		name, pretokenizer, text string
		want                     []string
	}{
		{"whitespace suffix", `{"type":"Split","pattern":{"Regex":"\\s+(?!\\S)|\\s+"},"behavior":"Isolated"}`, "  x", []string{" ", " ", "x"}},
		{"alternative after literal backslash", `{"type":"Split","pattern":{"Regex":"a\\\\|\\s+(?!\\S)|\\s+"},"behavior":"Isolated"}`, `a\  x`, []string{`a\`, " ", " ", "x"}},
		{"punctuation optional space", `{"type":"Split","pattern":{"Regex":" ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s+(?!\\S)|\\s+"}}`, "    }\n", []string{"   ", " }\n"}},
		{"punctuation without optional space", `{"type":"Split","pattern":{"Regex":"[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s+(?!\\S)|\\s+"}}`, "    }\n", []string{"   ", " ", "}\n"}},
		{"delimiter Isolated", `{"type":"Split","pattern":{"String":" "},"behavior":"Isolated","invert":false}`, "  a  b  ", []string{" ", " ", "a", " ", " ", "b", " ", " "}},
		{"delimiter Removed", `{"type":"Split","pattern":{"String":" "},"behavior":"Removed","invert":false}`, "  a  b  ", []string{"a", "b"}},
		{"delimiter MergedWithPrevious", `{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false}`, "  a  b  ", []string{" ", " ", "a ", " ", "b ", " "}},
		{"delimiter MergedWithNext", `{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithNext","invert":false}`, "  a  b  ", []string{" ", " a", " ", " b", " ", " "}},
		{"delimiter Contiguous", `{"type":"Split","pattern":{"String":" "},"behavior":"Contiguous","invert":false}`, "  a  b  ", []string{"  ", "a", "  ", "b", "  "}},
		{"inverted contiguous", `{"type":"Split","pattern":{"String":" "},"behavior":"Contiguous","invert":true}`, "  a  b  ", []string{"  ", "a", "  ", "b", "  "}},
		{"inverted words", `{"type":"Split","pattern":{"Regex":"\\w+"},"behavior":"Removed","invert":true}`, "abc ! def", []string{"abc", "def"}},
		{"Unicode \\s+", `{"type":"Split","pattern":{"Regex":"\\s+"},"behavior":"Isolated","invert":false}`, "a\u0085\u0085١٢३́ b", []string{"a", "\u0085\u0085", "١٢३́", " ", "b"}},
		{"Unicode [^\\s]+", `{"type":"Split","pattern":{"Regex":"[^\\s]+"},"behavior":"Isolated","invert":false}`, "a\u0085\u0085١٢३́ b", []string{"a", "\u0085\u0085", "١٢३́", " ", "b"}},
		{"Unicode \\S+", `{"type":"Split","pattern":{"Regex":"\\S+"},"behavior":"Isolated","invert":false}`, "a\u0085\u0085١٢३́ b", []string{"a", "\u0085\u0085", "١٢३́", " ", "b"}},
		{"Unicode \\d+", `{"type":"Split","pattern":{"Regex":"\\d+"},"behavior":"Isolated","invert":false}`, "a\u0085\u0085١٢३́ b", []string{"a\u0085\u0085", "١٢३", "́ b"}},
		{"Unicode \\w+", `{"type":"Split","pattern":{"Regex":"\\w+"},"behavior":"Isolated","invert":false}`, "a\u0085\u0085١٢३́ b", []string{"a", "\u0085\u0085", "١٢३́", " ", "b"}},
		{"right aligned digits", rightAlignedDigitsPretokenizer, "1234567", []string{"1", "234", "567"}},
		{"Tekken numbers before words", tekkenPretokenizer, "1234567ABC1234😀", []string{"1", "234", "567", "ABC", "1", "234", "😀"}},
		{"Tekken Unicode numbers", tekkenPretokenizer, "x12Ⅲ٤５a_123456", []string{"x", "12", "Ⅲ٤５", "a", "_", "123", "456"}},
		{"Tekken Garay digit", tekkenPretokenizer, "1234\U00010d40", []string{"12", "34\U00010d40"}},
		{"Tekken case and mark", tekkenPretokenizer, "a\u1c89\u1c8a\u0897b", []string{"a", "\u1c89\u1c8a\u0897b"}},
		{"Unicode decimal group", rightAlignedDigitsPretokenizer, "1234\U00010d40", []string{"12", "34\U00010d40"}},
		{"Unicode word boundary", rightAlignedDigitsPretokenizer, "1234\u1c89", []string{"123", "4", "\u1c89"}},
		{"negated Unicode property", `{"type":"Split","pattern":{"Regex":"[\\P{L}_]+"},"behavior":"Isolated"}`, "a\u1c89_!\u1c8a", []string{"a\u1c89", "_!", "\u1c8a"}},
		{"Unicode mark category", `{"type":"Split","pattern":{"Regex":"\\p{Mn}+"},"behavior":"Isolated"}`, "\u0301\U0001171e\u0897", []string{"\u0301", "\U0001171e", "\u0897"}},
		{"Tekken whitespace", tekkenPretokenizer, "    hello1234x\n\n99", []string{"   ", " hello", "1", "234", "x", "\n\n", "99"}},
		{"Tekken case transitions", tekkenPretokenizer, "HTTPServerFooBarAPI 漢ABC", []string{"HTTPServer", "Foo", "Bar", "API", " 漢", "ABC"}},
		{"Tekken marks and title case", tekkenPretokenizer, "a\u0301A\u0301B ÜǲŽa US中ZZ", []string{"a\u0301", "A\u0301", "B", " ÜǲŽa", " US中", "ZZ"}},
		{"Tekken slash suffix", tekkenPretokenizer, "'reAB?\r\n//hello", []string{"'re", "AB", "?\r\n//", "hello"}},
		{"digit stage whitespace", rightAlignedDigitsPretokenizer, "  1234", []string{"  ", "1", "234"}},
		{"digit word suffix", rightAlignedDigitsPretokenizer, "1234a", []string{"123", "4", "a"}},
		{"digits before enclosed letter", rightAlignedDigitsPretokenizer, "1234🅱️", []string{"123", "4", "🅱️"}},
		{"digits before circled number", rightAlignedDigitsPretokenizer, "1234①", []string{"1", "234", "①"}},
		{"digits before Latin-1 fraction", rightAlignedDigitsPretokenizer, "1234½", []string{"123", "4½"}},
		{"digits combining mark", rightAlignedDigitsPretokenizer, "1234́", []string{"123", "4", "́"}},
		{"Unicode digits", rightAlignedDigitsPretokenizer, "١٢٣٤", []string{"١", "٢٣٤"}},
		{"digit joiner", rightAlignedDigitsPretokenizer, "1234\u200d", []string{"1", "234", "\u200d"}},
		{"newline stage 'a\\n\\nb'", mergedNewlinesPretokenizer, "a\n\nb", []string{"a", "\n\n", "b"}},
		{"newline stage 'a\\r\\n\\r\\n'", mergedNewlinesPretokenizer, "a\r\n\r\n", []string{"a", "\r\n\r\n"}},
		{"newline stage 'a\\n\\n 1'", mergedNewlinesPretokenizer, "a\n\n 1", []string{"a", "\n\n", " ", "1"}},
		{"ByteLevel regex False prefix False", `{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}`, "hello world", []string{"hello world"}},
		{"ByteLevel regex True prefix False", `{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":true}`, "hello world", []string{"hello", " world"}},
		{"ByteLevel regex False prefix True", `{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":false}`, "hello world", []string{" hello world"}},
		{"ByteLevel regex True prefix True", `{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true}`, "hello world", []string{" hello", " world"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data := []byte(`{"model":{"type":"BPE","vocab":{},"merges":[]},"pre_tokenizer":` + tc.pretokenizer + `}`)
			tok, err := LoadFromBytes(data)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			tok.forEachPartChunk(tc.text, func(c encodeChunk) { got = append(got, c.text) })
			if !slices.Equal(got, tc.want) {
				t.Fatalf("chunks for %q = %q, want %q", tc.text, got, tc.want)
			}
		})
	}
}

func TestTekkenNumberAlternative(t *testing.T) {
	pt, err := compileSplit(`([a-z]+)|`+tekkenNumbers, "Isolated", false)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	pt.split("word1234567abc", func(s string) { got = append(got, s) })
	if want := []string{"word", "1", "234", "567", "abc"}; !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestUnsupportedPretokenizerStage(t *testing.T) {
	for _, pattern := range []string{`x(?=y)`, `(?i:ss)`, `(?mi:ss)`, `(?m:.)`, `[[:space:]]+`, `[a-z&&[^aeiou]]+`, `[a&&b]+`, `^x`, `\b`, `a\|\s+(?!\S)|\s+`, `a\\\|\s+(?!\S)|\s+`, tekkenNumbers + "x"} {
		t.Run(pattern, func(t *testing.T) {
			quoted, err := json.Marshal(pattern)
			if err != nil {
				t.Fatal(err)
			}
			data := `{"model":{"type":"BPE","vocab":{},"merges":[]},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":` + string(quoted) + `},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":".+"},"behavior":"Isolated","invert":false}]}}`
			if _, err := LoadFromBytes([]byte(data)); err == nil {
				t.Fatal("unsupported stage must not be skipped in favor of the later Split")
			}
		})
	}
}

func FuzzPretokenizer(f *testing.F) {
	for _, pretokenizer := range []string{
		`{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}`,
		`{"type":"Sequence","pretokenizers":[
  {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
]}`,
		`{"type":"Sequence","pretokenizers":[
  {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}
]}`,
		`{"type":"Sequence","pretokenizers":[
  {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
]}`,
		`{"type":"Sequence","pretokenizers":[
  {"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
]}`,
		`{"type":"Sequence","pretokenizers":[
  {"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
]}`,
		rightAlignedDigitsPretokenizer,
		tekkenPretokenizer,
		mergedNewlinesPretokenizer,
	} {
		for _, text := range []string{"", "  1234\n\nword", "हिन्दी  \u0085!"} {
			f.Add([]byte(pretokenizer), text)
		}
	}
	f.Fuzz(func(t *testing.T, data []byte, text string) {
		stages, err := loadPretokenizers(data)
		if err != nil {
			return
		}
		preservesText := true
		for _, stage := range stages {
			if stage.behavior == "Removed" || stage.prefixSpace {
				preservesText = false
			}
		}
		tok := Tokenizer{pretokenizer: stages}
		var joined strings.Builder
		tok.forEachPartChunk(text, func(c encodeChunk) { joined.WriteString(c.text) })
		if preservesText && joined.String() != text {
			t.Fatalf("split input %q became %q", text, joined.String())
		}
	})
}

// Moving one byte across a boundary can change token IDs while leaving
// the decoded output unchanged. Compare each split with the regex directly.
func FuzzWordPatterns(f *testing.F) {
	for _, text := range []string{
		"", "We're I'LL I'm can't 'ſa", "Hello  世界!\r\n\t 1234567",
		" Á \u0301x नमस्ते ١٢٣٤³", "a\u0085\u00a0\t \r  \n \t b\n  ",
		"x\xff\xc0a\x00é", "x :)\n\n.foo/\r\n123\tXYZ",
		"⚠️FOOBar1234567890 a\u0301A\u0301B ÜǲŽa US中ZZ", "HTTPServer\r\n//中文abcⅢ١٢٣٤５",
		"!ABCé +12½Ⅳ中\u3040\u30ff龥龦\x00\x00A\r\n", "\xb6A",
		"1234\U00010d40 a \u1b4e 1234\u1c89 a\u1c89\u1c8a a\u0897b",
	} {
		f.Add(text)
	}
	type check struct {
		pattern         string
		fast, reference pretokenizer
	}
	var checks []check
	for pattern := range wordPatterns {
		fast, err := compileSplit(pattern, "Isolated", false)
		if err != nil {
			f.Fatal(err)
		}
		reference, err := compileRegexSplit(pattern, "Isolated", false)
		if err != nil {
			f.Fatal(err)
		}
		checks = append(checks, check{pattern, fast, reference})
	}
	f.Fuzz(func(t *testing.T, text string) {
		for _, c := range checks {
			var got, want []string
			c.fast.split(text, func(s string) { got = append(got, s) })
			c.reference.split(text, func(s string) { want = append(want, s) })
			if !slices.Equal(got, want) {
				t.Errorf("%q split %q into %q, want %q", c.pattern, text, got, want)
			}
		}
	})
}
