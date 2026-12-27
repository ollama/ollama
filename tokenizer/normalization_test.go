package tokenizer

import (
	"runtime"
	"slices"
	"strings"
	"testing"

	"golang.org/x/text/unicode/norm"
)

func TestLongNFCSequences(t *testing.T) {
	tok := &Tokenizer{}
	tok.loadNormalizer(normalizerJSON{Type: "NFC"})
	acute := strings.Repeat("\u0301", 31)
	for _, tc := range []struct{ name, input, want string }{
		{"compose", "a" + acute, "á" + strings.Repeat("\u0301", 30)},
		{"decompose", strings.Repeat("\u0344", 60), strings.Repeat("\u0308\u0301", 60)},
		{"reorder", "a" + strings.Repeat("\u0315\u0300", 20), "à" + strings.Repeat("\u0300", 19) + strings.Repeat("\u0315", 20)},
		{"compose past boundary", "a" + strings.Repeat("\u0316", 31) + "\u0301", "á" + strings.Repeat("\u0316", 31)},
		{"literal joiner", "e\u0301\u034f" + acute + "각", "é\u034f" + acute + "각"},
		{"multiple runs", acute + "x" + acute, acute + "x" + acute},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tok.normalize(tc.input); got != tc.want {
				t.Errorf("normalized text = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestNFCStable(t *testing.T) {
	for r := range rune(0x20000) {
		if r >= 0xd800 && r < 0xe000 || !nfcStable(r) && !nfcBytes[string(r)[0]] {
			continue
		}
		if s := string(r); !norm.NFC.PropertiesString(s).BoundaryBefore() || norm.NFC.String(s) != s {
			t.Fatalf("NFC can change %U", r)
		}
	}
}

func TestNFCBlocks(t *testing.T) {
	// Move text that composes, or that looks like it, across a whole block.
	for _, s := range []string{"é", "e\u0301", "ê\u0301", "\u0301", "\u212b", "\u1112\u1161\u11ab", "\uac00\u11a8", "か\u3099", "ห\u0e49", "\u05d1\u05bc\u05b0", "\u05d1\u05b0\u05bc", "❤\ufe0f", "\xff\u0301"} {
		for i := range 130 {
			text := strings.Repeat("a", i) + s + strings.Repeat("中 b", 40) + s
			want := norm.NFC.String(text)
			if got := normalizeNFC(text); got != want {
				t.Fatalf("normalizeNFC(%q) = %q, want %q", text, got, want)
			}
			if isNFC(text) != (want == text) {
				t.Fatalf("isNFC(%q) = %t", text, !(want == text))
			}
		}
	}
}

func TestNormalizerOrder(t *testing.T) {
	tok := loadTestTokenizer(t, []byte(`{
		"model":{"type":"BPE","vocab":{"a":0},"merges":[]},
		"normalizer":{"type":"Sequence","normalizers":[
			{"type":"Prepend","prepend":"e"},
			{"type":"Sequence","normalizers":[{"type":"NFC"},{"type":"Prepend","prepend":"X"}]}
		]}
	}`))
	// NFC composes the first prefix with the input before the second prefix.
	if got := tok.normalize("\u0301"); got != "Xé" {
		t.Errorf("normalized %q, want Xé", got)
	}

	// Replace applies to the input space, but the later prefix stays literal.
	tok = loadTestTokenizer(t, []byte(`{
		"model":{"type":"BPE","vocab":{" ":0,"▁":1,"a":2},"merges":[]},
		"normalizer":{"type":"Sequence","normalizers":[
			{"type":"Replace","pattern":{"String":" "},"content":"▁"},
			{"type":"Prepend","prepend":" "}
		]},
		"decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "}]}
	}`))
	if got, want := tok.Encode(" a", false), []int32{0, 1, 2}; !slices.Equal(got, want) {
		t.Errorf("Encode = %v, want %v", got, want)
	}
}

func TestPrependParallel(t *testing.T) {
	tok := loadTestTokenizer(t, []byte(`{
		"model":{"type":"BPE","vocab":{"a":0,"▁":1,"▁a":2},"merges":["▁ a"]},
		"normalizer":{"type":"Sequence","normalizers":[
			{"type":"Prepend","prepend":"▁"},
			{"type":"Replace","pattern":{"String":" "},"content":"▁"}
		]},
		"decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "}]}
	}`))
	// Each worker starts at a space. Only the first span needs a prefix.
	text := strings.Repeat("a ", encodeParallelMinInputBytes)
	prev := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(prev)
	want := tok.Encode(text, false)
	runtime.GOMAXPROCS(4)
	if got := tok.Encode(text, false); !slices.Equal(got, want) {
		t.Fatalf("parallel encoding changed token IDs: got %d tokens, want %d", len(got), len(want))
	}
}

func TestAddedTokenNormalization(t *testing.T) {
	const mixed = "  ▁▁  "
	const repeats = encodeParallelMinInputBytes/len(mixed) + 1
	type normalizationCase struct {
		name, input string
		want        []int32
	}
	for _, fixture := range []struct {
		name      string
		tokenizer string
		cases     []normalizationCase
	}{
		{
			name: "nfc_special_token",
			tokenizer: `{
		"model":{"type":"BPE","vocab":{"Ã":0,"©":1,"Ã©":2,"[é]":3},"merges":["Ã ©"]},
		"normalizer":{"type":"NFC"},
		"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
		"added_tokens":[{"id":3,"content":"[é]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]
	}`,
			cases: []normalizationCase{
				{name: "composed text", input: "é[e\u0301]", want: []int32{2, 3}},
				{name: "decomposed text", input: "e\u0301[e\u0301]", want: []int32{2, 3}},
			},
		},
		{
			name: "added_nfc_false",
			tokenizer: `{
  "version": "1.0", "truncation": null, "padding": null,
  "added_tokens": [
    {"id": 3, "content": "éé", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
  ],
  "normalizer": {"type": "NFC"},
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
  "post_processor": null, "decoder": null,
  "model": {
    "type": "BPE", "dropout": null, "unk_token": null,
    "continuing_subword_prefix": null, "end_of_word_suffix": null,
    "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
    "vocab": {"Ã": 0, "©": 1, "Ã©": 2, "éé": 3, "a": 4},
    "merges": [["Ã", "©"]]
  }
}`,
			cases: []normalizationCase{
				{name: "composed", input: "éé", want: []int32{3}},
				{name: "decomposed", input: "e\u0301e\u0301", want: []int32{2, 2}},
				{name: "prefix", input: "aéé", want: []int32{4, 2, 2}},
				{name: "suffix", input: "ééa", want: []int32{2, 2, 4}},
				{name: "interior", input: "aééa", want: []int32{4, 2, 2, 4}},
				{name: "repeated", input: "éééé", want: []int32{2, 2, 2, 2}},
				{name: "literal interior", input: "aééa", want: []int32{4, 3, 4}},
				{name: "mixed literal and normalized", input: "ééaéé", want: []int32{3, 4, 2, 2}},
			},
		},
		{
			name: "added_nfc_true",
			tokenizer: `{
  "version": "1.0", "truncation": null, "padding": null,
  "added_tokens": [
    {"id": 3, "content": "éé", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false}
  ],
  "normalizer": {"type": "NFC"},
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
  "post_processor": null, "decoder": null,
  "model": {
    "type": "BPE", "dropout": null, "unk_token": null,
    "continuing_subword_prefix": null, "end_of_word_suffix": null,
    "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
    "vocab": {"Ã": 0, "©": 1, "Ã©": 2, "éé": 3, "a": 4},
    "merges": [["Ã", "©"]]
  }
}`,
			cases: []normalizationCase{
				{name: "composed", input: "éé", want: []int32{3}},
				{name: "decomposed", input: "e\u0301e\u0301", want: []int32{3}},
				{name: "prefix", input: "aéé", want: []int32{4, 3}},
				{name: "suffix", input: "ééa", want: []int32{3, 4}},
				{name: "interior", input: "aééa", want: []int32{4, 3, 4}},
				{name: "repeated", input: "éééé", want: []int32{3, 3}},
				{name: "literal interior", input: "aééa", want: []int32{4, 3, 4}},
				{name: "mixed literal and normalized", input: "ééaéé", want: []int32{3, 4, 3}},
			},
		},
		{
			name: "normalized_spelling_and_raw_precedence",
			tokenizer: `{
  "normalizer": {"type": "NFC"},
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
  "model": {"type": "BPE", "vocab": {"a": 0, "Ã": 1, "©": 2, "Ã©": 3, "éé": 4, "é": 5, "e": 6}, "merges": [["Ã", "©"]]},
  "added_tokens": [
    {"id": 4, "content": "éé", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false},
    {"id": 5, "content": "é", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 6, "content": "e", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false}
  ]
}`,
			cases: []normalizationCase{
				{name: "normalized spelling", input: "ae\u0301e\u0301a", want: []int32{0, 4, 0}},
				{name: "raw tokens win", input: "éé", want: []int32{5, 5}},
				{name: "raw token separates normalized matches", input: "e\u0301ée\u0301", want: []int32{3, 5, 3}},
				{name: "normalize before matching", input: "e\u0301", want: []int32{3}},
				{name: "unchanged normalized token", input: "aea", want: []int32{0, 6, 0}},
			},
		},
		{
			name: "normalized_collision",
			tokenizer: `{
  "normalizer": {"type": "NFC"},
  "model": {"type": "BPE", "vocab": {"é": 0, "é": 1}, "merges": []},
  "added_tokens": [
    {"id": 0, "content": "é", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false},
    {"id": 1, "content": "é", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": true}
  ]
}`,
			cases: []normalizationCase{
				{name: "composed", input: "é", want: []int32{1}},
				{name: "decomposed", input: "e\u0301", want: []int32{1}},
			},
		},
		{
			name: "added_metaspace_replace_false",
			tokenizer: `{
  "version": "1.0", "truncation": null, "padding": null,
  "added_tokens": [
    {"id": 1, "content": "▁▁", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
    {"id": 3, "content": "▁a", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
  ],
  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
  "post_processor": null, "decoder": null,
  "model": {
    "type": "BPE", "dropout": null, "unk_token": null,
    "continuing_subword_prefix": null, "end_of_word_suffix": null,
    "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
    "vocab": {"▁": 0, "▁▁": 1, "a": 2, "▁a": 3}, "merges": []
  }
}`,
			cases: []normalizationCase{
				{name: "spaces", input: "  ", want: []int32{0, 0}},
				{name: "space word", input: " a", want: []int32{0, 2}},
				{name: "prefix only", input: "a", want: []int32{0, 2}},
				{name: "literal token", input: "▁a", want: []int32{3}},
				{name: "mixed", input: mixed, want: []int32{0, 0, 1, 0, 0}},
				{name: "large mixed", input: strings.Repeat(mixed, repeats), want: slices.Repeat([]int32{0, 0, 1, 0, 0}, repeats)},
			},
		},
		{
			name: "added_metaspace_replace_true",
			tokenizer: `{
  "version": "1.0", "truncation": null, "padding": null,
  "added_tokens": [
    {"id": 1, "content": "▁▁", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false},
    {"id": 3, "content": "▁a", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false}
  ],
  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
  "post_processor": null, "decoder": null,
  "model": {
    "type": "BPE", "dropout": null, "unk_token": null,
    "continuing_subword_prefix": null, "end_of_word_suffix": null,
    "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
    "vocab": {"▁": 0, "▁▁": 1, "a": 2, "▁a": 3}, "merges": []
  }
}`,
			cases: []normalizationCase{
				{name: "spaces", input: "  ", want: []int32{1}},
				{name: "space word", input: " a", want: []int32{3}},
				{name: "prefix only", input: "a", want: []int32{0, 2}},
				{name: "literal token", input: "▁a", want: []int32{3}},
				{name: "interior", input: "a  a", want: []int32{0, 2, 1, 0, 2}},
				{name: "adjacent", input: " a a", want: []int32{3, 3}},
				{name: "mixed", input: mixed, want: []int32{1, 1, 1}},
				{name: "large mixed", input: strings.Repeat(mixed, repeats), want: slices.Repeat([]int32{1, 1, 1}, repeats)},
			},
		},
		{
			name: "added_metaspace_first",
			tokenizer: `{
  "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": true},
  "model": {"type": "BPE", "vocab": {"▁": 0, "▁▁": 1, "a": 2}, "merges": []},
  "added_tokens": [{"id": 1, "content": "▁▁", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false}]
}`,
			cases: []normalizationCase{
				{name: "interior", input: "a  a", want: []int32{0, 2, 1, 2}},
				{name: "initial", input: "  a", want: []int32{1, 2}},
				{name: "suffix", input: "a  ", want: []int32{0, 2, 1}},
			},
		},
		{
			name: "added_metaspace_prefix_false",
			tokenizer: `{
  "version": "1.0", "truncation": null, "padding": null,
  "added_tokens": [
    {"id": 1, "content": "▁▁", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
    {"id": 3, "content": "▁a", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
  "post_processor": null, "decoder": null,
  "model": {
    "type": "BPE", "dropout": null, "unk_token": null,
    "continuing_subword_prefix": null, "end_of_word_suffix": null,
    "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
    "vocab": {"▁": 0, "▁▁": 1, "a": 2, "▁a": 3}, "merges": []
  }
}`,
			cases: []normalizationCase{
				{name: "spaces", input: "  ", want: []int32{0, 0}},
				{name: "space word", input: " a", want: []int32{0, 2}},
				{name: "prefix only", input: "a", want: []int32{0, 2}},
				{name: "literal token", input: "▁a", want: []int32{3}},
			},
		},
		{
			name: "added_metaspace_prefix_true",
			tokenizer: `{
  "version": "1.0", "truncation": null, "padding": null,
  "added_tokens": [
    {"id": 1, "content": "▁▁", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false},
    {"id": 3, "content": "▁a", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
  "post_processor": null, "decoder": null,
  "model": {
    "type": "BPE", "dropout": null, "unk_token": null,
    "continuing_subword_prefix": null, "end_of_word_suffix": null,
    "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
    "vocab": {"▁": 0, "▁▁": 1, "a": 2, "▁a": 3}, "merges": []
  }
}`,
			cases: []normalizationCase{
				{name: "spaces", input: "  ", want: []int32{0, 0}},
				{name: "space word", input: " a", want: []int32{0, 2}},
				{name: "prefix only", input: "a", want: []int32{0, 2}},
				{name: "literal token", input: "▁a", want: []int32{3}},
			},
		},
		{
			// Llama 2, TinyLlama and CodeLlama use this normalizer sequence.
			name: "sequence_prepend_replace",
			tokenizer: `{
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 9, "content": "[x]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false}
  ],
  "normalizer": {"type": "Sequence", "normalizers": [
    {"type": "Prepend", "prepend": "▁"},
    {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
  ]},
  "pre_tokenizer": null,
  "decoder": {"type": "Sequence", "decoders": [
    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
    {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}
  ]},
  "model": {
    "type": "BPE", "unk_token": "<unk>", "fuse_unk": true, "byte_fallback": true,
    "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "▁": 3, "a": 4, "b": 5, "▁a": 6, "▁b": 7, "▁▁": 8, "[x]": 9},
    "merges": ["▁ a", "▁ b", "▁ ▁"]
  }
}`,
			cases: []normalizationCase{
				{name: "empty", input: "", want: []int32{}},
				{name: "word", input: "a", want: []int32{6}},
				{name: "words", input: "a b", want: []int32{6, 7}},
				{name: "leading space", input: " a", want: []int32{3, 6}},
				{name: "leading spaces", input: "  a", want: []int32{8, 6}},
				{name: "after special token", input: "<s>a", want: []int32{1, 6}},
				{name: "around special token", input: "a<s>b", want: []int32{6, 1, 7}},
				{name: "before special token", input: "a</s>", want: []int32{6, 2}},
				{name: "normalized added token", input: "[x]", want: []int32{9}},
				{name: "normalized added token after word", input: "a [x]", want: []int32{6, 9}},
			},
		},
	} {
		t.Run(fixture.name, func(t *testing.T) {
			tok, err := LoadFromBytes([]byte(fixture.tokenizer))
			if err != nil {
				t.Fatal(err)
			}
			for _, tc := range fixture.cases {
				t.Run(tc.name, func(t *testing.T) {
					if got := tok.Encode(tc.input, false); !slices.Equal(got, tc.want) {
						t.Errorf("Encode(%q) = %v, want %v", tc.input, got, tc.want)
					}
				})
			}
		})
	}
}
