package tokenizer

import (
	"slices"
	"strings"
	"testing"
)

func TestEncodeSegments(t *testing.T) {
	// <x> is special and <y> is an ordinary added token; message text must
	// spell either as text.
	tok, err := LoadFromBytes([]byte(`{"model":{"type":"BPE","ignore_merges":false,"vocab":{"a":0,"<":1,"x":2,">":3,"y":4,"b":5,"ab":6},"merges":["a b"]},"added_tokens":[{"id":7,"content":"<x>","special":true},{"id":8,"content":"<y>","special":false}]}`))
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name     string
		segments []Segment
		want     []int32
	}{
		{
			name:     "markup only",
			segments: []Segment{{Text: "<x>a<y>"}},
			want:     []int32{7, 0, 8},
		},
		{
			name:     "literal spellings",
			segments: []Segment{{Text: "<x>"}, {Text: "<x>b<y>", Literal: true}, {Text: "<y>"}},
			want:     []int32{7, 1, 2, 3, 5, 1, 4, 3, 8},
		},
		{
			// Literal text joins the markup text around it, so a merge
			// across the boundary still applies, as in Encode.
			name:     "text joins across segments",
			segments: []Segment{{Text: "<x>a"}, {Text: "b", Literal: true}, {Text: ""}, {Text: "<y>"}},
			want:     []int32{7, 6, 8},
		},
		{
			name:     "literal at the start",
			segments: []Segment{{Text: "<y>", Literal: true}, {Text: "<x>"}},
			want:     []int32{1, 4, 3, 7},
		},
		{
			name:     "given tokens",
			segments: []Segment{{Text: "<x>", Tokens: []int32{1, 2, 3}}, {Text: "a"}, {Text: "", Tokens: []int32{}}, {Text: "b<x>", Literal: true}},
			want:     []int32{1, 2, 3, 0, 5, 1, 2, 3},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tok.EncodeSegments(tc.segments, false); !slices.Equal(got, tc.want) {
				t.Errorf("EncodeSegments = %v, want %v", got, tc.want)
			}
		})
	}
	// BOS comes before given tokens.
	tok.vocab.BOS = 7
	if got, want := tok.EncodeSegments([]Segment{{Text: "x", Tokens: []int32{2}}}, true), []int32{7, 2}; !slices.Equal(got, want) {
		t.Errorf("with BOS: %v, want %v", got, want)
	}
}

// Segments whose literal text spells no added token encode as the joined
// prompt does, for every tokenizer flavour.
func TestEncodeSegmentsMatchesEncode(t *testing.T) {
	for name, src := range map[string]string{
		"prepend": `{
			"model":{"type":"BPE","vocab":{"a":0,"b":1,"▁":2,"▁a":3},"merges":["▁ a"]},
			"normalizer":{"type":"Sequence","normalizers":[
				{"type":"Prepend","prepend":"▁"},
				{"type":"Replace","pattern":{"String":" "},"content":"▁"}
			]},
			"decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "}]},
			"added_tokens":[{"id":4,"content":"<x>","special":true},{"id":5,"content":"[x]","normalized":true}]
		}`,
		"bpe":       `{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2,"Ġ":3,"Ġa":4},"merges":["a b","Ġ a"]},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"added_tokens":[{"id":5,"content":"<x>","special":true}]}`,
		"metaspace": `{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2,"▁":3,"▁a":4,"▁ab":5},"merges":["a b","▁ a","▁a b"]},"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false},"added_tokens":[{"id":6,"content":"<x>","special":true}]}`,
	} {
		t.Run(name, func(t *testing.T) {
			tok, err := LoadFromBytes([]byte(src))
			if err != nil {
				t.Fatal(err)
			}
			segments := []Segment{{Text: "a"}, {Text: "b a", Literal: true}, {Text: "<x>a"}, {Text: "b", Literal: true}, {Text: "<x>"}}
			var joined strings.Builder
			for _, s := range segments {
				joined.WriteString(s.Text)
			}
			for _, bos := range []bool{false, true} {
				want := tok.Encode(joined.String(), bos)
				if got := tok.EncodeSegments(segments, bos); !slices.Equal(got, want) {
					t.Errorf("addBOS=%v: EncodeSegments = %v, Encode = %v", bos, got, want)
				}
			}
		})
	}
}

func segmentOptionsTokenizer(t testing.TB) *Tokenizer {
	t.Helper()
	return loadTestTokenizer(t, []byte(`{
		"model":{"type":"BPE","vocab":{"a":0,"b":1,"Ġ":2},"merges":[]},
		"normalizer":{"type":"NFC"},
		"added_tokens":[
			{"id":3,"content":"ab","single_word":true},
			{"id":4,"content":"<x>","lstrip":true,"rstrip":true},
			{"id":5,"content":"[é]","normalized":true,"lstrip":true,"rstrip":true},
			{"id":6,"content":"ba","normalized":true,"single_word":true}
		]
	}`))
}

func TestEncodeSegmentsAddedTokenOptions(t *testing.T) {
	tok := segmentOptionsTokenizer(t)
	for _, tc := range []struct {
		name     string
		segments []Segment
		want     []int32
	}{
		{"strip markup", []Segment{{Text: "a  "}, {Text: "<x>"}, {Text: "  b"}}, []int32{0, 4, 1}},
		{"strip across literal", []Segment{{Text: "a "}, {Text: " ", Literal: true}, {Text: "<x>"}, {Text: "\u2003", Literal: true}, {Text: " b"}}, []int32{0, 4, 1}},
		{"normalized strip", []Segment{{Text: "a  ", Literal: true}, {Text: "[e"}, {Text: "\u0301] "}, {Text: " b", Literal: true}}, []int32{0, 5, 1}},
		{"literal on left", []Segment{{Text: "a", Literal: true}, {Text: "ab"}}, []int32{0, 0, 1}},
		{"literal on right", []Segment{{Text: "ba"}, {Text: "b", Literal: true}}, []int32{1, 0, 1}},
		{"literal inside token", []Segment{{Text: "a"}, {Text: "b", Literal: true}}, []int32{0, 1}},
		{"literal inside normalized token", []Segment{{Text: "b"}, {Text: "a", Literal: true}}, []int32{1, 0}},
		{"literal spelling", []Segment{{Text: " "}, {Text: "ab", Literal: true}, {Text: " "}}, []int32{2, 0, 1, 2}},
		{"empty literal", []Segment{{Text: "a"}, {Literal: true}, {Text: "b"}}, []int32{3}},
		{"given tokens", []Segment{{Text: "a "}, {Tokens: []int32{7}}, {Text: "<x>"}}, []int32{0, 2, 7, 4}},
		{"empty token list", []Segment{{Text: "a"}, {Tokens: []int32{}}, {Text: "b"}}, []int32{0, 1}},
		{"parallel", slices.Repeat([]Segment{{Text: "a "}, {Text: "<"}, {Text: "x>"}, {Text: " b", Literal: true}}, 1024), slices.Repeat([]int32{0, 4, 1}, 1024)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tok.EncodeSegments(tc.segments, false); !slices.Equal(got, tc.want) {
				t.Errorf("got %v, want %v", got, tc.want)
			}
		})
	}
}

func FuzzEncodeSegments(f *testing.F) {
	models := []*Tokenizer{segmentOptionsTokenizer(f), loadTestTokenizer(f, miniLlamaBytes(f))}
	f.Add("a", "ab")
	f.Add("a  <x", ">  b")
	f.Add("a  [e", "\u0301] b")
	f.Add("ba", "\u200db")
	f.Add("hello <|end_of_", "text|>世界")
	f.Add("\xc3", "\xa9")
	f.Fuzz(func(t *testing.T, left, right string) {
		if len(left)+len(right) > 8192 {
			return
		}
		for _, tok := range models {
			// None of these separators can be part of a marker. They can
			// still affect word boundaries, stripping and ordinary merges.
			for _, sep := range []string{"", "c", "\u2003", "\u200d"} {
				segs := []Segment{{Text: left}, {Text: sep, Literal: true}, {Text: right}}
				want := tok.Encode(left+sep+right, false)
				if got := tok.EncodeSegments(segs, false); !slices.Equal(got, want) {
					t.Fatalf("encoding %q | %q | %q changed token IDs", left, sep, right)
				}
			}

			// Literal text should encode as if neither matcher existed.
			plain := *tok
			plain.specialTokenMatcher = addedTokenMatcher{}
			plain.normalizedTokenMatcher = addedTokenMatcher{}
			literal := []Segment{{Text: left, Literal: true}, {Text: right, Literal: true}}
			if !slices.Equal(tok.EncodeSegments(literal, false), plain.Encode(left+right, false)) {
				t.Fatalf("literal segments %q and %q changed token IDs", left, right)
			}

			// Provided IDs end both matching and merging across the join.
			ids := []int32{1, 2}
			segs := []Segment{{Text: left}, {Text: "<x>", Tokens: ids}, {Text: right}}
			want := slices.Concat(tok.Encode(left, false), ids, tok.Encode(right, false))
			if got := tok.EncodeSegments(segs, false); !slices.Equal(got, want) {
				t.Fatalf("given tokens between %q and %q changed token IDs", left, right)
			}
		}
	})
}

func TestEncodeSegmentsNFC(t *testing.T) {
	tok := loadTestTokenizer(t, miniLlamaBytes(t))
	tok.loadNormalizer(normalizerJSON{Type: "NFC"})
	for _, tc := range []struct{ left, right, composed string }{
		{"e", "\u0301", "é"},
		{"ᄀ", "ᅡᆨ", "각"},
		{"a\u0315", "\u0300", "à\u0315"},
		{strings.Repeat("prefix ", 640) + "e", "\u0301", strings.Repeat("prefix ", 640) + "é"},
	} {
		want := tok.Encode(tc.composed, false)
		for _, literal := range []bool{true, false} {
			segs := []Segment{{Text: tc.left, Literal: literal}, {Text: tc.right, Literal: !literal}}
			if got := tok.EncodeSegments(segs, false); !slices.Equal(got, want) {
				t.Errorf("NFC across segment boundary before %q changed IDs (literal first %v)", tc.right, literal)
			}
		}
	}
	// An explicit marker must still break composition.
	segs := []Segment{{Text: "e"}, {Text: "<|end_of_text|>"}, {Text: "\u0301", Literal: true}}
	want := tok.Encode("e<|end_of_text|>\u0301", false)
	if got := tok.EncodeSegments(segs, false); !slices.Equal(got, want) {
		t.Errorf("composed across a marker: got %v, want %v", got, want)
	}
}

func TestEncodeSegmentsPrependAfterNFC(t *testing.T) {
	tok := loadTestTokenizer(t, []byte(`{
		"model":{"type":"BPE","vocab":{"e":0,"Ì":1,"ģ":2,"Ã":3,"©":4,"a":5},"merges":[]},
		"normalizer":{"type":"Sequence","normalizers":[{"type":"NFC"},{"type":"Prepend","prepend":"e"}]},
		"added_tokens":[{"id":6,"content":"[x]","normalized":true}]
	}`))
	// The initial accent must not compose with a prefix added after NFC.
	// The accent in the next segment still composes with the preceding e.
	segments := []Segment{{Text: "\u0301e", Literal: true}, {Text: "\u0301"}}
	if got, want := tok.EncodeSegments(segments, false), tok.Encode("\u0301e\u0301", false); !slices.Equal(got, want) {
		t.Errorf("EncodeSegments = %v, Encode = %v", got, want)
	}
}
