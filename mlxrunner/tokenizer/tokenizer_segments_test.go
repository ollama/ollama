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

func TestEncodeSegmentsNFC(t *testing.T) {
	tok, err := LoadFromBytes([]byte(`{
		"normalizer":{"type":"NFC"},
		"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},
		"model":{"type":"BPE","vocab":{"e":0,"Ã":1,"©":2,"Ã©":3,"Ì":4,"ģ":5},"merges":[["Ã","©"]]},
		"added_tokens":[{"id":6,"content":"<x>","special":true}]
	}`))
	if err != nil {
		t.Fatal(err)
	}

	for _, literal := range []bool{false, true} {
		segments := []Segment{{Text: "e", Literal: literal}, {Text: "\u0301", Literal: !literal}}
		if got, want := tok.EncodeSegments(segments, false), tok.Encode("é", false); !slices.Equal(got, want) {
			t.Errorf("first literal=%v: got %v, want %v", literal, got, want)
		}
	}
	// An added token or a pre-encoded span must still separate the two characters.
	for _, sep := range []Segment{{Text: "<x>"}, {Text: "x", Tokens: []int32{6}}} {
		segments := []Segment{{Text: "e"}, sep, {Text: "\u0301"}}
		if got, want := tok.EncodeSegments(segments, false), []int32{0, 6, 4, 5}; !slices.Equal(got, want) {
			t.Errorf("separator %v: got %v, want %v", sep, got, want)
		}
	}
}
