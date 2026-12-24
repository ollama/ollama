package tokenizer_test

import (
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/tokenizer"
)

func TestAddedTokenOptions(t *testing.T) {
	data := []byte(`{
		"model":{"type":"BPE","vocab":{"a":0,"b":1,"x":2,"Ġ":3,"_":4,"!":5,"<":6,">":7,"r":8,"Ċ":9},"merges":[]},
		"normalizer":{"type":"NFC"},
		"pre_tokenizer":{"type":"Sequence","pretokenizers":[
			{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
			{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
		]},
		"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
		"added_tokens":[
			{"id":10,"content":"ab","single_word":true,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
			{"id":11,"content":"abb","single_word":true,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
			{"id":12,"content":"<l>","single_word":false,"lstrip":true,"rstrip":false,"normalized":false,"special":true},
			{"id":13,"content":"<r>","single_word":false,"lstrip":false,"rstrip":true,"normalized":false,"special":true},
			{"id":14,"content":"[ế]","single_word":false,"lstrip":true,"rstrip":true,"normalized":true,"special":false},
			{"id":15,"content":"ab!","single_word":true,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
			{"id":16,"content":"bx","single_word":false,"lstrip":false,"rstrip":false,"normalized":true,"special":false},
			{"id":17,"content":"ế","single_word":false,"lstrip":false,"rstrip":true,"normalized":true,"special":false}
		]
	}`)
	tok, err := tokenizer.LoadFromBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	cases := []tokenizerReferenceCase{
		{"whole word", "ab abb!ab", []int32{10, 3, 11, 5, 10}},
		{"left word boundary", "aab", []int32{0, 0, 1}},
		{"inside word", "xab ab_ abbx", []int32{2, 0, 1, 3, 0, 1, 4, 3, 0, 1, 16}},
		{"later normalized match", "abx", []int32{0, 16}},
		{"rejected longest match", "ab!x", []int32{0, 1, 5, 2}},
		{"Unicode word neighbors", "中ab ab\u0301 ab\u200d ab\U00010d40", []int32{0, 1, 3, 0, 1, 3, 0, 1, 3, 0, 1}},
		{"left strip", "x \t\u00a0<l> x", []int32{2, 12, 3, 2}},
		{"right strip", "x <r> \n\u2003 x", []int32{2, 3, 13, 2}},
		{"adjacent strips", "<r>  <l>", []int32{13, 12}},
		{"normalized strips", "x   [ê\u0301]\t x", []int32{2, 14, 2}},
		{"composed strip", "x ê\u0301  x", []int32{2, 3, 17, 2}},
	}
	var ref []referenceEncoding
	if os.Getenv("VERIFY_TOKENIZERS") != "" {
		ref = referenceEncodings(t, data, cases)
	}
	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := tok.Encode(tc.input, false)
			if !slices.Equal(got, tc.want) {
				t.Errorf("got %v, want %v", got, tc.want)
			}
			if ref != nil {
				ref[i].check(t, tok, got)
			}
			// A markup boundary can fall inside a token, next to a word
			// character, or anywhere in the whitespace a token strips.
			for cut := range tc.input {
				segments := []tokenizer.Segment{{Text: tc.input[:cut]}, {Text: tc.input[cut:]}}
				if ids := tok.EncodeSegments(segments, false); !slices.Equal(ids, tc.want) {
					t.Errorf("split at byte %d: got %v, want %v", cut, ids, tc.want)
				}
			}
		})
	}
	const literal = "x <r>  x"
	if got := tok.Decode(tok.EncodeLiteral(literal)); got != literal {
		t.Errorf("literal whitespace lost: %q", got)
	}
	// Each target worker boundary lands next to a token. The whitespace
	// there must stay with the token, even on a warm cache.
	for _, tc := range []struct {
		text string
		want []int32
	}{
		{"<r>  x x", []int32{13, 2, 3, 2}},
		{"<l>xxxxx\n", []int32{12, 2, 2, 2, 2, 2}},
		{"ê\u0301  x x", []int32{17, 2, 3, 2}},
	} {
		for range 2 {
			if got := tok.Encode(strings.Repeat(tc.text, 1024)+"<l>", false); !slices.Equal(got[:len(got)-1], slices.Repeat(tc.want, 1024)) {
				t.Errorf("large input changed stripping in %q", tc.text)
			}
		}
	}
}
