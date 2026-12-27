package tokenizer

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestEmptyAddedToken(t *testing.T) {
	tok, err := LoadFromBytes([]byte(`{
		"model":{"type":"BPE","vocab":{"a":0},"merges":[]},
		"added_tokens":[
			{"id":1,"content":"","special":true},
			{"id":2,"content":"","special":false,"normalized":true}
		]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := tok.GetSpecialToken(""); ok {
		t.Fatal("empty added token must not be registered: it cannot consume input")
	}
	if got := tok.Encode("a", false); !slices.Equal(got, []int32{0}) {
		t.Fatalf("Encode(a) = %v, want [0]", got)
	}
}

func TestEmptyMetaspaceInput(t *testing.T) {
	for _, scheme := range []string{"always", "first", "never"} {
		t.Run(scheme, func(t *testing.T) {
			data := fmt.Sprintf(`{
				"model":{"type":"BPE","vocab":{"▁":0,"a":1},"merges":[]},
				"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":%q,"split":true}
			}`, scheme)
			tok, err := LoadFromBytes([]byte(data))
			if err != nil {
				t.Fatal(err)
			}
			if got := tok.Encode("", false); len(got) != 0 {
				t.Fatalf("Encode(empty) = %v, want no tokens", got)
			}
		})
	}
}

func TestLoadFromBytesRejectsWordPiece(t *testing.T) {
	data := []byte(`{
		"model": {
			"type": "WordPiece",
			"vocab": {"[UNK]": 0, "hello": 1}
		},
		"added_tokens": []
	}`)

	_, err := LoadFromBytes(data)
	if err == nil {
		t.Fatal("expected WordPiece load to fail")
	}
	if !strings.Contains(err.Error(), "unsupported tokenizer type: WordPiece") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestMetaspace(t *testing.T) {
	data := []byte(`{
		"model": {"type":"BPE", "vocab":{"▁":0,"a":1,"b":2,"▁a":3,"▁b":4,"▁▁":5,"<s>":6},"merges":["▁ a","▁ b","▁ ▁"]},
		"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},
		"decoder":{"type":"Replace","pattern":{"String":"▁"},"content":" "},
		"added_tokens":[{"id":6,"content":"<s>","special":true}]
	}`)
	for _, scheme := range []string{"always", "first", "never"} {
		t.Run(scheme, func(t *testing.T) {
			tok, err := LoadFromBytes([]byte(strings.ReplaceAll(string(data), `"always"`, `"`+scheme+`"`)))
			if err != nil {
				t.Fatal(err)
			}
			for _, tc := range []struct {
				text                 string
				always, first, never []int32
			}{
				{"", nil, nil, nil},
				{"a b", []int32{3, 4}, []int32{3, 4}, []int32{1, 4}},
				{"  a", []int32{0, 3}, []int32{0, 3}, []int32{0, 3}},
				{"a  b", []int32{3, 0, 4}, []int32{3, 0, 4}, []int32{1, 0, 4}},
				{"a<s>b", []int32{3, 6, 4}, []int32{3, 6, 2}, []int32{1, 6, 2}},
				{"<s>a", []int32{6, 3}, []int32{6, 1}, []int32{6, 1}},
			} {
				want := map[string][]int32{"always": tc.always, "first": tc.first, "never": tc.never}[scheme]
				if got := tok.Encode(tc.text, false); !slices.Equal(got, want) {
					t.Errorf("Encode(%q) = %v, want %v", tc.text, got, want)
				}
			}
		})
	}
}

func TestIgnoreMerges(t *testing.T) {
	for _, tc := range []struct {
		name    string
		setting string
		want    []int32
	}{
		{"default", "", []int32{0, 4}},
		{"false", `,"ignore_merges":false`, []int32{0, 4}},
		{"true", `,"ignore_merges":true`, []int32{5}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// The higher-priority b+c merge prevents ab+c, despite abc being
			// in the vocabulary. HF BPE emits [a, bc] unless ignore_merges is set.
			data := `{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"ab":3,"bc":4,"abc":5},"merges":[["b","c"],["a","b"],["ab","c"]]` + tc.setting + `}}`
			tok, err := LoadFromBytes([]byte(data))
			if err != nil {
				t.Fatal(err)
			}
			for _, input := range []struct {
				text string
				want []int32
			}{
				{"abc", tc.want},
				{"abca", []int32{0, 4, 0}},
			} {
				if got := tok.Encode(input.text, false); !slices.Equal(got, input.want) {
					t.Errorf("Encode(%q) = %v, want %v", input.text, got, input.want)
				}
			}
		})
	}
}

func TestLoadMixedCaseModelFields(t *testing.T) {
	// encoding/json matched field names case-insensitively before the scanner.
	for _, data := range []string{
		`{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"Merges":[["a","b"]]}}`,
		`{"Model":{"Type":"BPE","Vocab":{"a":0,"b":1,"ab":2},"MERGES":["a b"]}}`,
	} {
		tok := loadTestTokenizer(t, []byte(data))
		if got := tok.Encode("ab", false); !slices.Equal(got, []int32{2}) {
			t.Errorf("Encode(ab) = %v, want [2] for %s", got, data)
		}
	}
}

func TestInvalidTokenIDsAndMergePairs(t *testing.T) {
	for _, data := range []string{
		`{"model":{"type":"BPE","vocab":{"a":-1}}}`,
		`{"model":{"type":"BPE","vocab":{}},"added_tokens":[{"id":-1,"content":"<bad>"}]}`,
		`{"model":{"type":"BPE","vocab":{"a":0},"merges":[["a"]]}}`,
		`{"model":{"type":"BPE","vocab":{"a":0},"merges":[["a","a","a"]]}}`,
	} {
		if _, err := LoadFromBytes([]byte(data)); err == nil {
			t.Errorf("LoadFromBytes(%s) succeeded, want error", data)
		}
	}
}

func TestEncodeLiteral(t *testing.T) {
	tok, err := LoadFromBytes([]byte(`{"model":{"type":"BPE","ignore_merges":true,"vocab":{"a":0,"<":1,"x":2,">":3,"y":4,"a<":5},"merges":[]},"added_tokens":[{"id":6,"content":"<x>","special":true},{"id":7,"content":"<y>","special":false}]}`))
	if err != nil {
		t.Fatal(err)
	}
	const s = "a<x><y>a"
	if got := tok.EncodeLiteral(s); !slices.Equal(got, []int32{0, 1, 2, 3, 1, 4, 3, 0}) {
		t.Errorf("literal: %v", got)
	}
	if got := tok.Encode(s, false); !slices.Equal(got, []int32{0, 6, 7, 0}) {
		t.Errorf("ordinary encode changed: %v", got)
	}
}

func TestEncodeLiteralNormalizedBoundaries(t *testing.T) {
	for _, ignore := range []bool{false, true} {
		// A whole-word shortcut or the higher-priority a+b merge would cross
		// the boundary before bc. The b+c merge within it is still legal.
		tok, err := LoadFromBytes([]byte(fmt.Sprintf(`{
			"model":{"type":"BPE","ignore_merges":%t,"vocab":{"a":0,"b":1,"c":2,"ab":3,"bc":4,"abc":5},"merges":["a b","b c","ab c"]},
			"added_tokens":[{"id":6,"content":"bc","normalized":true}]
		}`, ignore)))
		if err != nil {
			t.Fatal(err)
		}
		if got := tok.EncodeLiteral("abc"); !slices.Equal(got, []int32{0, 4}) {
			t.Errorf("ignore_merges=%v: literal %v, want [0 4]", ignore, got)
		}
		if got := tok.Encode("abc", false); !slices.Equal(got, []int32{0, 6}) {
			t.Errorf("ignore_merges=%v: ordinary %v, want [0 6]", ignore, got)
		}
	}
}

func TestEncodeLiteralNormalizedSpelling(t *testing.T) {
	tok, err := LoadFromBytes([]byte(`{
		"model":{"type":"BPE","ignore_merges":true,"vocab":{"a":0,"Ã©":1,"aÃ©":2},"merges":[]},
		"normalizer":{"type":"NFC"},
		"added_tokens":[{"id":3,"content":"e\u0301","normalized":true}]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.EncodeLiteral("aée\u0301"); !slices.Equal(got, []int32{0, 1, 1}) {
		t.Errorf("literal %v, want normalized spans [0 1 1]", got)
	}
}

func TestWholeTokenBytes(t *testing.T) {
	// Without a ByteLevel decoder the decoded spellings of a and aĀ
	// coincide. Whole-token lookup still sees the original byte alphabet.
	tok := loadTestTokenizer(t, []byte(`{
		"model":{"type":"BPE","ignore_merges":true,"merges":[],
		"vocab":{"a":0,"aĀ":1,"Ġa":2,"Ċa":3,"aÃ©":4,"a雪":5,"b":6,"ab":6}}
	}`))
	e := encoder{Tokenizer: tok}
	for input, want := range map[string][]int32{
		"a": {0}, "a\x00": {1}, " a": {2}, "\na": {3}, "aé": {4}, "a雪": {0}, "b": {6}, "ab": {6},
	} {
		if got := e.encodeChunkInto(input, nil); !slices.Equal(got, want) {
			t.Errorf("whole piece %q = %v, want %v", input, got, want)
		}
	}
}
