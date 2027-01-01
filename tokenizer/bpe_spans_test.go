package tokenizer

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestBPEMergeSpans(t *testing.T) {
	model, err := LoadFromBytes([]byte(`{
		"model": {
			"type": "BPE",
			"vocab": {"a":1, "b":2, "c":3, "ab":4, "bc":5, "abc":6, "é":7, "�":8, "�a":9, "aa":10},
			"merges": ["b c", "a b", "ab c", "� a", "a a"]
		},
		"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"never","split":false}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	tok := encoder{Tokenizer: model}
	for _, tc := range []struct {
		name, input string
		want        []int32
	}{
		{"competing merges", "abc", []int32{1, 5}},
		{"equal rank merges leftmost", "aaa", []int32{10, 1}},
		{"invalid UTF8", "\xffa", []int32{9}},
		{"replacement rune", "�a", []int32{9}},
		{"adjacent invalid bytes", "\xff\xfea", []int32{8, 9}},
		{"truncated UTF8", "\xe2\x82a", []int32{8, 9}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tok.encodeBPEMerge(tc.input, nil); !slices.Equal(got, tc.want) {
				t.Fatalf("encodeBPEMerge(%q) = %v, want %v", tc.input, got, tc.want)
			}
		})
	}
	// Overlapping candidates exercise heap growth, rank ordering and stale pairs.
	for _, n := range []int{31, 32, 33, 63, 64, 65, 255, 256, 257} {
		t.Run(fmt.Sprintf("equal rank/%d", n), func(t *testing.T) {
			input := strings.Repeat("a", n)
			want := slices.Repeat([]int32{10}, n/2)
			if n%2 != 0 {
				want = append(want, 1)
			}
			if got := tok.encodeBPEMerge(input, nil); !slices.Equal(got, want) {
				t.Fatalf("encodeBPEMerge(%q) = %v, want %v", input, got, want)
			}
		})
		t.Run(fmt.Sprintf("competing ranks/%d", n), func(t *testing.T) {
			input := strings.Repeat("abc", n)
			want := slices.Repeat([]int32{1, 5}, n)
			if got := tok.encodeBPEMerge(input, nil); !slices.Equal(got, want) {
				t.Fatalf("encodeBPEMerge(%q) = %v, want %v", input, got, want)
			}
		})
	}
	for _, n := range []int{29, 30, 31, 255, 256, 257} {
		input := strings.Repeat("é", n) + "abc"
		want := append(slices.Repeat([]int32{7}, n), 1, 5)
		if got := tok.encodeBPEMerge(input, nil); !slices.Equal(got, want) {
			t.Fatalf("encodeBPEMerge with %d multibyte runes = %v, want %v", n, got, want)
		}
	}
}

// Compare the optimized merge paths to one leftmost minimum-rank merge at a time.
// Some rules take priority over the rule that creates their input, as in
// the whitespace runs in Gemma's vocabulary.
func FuzzBPEMerges(f *testing.F) {
	tok := loadTestTokenizer(f, []byte(`{
		"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"aa":3,"aaa":4,"ab":5,"aab":6,"baa":7,"bc":8,"abc":9},
		"merges":["aa b","b aa","aa a","a a","ab c","b c","a b","a bc"]}
	}`))
	tok.pretokenizer = []pretokenizer{{words: qwenWords}}
	// The early merge table needs unambiguous byte spellings.
	for b, id := range tok.vocab.byteIDs[:128] {
		if id < 0 {
			tok.vocab.byteIDs[b] = int32(len(tok.vocab.Values))
			tok.vocab.Values = append(tok.vocab.Values, string(rune(b)))
		}
	}
	tok.prepare()
	if tok.vocab.early == nil {
		f.Fatal("early merge table was not built")
	}
	for _, s := range []string{"", "baab", "aaa", "abca", strings.Repeat("a", 32), strings.Repeat("a", 131), strings.Repeat("baabc", 64), strings.Repeat("c", 70) + "ab"} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) {
		if len(s) > 512 {
			return // Bound the quadratic reference implementation.
		}
		want := make([]int32, len(s))
		for i := range len(s) {
			want[i] = tok.vocab.byteIDs[s[i]]
		}
		for {
			pos := -1
			var best bpeMerge
			for i := 1; i < len(want); i++ {
				m, ok := tok.vocab.mergeRules[[2]int32{want[i-1], want[i]}]
				if ok && (pos < 0 || m.rank < best.rank) {
					best, pos = m, i-1
				}
			}
			if pos < 0 {
				break
			}
			want[pos] = best.id
			want = slices.Delete(want, pos+1, pos+2)
		}
		// This fixture has no byte fallback for unknown symbols.
		want = slices.DeleteFunc(want, func(id int32) bool { return id < 0 })
		e := encoder{Tokenizer: tok}
		if got := e.encodeBPEMerge(s, nil); !slices.Equal(got, want) {
			t.Fatalf("merge(%q) = %v, want %v", s, got, want)
		}
		if got := e.encodeChunkInto(s, nil); !slices.Equal(got, want) {
			t.Fatalf("encodeChunkInto(%q) = %v, want %v", s, got, want)
		}
	})
}

func TestSentencePieceMergeBoundaries(t *testing.T) {
	// Like Gemma, this vocabulary allows runs of spaces, tabs and newlines
	// and a rare token with an internal space. Splitting at every space
	// would change the result of the last merge.
	tok := loadTestTokenizer(t, []byte(`{
		"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},
		"decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"}}]},
		"model":{"type":"BPE","vocab":{
			"a":0,"▁":1,"\n":2,"\t":3,">":4,"<":5,"/":6,
			"▁a":7,"▁▁":8,"\n\n":9,"\t\t":10,"</":11,"▁</":12,">▁</":13
		},"merges":[["▁","a"],["▁","▁"],["\n","\n"],["\t","\t"],["<","/"],["▁","</"],[">","▁</"]]}
	}`))
	whole := *tok
	whole.pieces = nil
	whole.spaceJoins = nil
	whole.inlineSpaces = false
	for _, repeats := range []int{4, 512} {
		input := strings.Repeat("a a▁a  > </\n\n\t\t", repeats)
		pieces := 0
		tok.forEachChunk(encodeInput{text: input}, func(encodeChunk) { pieces++ })
		if pieces < 2 {
			t.Fatal("expected independent pieces for the merge pass")
		}
		want := whole.Encode(input, false)
		got := tok.Encode(input, false)
		if !slices.Equal(got, want) || !slices.Contains(got, 13) || tok.Decode(got) != strings.ReplaceAll(input, "▁", " ") {
			t.Errorf("splitting changed the result for %d repetitions", repeats)
		}
	}
}

func TestByteFallback(t *testing.T) {
	vocab := &Vocabulary{Reverse: map[string]int32{
		"<0xC3>": 0, "<0xA9>": 1, "<0xF0>": 2, "<0x9F>": 3,
		"<0x98>": 4, "<0x80>": 5, "<0x61>": 6,
	}}
	for _, tc := range []struct {
		name  string
		typ   TokenizerType
		input string
		want  []int32
	}{
		{"BPE empty", TokenizerBPE, "", nil},
		{"BPE ASCII", TokenizerBPE, "a", []int32{6}},
		{"BPE missing byte", TokenizerBPE, "x", nil},
		{"SentencePiece empty", TokenizerSentencePiece, "", nil},
		{"SentencePiece two byte rune", TokenizerSentencePiece, "é", []int32{0, 1}},
		{"SentencePiece four byte rune", TokenizerSentencePiece, "😀", []int32{2, 3, 4, 5}},
		{"SentencePiece missing byte", TokenizerSentencePiece, "x", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tok := &Tokenizer{typ: tc.typ, vocab: vocab}
			initByteTokens(tok)
			if got := tok.appendByteFallback(nil, tc.input); !slices.Equal(got, tc.want) {
				t.Errorf("appendByteFallback(%q) = %v, want %v", tc.input, got, tc.want)
			}
		})
	}
}

func TestByteLevelMapping(t *testing.T) {
	for b, want := range map[byte]rune{0: 'Ā', ' ': 'Ġ', 0x7f: 'ġ', 0xa0: 'ł', 0xad: 'Ń', 0xff: 'ÿ'} {
		if got := byteToRune[b]; got != want {
			t.Errorf("byte 0x%02x maps to %U, want %U", b, got, want)
		}
	}
	for b, r := range byteToRune {
		if got, ok := decodeByteLevelRune(r); !ok || got != byte(b) {
			t.Errorf("decodeByteLevelRune(%U) = %d, %v, want %d, true", r, got, ok, b)
		}
	}
	for _, r := range []rune{' ', '\x00', '\u00ad', '😀'} {
		if _, ok := decodeByteLevelRune(r); ok {
			t.Errorf("decodeByteLevelRune accepted %U outside the byte alphabet", r)
		}
	}
}

func TestCompiledMerges(t *testing.T) {
	// The two JSON formats must produce the same ranks, even with missing
	// symbols, missing results, and a duplicate rule.
	for _, merges := range []string{
		`["a b","b c","a b","ab c","x a","a d","c d","b cd"]`,
		`[ ["a","b"], ["b","c"], ["a","b"], ["ab","c"], ["x","a"], ["a","d"], ["c","d"], ["b","cd"] ]`,
	} {
		tok, err := LoadFromBytes([]byte(`{
			"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3,"ab":4,"bc":5,"abc":6,"xa":7,"<0x78>":8,"cd":9,"bcd":10},"merges":` + merges + `},
			"pre_tokenizer":{"type":"ByteLevel","use_regex":false}
		}`))
		if err != nil {
			t.Fatal(err)
		}
		for _, tc := range []struct {
			text string
			want []int32
		}{
			{"abc", []int32{0, 5}}, // Last a+b rank loses to b+c.
			{"xad", []int32{7, 3}}, // Unknown x merges before fallback.
			{"x", []int32{8}},      // Unmerged x uses byte fallback.
			{"ad", []int32{0, 3}},  // No result for the a+d rule.
			{"bcd", []int32{5, 3}}, // Stale c+d cannot create b+cd.
		} {
			if got := tok.Encode(tc.text, false); !slices.Equal(got, tc.want) {
				t.Errorf("Encode(%q) = %v, want %v with merges %s", tc.text, got, tc.want, merges)
			}
		}
	}
}
