package tokenizer

import (
	"slices"
	"strings"
	"sync"
	"testing"
)

// A merge for every adjacent byte makes differences in word boundaries
// observable without loading a model. Share only the immutable vocabulary.
func pieceTokenizer(v *Vocabulary, pattern wordPattern) *Tokenizer {
	t := &Tokenizer{vocab: v, pretokenizer: []pretokenizer{{words: pattern}}}
	if pattern.isolated() {
		t.pretokenizer = []pretokenizer{{words: numberTriples}, {words: cjkRuns}, {words: pattern}}
	}
	t.preparePieces()
	return t
}

func pieceTokenizers() []*Tokenizer {
	v := &Vocabulary{mergeRules: make(map[[2]int32]bpeMerge, 1<<16)}
	for i := range v.byteIDs {
		v.byteIDs[i] = int32(i)
		for j := range v.byteIDs {
			rank := int32(i*256 + j)
			v.mergeRules[[2]int32{int32(i), int32(j)}] = bpeMerge{rank: rank, id: 256 + rank}
		}
	}
	var models []*Tokenizer
	for _, data := range []string{rightAlignedDigitsPretokenizer, mergedNewlinesPretokenizer} {
		stages, err := loadPretokenizers([]byte(data))
		if err != nil {
			panic(err)
		}
		tok := &Tokenizer{vocab: v, pretokenizer: stages}
		tok.preparePieces()
		models = append(models, tok)
	}
	for _, p := range []wordPattern{llamaWords, qwenWords, qwenMarkWords, tekkenWords, tekkenSingleNumberWords, deepSeekWords, o200kWords, o200kIsolatedWords} {
		tok := pieceTokenizer(v, p)
		models = append(models, tok)
	}
	return models
}

func checkCachedWords(t *testing.T, models []*Tokenizer, s string) {
	t.Helper()
	for _, tok := range models {
		ref := *tok
		ref.pieces = nil
		encoder := encoder{Tokenizer: &ref}
		var want []int32
		ref.forEachChunk(encodeInput{text: s}, func(c encodeChunk) { want = encoder.appendEncodedChunk(want, c) })
		if got := tok.encodePieces(encodeInput{text: s}, nil); !slices.Equal(got, want) {
			t.Fatalf("word pattern %d disagrees with uncached BPE on %q", tok.pieces.pattern, s)
		}
	}
}

func TestClassify(t *testing.T) {
	// Check every byte in every lane, including the overlapping windows
	// and bytes outside the ASCII lookup table.
	classes := wordClasses(false)
	var blocks [8]wordMasks
	var input [64 + (len(blocks)-1)*wordStride]byte
	for shift := range 256 {
		for i := range input {
			input[i] = byte(i + shift)
		}
		classify(string(input[:]), &asciiClasses, &blocks)
		for i, m := range blocks {
			var want [8]uint64
			for j, b := range input[i*wordStride:][:64] {
				if b < 128 && classes[b] != 0 {
					want[classes[b]-1] |= 1 << j
				}
			}
			got := [8]uint64{m.lower, m.digit, m.punct, m.space, m.tab, m.newline, m.upper, m.slash}
			if got != want {
				t.Fatalf("shift %d block %d: got %x, want %x", shift, i, got, want)
			}
		}
	}
}

func TestWordBoundaries(t *testing.T) {
	models := pieceTokenizers()
	// Move each ambiguous split across an entire block, including its overlap
	// with the next one. Long runs have no boundary in at least one block.
	padding := strings.Repeat(" FooBar_42! abc", 10)
	for _, edge := range []string{
		"\n\t \n  1234.5\r\n",
		"\n" + strings.Repeat(" ", 129) + "\n",
		".\r\n//HTTPServer\n/Foo..bar 'll",
		"}\n////\r\n/Foo.\n//#x\r\n" + strings.Repeat("/", 70),
		"   1234567890\t\t\t42ſⅣ",
		" !foo\u0301 好１２ab\xff\x00",
		strings.Repeat("A", 161) + "aAb",
		strings.Repeat("12345", 32),
	} {
		for i := range 64 {
			checkCachedWords(t, models, padding[:64+i]+edge+padding)
		}
	}
}

func FuzzCachedWords(f *testing.F) {
	models := pieceTokenizers()
	for _, s := range []string{
		"a\x00b a\x00 \x00a\x00 12345678",
		"don't DON'T ''s x'S 'tis it'll've\n 'ſ .\r\n\n b!\n\n  1234 1234a",
		"'s..Hello\r\n/\t\t/HTTPServer1234567",
		"Á  \t\n\t\n  ٣٤５ü 中かな\xff",
		"x\r\n/ 123\n\n\tⅣ\x00",
		"a aa aaa aaaa aaaaaaaa aaaaaaaaa",
		" ..Hello ...Foo ?bar 'd 've1\t\r\nЗдравствуй",
		strings.Repeat("abcXYZ\r\n\t//x  12世界", 20),
		strings.Repeat("aA1.abc \t\tWord!\nhello  42", 24),
	} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) {
		if len(s) > 4096 {
			return
		}
		checkCachedWords(t, models, s)
	})
}

func TestParallelPieces(t *testing.T) {
	tok := loadLlama32FromGGMLFixture(t)
	if tok.pieces == nil {
		t.Fatal("expected optimized word splitting")
	}
	ref := *tok
	ref.pieces = nil
	text := strings.Repeat("usr\x00ID a\u0301!!\n\t//HTTPServer1234567 <|end_of_text|> 中文\r\n", 120)
	want := ref.Encode(text, true)
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 3 {
				got := tok.Encode(text, true)
				if !slices.Equal(got, want) {
					t.Error("concurrent encoding disagrees with uncached BPE")
					return
				}
				clear(got)
			}
		})
	}
	wg.Wait()
}

func TestPieceCacheFull(t *testing.T) {
	tok := loadLlama32FromGGMLFixture(t)
	ref := *tok
	ref.pieces = nil
	text := strings.Repeat(" Go foo\x00bar highCardinalityIdentifiers\r\n", 400)
	want := ref.Encode(text, false)
	// A concurrent write or a hash collision can occupy every probe.
	// A cache hit always needs the exact key, even for zero bytes.
	full := tok.pieces.tables.Load()
	for i := range full.entries {
		full.entries[i].key.Store(pieceWriting)
	}
	for i := range full.long {
		full.long[i].ready.Store(pieceWriting)
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			if got := tok.Encode(text, false); !slices.Equal(got, want) {
				t.Error("unavailable cache slots changed token IDs")
			}
		})
	}
	wg.Wait()
	if tok.pieces.tables.Load() == full {
		t.Fatal("full cache did not start over")
	}
}

func TestShortPieceLeadingZero(t *testing.T) {
	// Shifting a zero-prefixed word into a register would give it the
	// same key as its suffix. Exercise both insertion orders.
	for _, input := range []string{"abc\n\x00abc\n", "\x00abc\nabc\n"} {
		checkCachedWords(t, pieceTokenizers(), strings.Repeat(input, 40))
	}
}

func TestEarlyPairs(t *testing.T) {
	// Each pair of strings names a ranked rule. The first two cases
	// create a competing neighbor only after another merge has fired.
	for _, tc := range []struct {
		name, input string
		rules       [][2]string
		want        []string
	}{
		{"left neighbor", "abcd", [][2]string{{"a", "b"}, {"ab", "c"}, {"c", "d"}}, []string{"ab", "c", "d"}},
		{"right neighbor", "abcd", [][2]string{{"c", "d"}, {"b", "cd"}, {"a", "b"}}, []string{"a", "b", "cd"}},
		{"leftmost tie", "aaaaa", [][2]string{{"a", "a"}}, []string{"aa", "a", "a", "a"}},
		{"independent", "abcd", [][2]string{{"c", "d"}, {"a", "b"}, {"ab", "cd"}}, []string{"ab", "cd"}},
		{"product has earlier rule", "abcd", [][2]string{{"ab", "c"}, {"c", "d"}, {"a", "b"}}, []string{"a", "b", "c", "d"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := &Vocabulary{mergeRules: make(map[[2]int32]bpeMerge)}
			id := make(map[string]int32)
			for i := range 128 {
				s := string(rune(i))
				id[s], v.byteIDs[i] = int32(i), int32(i)
				v.Values = append(v.Values, s)
			}
			for _, rule := range tc.rules {
				s := rule[0] + rule[1]
				id[s] = int32(len(v.Values))
				v.Values = append(v.Values, s)
			}
			for i, rule := range tc.rules {
				v.mergeRules[[2]int32{id[rule[0]], id[rule[1]]}] = bpeMerge{rank: int32(i), id: id[rule[0]+rule[1]]}
			}
			e := encoder{Tokenizer: pieceTokenizer(v, qwenWords)}
			if e.pieces.early == nil {
				t.Fatal("expected early pair table")
			}
			var symbols [smallMergeLimit]int32
			n := e.initialSymbols(tc.input, &symbols)
			var got []string
			for _, i := range symbols[:n] {
				got = append(got, v.Values[i])
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("initial symbols %q, want %q", got, tc.want)
			}
			for count := 1; count*len(tc.input) <= smallMergeLimit; count++ {
				s := strings.Repeat(tc.input, count)
				got, want := e.smallMerge(s, nil), e.encodeBPEMerge(s, nil)
				if !slices.Equal(got, want) {
					t.Fatalf("merge %q = %v, want %v", s, got, want)
				}
			}
			v.Values[128] = "alias"
			if pieceTokenizer(v, qwenWords).pieces.early != nil {
				t.Fatal("inconsistent spelling enabled early merges")
			}
		})
	}
}

func TestShortPieceOverflow(t *testing.T) {
	// With no merges an eight-byte word needs eight IDs, more than the
	// short cache can hold. Repeated occurrences should use the long table.
	v := &Vocabulary{}
	for i := range v.byteIDs {
		v.byteIDs[i] = int32(i)
	}
	tok := pieceTokenizer(v, qwenWords)
	const word = "abcdefgh"
	for range 3 {
		if got := tok.encodePieces(encodeInput{text: word}, nil); !slices.Equal(got, []int32(word)) {
			t.Fatalf("got IDs %v for %q", got, word)
		}
	}
	long := &tok.pieces.tables.Load().long
	for i := range long {
		if long[i].ready.Load() != 0 {
			return
		}
	}
	t.Fatal("word never reached the long cache")
}

func TestPieceEligibility(t *testing.T) {
	for _, token := range []string{"a b", "a\tb", "a\nb"} {
		tok := &Tokenizer{vocab: &Vocabulary{}, pretokenizer: []pretokenizer{{words: qwenWords}}, specialTokens: map[string]int32{token: 1}}
		tok.preparePieces()
		if tok.pieces != nil {
			t.Fatalf("would split through added token %q", token)
		}
	}
}
