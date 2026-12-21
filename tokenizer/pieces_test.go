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
	if pattern == deepSeekWords {
		t.pretokenizer = []pretokenizer{{words: numberTriples}, {words: cjkRuns}, {words: deepSeekWords}}
	}
	t.preparePieces()
	return t
}

func FuzzCachedWords(f *testing.F) {
	v := &Vocabulary{mergeRules: make(map[[2]int32]bpeMerge, 1<<16)}
	for i := range v.byteIDs {
		v.byteIDs[i] = int32(i)
		for j := range v.byteIDs {
			rank := int32(i*256 + j)
			v.mergeRules[[2]int32{int32(i), int32(j)}] = bpeMerge{rank: rank, id: 256 + rank}
		}
	}
	var models []*Tokenizer
	for _, p := range []wordPattern{llamaWords, qwenWords, qwenMarkWords, tekkenWords, tekkenSingleNumberWords, deepSeekWords} {
		tok := pieceTokenizer(v, p)
		tok.pieces.once.Do(tok.pieces.init)
		models = append(models, tok)
	}
	for _, s := range []string{
		"a\x00b a\x00 \x00a\x00 12345678",
		"'s..Hello\r\n/\t\t/HTTPServer1234567",
		"Á  \t\n\t\n  ٣٤５ü 中かな\xff",
		"x\r\n/ 123\n\n\tⅣ\x00",
		"a aa aaa aaaa aaaaaaaa aaaaaaaaa",
		" ..Hello ...Foo ?bar 'd 've1\t\r\nЗдравствуй",
		strings.Repeat("abcXYZ\r\n\t//x  12世界", 20),
	} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) {
		if len(s) > 4096 {
			return
		}
		for _, tok := range models {
			ref := *tok
			ref.pieces = nil
			encoder := encoder{Tokenizer: &ref}
			var want []int32
			ref.forEachChunk(encodeInput{text: s}, func(c encodeChunk) { want = encoder.appendEncodedChunk(want, c) })
			if got := tok.encodeText(s, nil); !slices.Equal(got, want) {
				t.Fatalf("word pattern %d disagrees with uncached BPE on %q", tok.pieces.pattern, s)
			}
		}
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
	if tok.pieces.entries == nil {
		t.Fatal("word cache was not exercised")
	}
}

func TestPieceCacheFull(t *testing.T) {
	tok := loadLlama32FromGGMLFixture(t)
	ref := *tok
	ref.pieces = nil
	text := strings.Repeat(" Go foo\x00bar highCardinalityIdentifiers\r\n", 160)
	want := ref.Encode(text, false)
	// A concurrent write or a hash collision can occupy every probe.
	// A cache hit always needs the exact key, even for zero bytes.
	pc := tok.pieces
	pc.once.Do(pc.init)
	for i := range pc.entries {
		pc.entries[i].ready.Store(pieceWriting)
	}
	for i := range pc.long {
		pc.long[i].ready.Store(pieceWriting)
	}
	if got := tok.Encode(text, false); !slices.Equal(got, want) {
		t.Fatal("unavailable cache slots changed token IDs")
	}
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
