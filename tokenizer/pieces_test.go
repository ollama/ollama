package tokenizer

import (
	"encoding/binary"
	"hash/maphash"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"testing"
)

// A merge for every adjacent byte makes differences in word boundaries
// observable without loading a model. Share only the immutable vocabulary.
func pieceTokenizer(v *Vocabulary, pattern wordPattern) *Tokenizer {
	t := &Tokenizer{vocab: v}
	stages := []wordPattern{pattern}
	if pattern.isolated() {
		stages = []wordPattern{numberTriples, cjkRuns, pattern}
	}
	for _, stage := range stages {
		for regex, p := range wordPatterns {
			if p == stage {
				pt, err := compileSplit(regex, "Isolated", false)
				if err != nil {
					panic(err)
				}
				t.pretokenizer = append(t.pretokenizer, pt)
			}
		}
	}
	t.prepare()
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
		tok.prepare()
		models = append(models, tok)
	}
	for _, p := range []wordPattern{gpt2Words, llamaWords, qwenWords, qwenMarkWords, tekkenWords, tekkenSingleNumberWords, deepSeekWords, o200kWords, o200kIsolatedWords} {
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

// The masks must split text like the regexps they stand in for, wherever a
// window starts and whatever is in it. A few parts per text make rare
// combinations meet the edges of windows.
func TestWordBoundaries(t *testing.T) {
	parts := strings.Split("a|Foo|HTTPServer|camelCase| the| a|  | |\t|\n|\r\n|\r|\n\n|\n    |\n            |.|..|/|//|\n/|\r\n//|"+
		"'|''|'s|'S|'re|'Ll|don't|(|_|\"|-|1|12|123|1234|7|中A|中文API|.\n\n\n\n\n\n\n\n\n|//////////|é|É|ß|İ|ſ|ǅ|e\u0301|\u0301|п|П|при|Мир|α|中|文|你好|。|，|（|“|…|・|ー|カ|\u3099|゠|\u3040|"+
		"국어|ก|้|न्|ا|٣|½|Ⅳ|²|①|１|Ａ|😀|👩\u200d💻|❤\ufe0f|𝒜|\u200b|\u00a0|\u3000|\u2028|\u0085|\u0378|\U0010ffff|\x00|\x7f|\v|\xff|\xe4\xbd|\x80|ʰ|ª|\U00010d40", "|")
	models := pieceTokenizers()
	rng := rand.New(rand.NewPCG(1, 2))
	for range 600 {
		pick := func() string { return parts[rng.IntN(len(parts))] }
		some := []string{pick(), pick(), pick(), pick(), pick()}[rng.IntN(5):]
		text := strings.Repeat("abc ", rng.IntN(32))
		for range 1 + rng.IntN(150) {
			if rng.IntN(20) == 0 {
				text += pick()
			}
			text += some[rng.IntN(len(some))]
		}
		checkCachedWords(t, models, text)
	}
	// Long runs need text from outside a window.
	for _, edge := range []string{
		strings.Repeat("1", 20) + "１1",
		"\n" + strings.Repeat(" ", 129) + "\n",
		"}\n////\r\n/Foo.\n//#x\r\n" + strings.Repeat("/", 70),
	} {
		for i := range 64 {
			checkCachedWords(t, models, strings.Repeat("a", i+1)+" "+edge+" b")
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

func TestPieceCacheReuse(t *testing.T) {
	var pc pieceCache
	pc.tables.Store(newPieceTables())
	pc.replace(pc.tables.Load())
	large := pc.acquire()
	if len(large.pairs) != fullPairs {
		t.Fatal("cache did not grow")
	}
	short := &large.pairs.at(^uint64(0))[1]
	long := &large.long[len(large.long)-1]
	short.hi.Store(pieceWriting)
	long.ready.Store(pieceWriting)
	large.pressure.Store(1)

	// A slow encoder is still writing when even the replacement fills up.
	pc.replace(large)
	small := pc.tables.Load()
	if len(small.pairs) != initialPairs {
		t.Fatal("cache did not start small after a reset")
	}
	small.pressure.Store(1)
	pc.replace(small)
	if pc.tables.Load() != small || small.pressure.Load() != 0 {
		t.Fatal("expected to retry growth later")
	}
	if short.hi.Load() != pieceWriting || long.ready.Load() != pieceWriting {
		t.Fatal("cleared entries still in use")
	}

	large.release()
	pc.replace(small)
	if pc.tables.Load() != large || short.hi.Load() != 0 || long.ready.Load() != 0 || large.pressure.Load() != 0 {
		t.Fatal("expected clean, reused tables")
	}
}

func TestPieceCacheFull(t *testing.T) {
	tok := loadLlama32FromGGMLFixture(t)
	ref := *tok
	ref.pieces = nil
	text := strings.Repeat(" Go foo\x00bar highCardinalityIdentifiers\r\n", 400)
	want := ref.Encode(text, false)
	// A concurrent write or a hash collision can occupy every probe.
	// A cache hit always needs the exact key, even for zero bytes.
	for _, size := range []int{fullPairs, initialPairs, fullPairs} {
		full := tok.pieces.tables.Load()
		for i := range full.pairs {
			full.pairs[i][0].hi.Store(pieceWriting)
			full.pairs[i][1].hi.Store(pieceWriting)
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
		if got := len(tok.pieces.tables.Load().pairs); got != size {
			t.Fatalf("got %d pairs after replacement, want %d", got, size)
		}
		if full.users.Load() != 0 {
			t.Fatal("encoder did not release the old tables")
		}
	}
}

func TestShortPieceZeros(t *testing.T) {
	// Zero bytes in a word look like the padding of a shorter one.
	// Exercise both insertion orders.
	for _, input := range []string{"abc\n\x00abc\n", "\x00abc\nabc\n", "abc\x00 abc ", "abc abc\x00 "} {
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
			for i := range 256 {
				s := string([]byte{byte(i)})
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
			if v.early == nil {
				t.Fatal("expected early pair table")
			}
			var got []string
			for _, i := range e.initialSymbols(tc.input) {
				got = append(got, v.Values[i])
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("initial symbols %q, want %q", got, tc.want)
			}
			for count := 1; count*len(tc.input) <= maxSmallMerge; count++ {
				s := strings.Repeat(tc.input, count)
				got, want := e.encodeBPEMerge(s, nil), e.mergeLong(s, nil)
				if !slices.Equal(got, want) {
					t.Fatalf("merge %q = %v, want %v", s, got, want)
				}
			}
			v.Values[256], v.early = "alias", nil
			if pieceTokenizer(v, qwenWords).vocab.early != nil {
				t.Fatal("inconsistent spelling enabled early merges")
			}
		})
	}
}

func TestCuts(t *testing.T) {
	// Random merges decide where a word can be cut. With few characters, many
	// of them compete and cross such a place, or leave part of a character.
	rng := rand.New(rand.NewPCG(1, 2))
	for _, characters := range []string{"abcABC", "中文国a"} {
		cached, uncut := 0, 0
		for i := range 80 {
			v := &Vocabulary{mergeRules: make(map[[2]int32]bpeMerge), Reverse: make(map[string]int32)}
			for i := range v.byteIDs {
				v.byteIDs[i] = int32(i)
				v.Values = append(v.Values, string([]byte{byte(i)}))
			}
			var symbols []int32
			for _, b := range []byte(characters) {
				symbols = append(symbols, int32(b))
			}
			for _, rank := range rng.Perm(rng.IntN(80)) {
				l, r := symbols[rng.IntN(len(symbols))], symbols[rng.IntN(len(symbols))]
				s := v.Values[l] + v.Values[r]
				if len(s) > 12 || slices.Contains(v.Values, s) {
					continue
				}
				id := int32(len(v.Values))
				symbols, v.Values = append(symbols, id), append(v.Values, s)
				v.mergeRules[[2]int32{l, r}] = bpeMerge{rank: int32(rank), id: id}
			}
			// Some models also have tokens for whole words that no merges make.
			whole := i%2 == 1
			for range rng.IntN(10) {
				var s string
				for range 2 + rng.IntN(3) {
					s += string([]rune(characters)[rng.IntN(len([]rune(characters)))])
				}
				if whole && !slices.Contains(v.Values, s) {
					v.Values = append(v.Values, s)
				}
			}
			for id, s := range v.Values {
				v.Reverse[s] = int32(id)
			}
			var models []*Tokenizer
			for _, p := range []wordPattern{qwenWords, llamaWords, deepSeekWords, tekkenWords} {
				tok := pieceTokenizer(v, p)
				tok.ignoreMerges, tok.maxTokenBytes = whole, 12
				models = append(models, tok)
			}
			var text strings.Builder
			for text.Len() < 2000 {
				for range 1 + rng.IntN(16) {
					text.WriteString(string([]rune(characters)[rng.IntN(len([]rune(characters)))]))
				}
				// DeepSeek ends a word at é only if it starts with punctuation.
				text.WriteString([]string{" ", ".", " .", "\n", "1", "é"}[min(rng.IntN(30)/5, 5-rng.IntN(2))])
			}
			checkCachedWords(t, models, text.String())
			// One word can have more cuts than a batch can hold.
			checkCachedWords(t, models, strings.Repeat(characters, 300))

			// Make sure that both outcomes are tested.
			left, right := []byte(characters[:3]), []byte(characters[3:])
			if canCut(left[2], right[0]) {
				x := binary.LittleEndian.Uint64(slices.Concat([]byte{0}, left, right[:3], []byte{0}))
				if models[0].pieces.joins.has(x) == 0 {
					cached++
				} else {
					uncut++
				}
			}
		}
		if cached == 0 || uncut == 0 {
			t.Errorf("%s: cut %d times and kept %d together", characters, cached, uncut)
		}
	}
}

func TestRepeatedCuts(t *testing.T) {
	// Every cut in this run makes the next one possible. Starting over after each
	// cut would take minutes.
	v := &Vocabulary{}
	for i := range v.byteIDs {
		v.byteIDs[i] = int32(i)
		v.Values = append(v.Values, string([]byte{byte(i)}))
	}
	v.Values = append(v.Values, "\xfe\xff\xff\xff\xff\xff")
	text := strings.Repeat("\xff", 1<<20)
	if got := pieceTokenizer(v, qwenWords).encodePieces(encodeInput{text: text}, nil); len(got) != len(text) {
		t.Fatalf("got %d IDs for %d bytes", len(got), len(text))
	}
}

func TestAliasedIDs(t *testing.T) {
	// A second spelling can hide where merges join text. Spellings load in
	// random order.
	for range 8 {
		tok := loadTestTokenizer(t, []byte(`{"model":{"type":"BPE","vocab":{"a":0,"B":1,"aB":2,"zz":2,"Ġ":3},"merges":["a B"]},
			"pre_tokenizer":{"type":"Split","behavior":"Isolated","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}}`))
		if got, want := tok.Encode(strings.Repeat("aB  ", 100), false), slices.Repeat([]int32{2, 3, 3}, 100); !slices.Equal(got, want) {
			t.Fatalf("got %v", got)
		}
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
	long := tok.pieces.tables.Load().long
	at, _ := longSlot(maphash.String(tok.pieces.seed, word), uint64(len(long)))
	if long[at].ready.Load() == 0 {
		t.Fatal("word never reached the long cache")
	}
}

func TestAddedTokenWhitespace(t *testing.T) {
	// Workers must not split the text inside an added token.
	for _, token := range []string{"a b", "a\tb", "a\nb"} {
		tok := pieceTokenizers()[3]
		tok.specialTokens = map[string]int32{token: 1 << 20}
		tok.specialTokenMatcher.add(token, token, addedTokenOptions{})
		tok.prepare()
		got := tok.Encode(strings.Repeat(token, 10000), false)
		if want := slices.Repeat([]int32{1 << 20}, 10000); !slices.Equal(got, want) {
			t.Fatalf("split through added token %q", token)
		}
	}
}
