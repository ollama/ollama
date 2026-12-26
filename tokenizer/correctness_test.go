package tokenizer

import (
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
)

func TestEncodeRoundtripMiniLlama(t *testing.T) {
	tok := loadTestTokenizer(t, miniLlamaBytes(t))

	inputs := []string{
		"",
		"hello",
		"hello world",
		" hello  world ",
		"don't we'll they're",
		"1234567890",
		"こんにちは世界",
		"Hello 世界",
		"func main() {}",
		"<|begin_of_text|>system\nYou are concise.<|end_of_text|>",
		strings.Repeat("The quick brown fox jumps over the lazy dog. ", 32),
	}

	for _, input := range inputs {
		ids := tok.Encode(input, false)
		got := tok.Decode(ids)
		if got != input {
			t.Fatalf("roundtrip mismatch for %q: got %q", input, got)
		}
	}
}

func TestDecodeMixedByteAndLiteralTokens(t *testing.T) {
	tok, err := LoadFromBytes([]byte(`{
		"model":{"type":"BPE","vocab":{"a":0,"Ã":1,"©":2},"merges":[]},
		"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
		"added_tokens":[
			{"id":3,"content":"｜DSML｜","special":true},
			{"id":4,"content":"Ġword","special":false}
		]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if got, want := tok.Decode([]int32{0, 3, 1, 2, 4}), "a｜DSML｜é word"; got != want {
		t.Fatalf("Decode = %q, want %q", got, want)
	}
}

func TestSplitBySpecialTokensGreedyLongest(t *testing.T) {
	data := []byte(`{
		"model": {
			"type": "BPE",
			"vocab": {"a": 0, "b": 1},
			"merges": []
		},
		"added_tokens": [
			{"id": 2, "content": "<tag>", "special": true},
			{"id": 3, "content": "<tag>x", "special": true},
			{"id": 4, "content": "[<tag>]", "special": true},
			{"id": 5, "content": "[", "special": true},
			{"id": 6, "content": "<tag>y!", "special": true},
			{"id": 7, "content": "<tag>\u0000", "special": true}
		]
	}`)

	tok, err := LoadFromBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	for _, input := range []struct {
		text string
		want []encodeChunk
	}{
		{"a<tag>xb", []encodeChunk{{text: "a"}, {text: "<tag>x", isSpecial: true}, {text: "b"}}},
		{"<tag>x<tag>", []encodeChunk{{text: "<tag>x", isSpecial: true}, {text: "<tag>", isSpecial: true}}},
		{"<tag>y!<tag>\x00", []encodeChunk{{text: "<tag>y!", isSpecial: true}, {text: "<tag>\x00", isSpecial: true}}},
		{"<tag>y?", []encodeChunk{{text: "<tag>", isSpecial: true}, {text: "y?"}}},
		{"a<tag><tag>xb", []encodeChunk{{text: "a"}, {text: "<tag>", isSpecial: true}, {text: "<tag>x", isSpecial: true}, {text: "b"}}},
		{"a<tag", []encodeChunk{{text: "a<tag"}}},
		{"<<tag>x", []encodeChunk{{text: "<"}, {text: "<tag>x", isSpecial: true}}},
		{"a[<tag>][b", []encodeChunk{{text: "a"}, {text: "[<tag>]", isSpecial: true}, {text: "[", isSpecial: true}, {text: "b"}}},
		{"<<<[", []encodeChunk{{text: "<<<"}, {text: "[", isSpecial: true}}},
		{"<tag><ta", []encodeChunk{{text: "<tag>", isSpecial: true}, {text: "<ta"}}},
		{strings.Repeat("a<tag>x", 800), slices.Repeat([]encodeChunk{{text: "a"}, {text: "<tag>x", isSpecial: true}}, 800)},
		{"", nil},
	} {
		if got := slices.Collect(tok.specialTokenMatcher.split(input.text, false)); !slices.Equal(got, input.want) {
			t.Errorf("split(%q) = %v, want %v", input.text, got, input.want)
		}
	}
}

func TestEncodeDeterministicAcrossGOMAXPROCS(t *testing.T) {
	tok := loadTestTokenizer(t, miniLlamaBytes(t))

	prev := runtime.GOMAXPROCS(0)
	defer runtime.GOMAXPROCS(prev)

	for _, tc := range []struct {
		name, text string
	}{
		{"ASCII", strings.Repeat("The quick brown fox jumps over the lazy dog. ", 640)},
		{"Unicode and special tokens", strings.Repeat("e\u0301日本😀<|end_of_text|>", 640)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runtime.GOMAXPROCS(1)
			seq := tok.Encode(tc.text, false)

			runtime.GOMAXPROCS(max(2, prev))
			par := tok.Encode(tc.text, false)

			if !slices.Equal(seq, par) {
				t.Fatalf("encode mismatch between sequential and parallel paths: seq=%d par=%d", len(seq), len(par))
			}
		})
	}
}

func FuzzAddedTokenMatcher(f *testing.F) {
	var matcher addedTokenMatcher
	for _, token := range []string{"<tag>", "<tag>x", "éé", "\x00"} {
		matcher.add(token, token, addedTokenOptions{})
	}
	for _, input := range []string{"", "plain", "a<tag>xb", "<tag>x<tag>", "<<tag", "aééa", "\xff<tag>\x00"} {
		f.Add(input)
	}
	f.Fuzz(func(t *testing.T, input string) {
		remaining := input
		for part := range matcher.split(input, false) {
			if part.text == "" || !strings.HasPrefix(remaining, part.text) {
				t.Fatalf("split(%q) changed or inserted text: %q", input, part.text)
			}
			remaining = remaining[len(part.text):]
		}
		if remaining != "" {
			t.Fatalf("split(%q) dropped suffix %q", input, remaining)
		}
	})
}

func TestDecodePieces(t *testing.T) {
	for _, tc := range []struct {
		name, model string
		ids         []int32
		want        string
	}{
		{
			"GGML byte level",
			`{"model":{"type":"BPE","vocab":{"Ġ":0,"Ã":1,"©":2,"Ā":3,"Ċ":4}},"added_tokens":[{"id":9,"content":"<end>"}]}`,
			[]int32{-1, 0, 1, 2, 3, 4, 8, 9, 10},
			" é\n<end>",
		},
		{
			"ByteLevel sequence",
			`{"model":{"type":"BPE","vocab":{"Ā":0,"Ġa":1}},
			  "decoder":{"type":"Sequence","decoders":[{"type":"ByteLevel"}]}}`,
			[]int32{0, 1},
			"\x00 a",
		},
		{
			"literal markers outside byte alphabet",
			`{"decoder":{"type":"ByteLevel"},
			  "model":{"type":"BPE","vocab":{"Ā":0,"Ġa":1}},
			  "added_tokens":[{"id":2,"content":"〈|UNK|〉","special":true},{"id":3,"content":"Ġ〈你好〉"},{"id":4,"content":" Ġ"}]}`,
			[]int32{0, 1, 2, 3, 4},
			"\x00 a〈|UNK|〉Ġ〈你好〉 Ġ",
		},
		{
			"SentencePiece",
			`{"model":{"type":"BPE","vocab":{"▁a▁":0,"<0xC3>":1,"<0xA9>":2,"<0x00>":3,"<0xGG>":4}},
			  "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"never","split":false}}`,
			[]int32{0, 1, 2, 3, 4},
			" a é\x00<0xGG>",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tok, err := LoadFromBytes([]byte(tc.model))
			if err != nil {
				t.Fatal(err)
			}
			if got := tok.Decode(tc.ids); got != tc.want {
				t.Errorf("Decode(%v) = %q, want %q", tc.ids, got, tc.want)
			}
			var stream strings.Builder
			for _, id := range tc.ids {
				stream.WriteString(tok.Decode([]int32{id}))
			}
			if got := stream.String(); got != tc.want {
				t.Errorf("single-token Decode = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestEncodeBytesAndBOS(t *testing.T) {
	tok, err := LoadFromBytesWithConfig(miniLlamaBytes(t), &TokenizerConfig{
		GenerationConfigJSON: []byte(`{"bos_token_id":128000}`),
	})
	if err != nil {
		t.Fatal(err)
	}

	// Exercise all bytes, including malformed UTF-8, on either side of
	// the parallel threshold.
	var data [256]byte
	for i := range data {
		data[i] = byte(i)
	}
	for _, n := range []int{0, 1, 64} {
		text := strings.Repeat(string(data[:])+"<|end_of_text|>", n)
		plain := tok.Encode(text, false)
		if n == 0 && plain != nil {
			t.Error("empty input should return nil")
		}
		withBOS := tok.Encode(text, true)
		if len(withBOS) != len(plain)+1 || withBOS[0] != tok.BOS() || !slices.Equal(withBOS[1:], plain) {
			t.Errorf("Encode did not prepend exactly one BOS for %d bytes", len(text))
		}
		if got := tok.Decode(plain); got != text {
			t.Errorf("byte round-trip failed for %d bytes", len(text))
		}
	}
}

func TestEncodeBatchBoundaries(t *testing.T) {
	prev := runtime.GOMAXPROCS(2)
	defer runtime.GOMAXPROCS(prev)
	tok := loadTestTokenizer(t, []byte(`{
		"model":{"type":"BPE","vocab":{"a":0,"b":1}},
		"added_tokens":[{"id":2,"content":"<x>","special":true}]
	}`))
	tok.vocab.BOS = 3
	for _, n := range []int{encodeBatchChunks/2 - 1, encodeBatchChunks / 2, encodeBatchChunks + 1} {
		// Each repetition produces two pieces. Preserve order across
		// batches and prepend the BOS only once, including a short tail.
		text := strings.Repeat("a<x>", n) + "b"
		want := append([]int32{3}, slices.Repeat([]int32{0, 2}, n)...)
		want = append(want, 1)
		if got := tok.Encode(text, true); !slices.Equal(got, want) {
			t.Errorf("batching changed the token IDs for %d repetitions", n)
		}
	}
}

func TestEncodeAllocs(t *testing.T) {
	tok := loadLlama32FromGGMLFixture(t)
	// AllocsPerRun uses one CPU. Streaming ordinary words should only need
	// the caller's output slice, regardless of how many words are encoded.
	for _, text := range []string{"Hello world", strings.Repeat("Hello world ", 512)} {
		if allocs := testing.AllocsPerRun(20, func() {
			tok.Encode(text, false)
		}); allocs > 1 {
			t.Errorf("Encode on %d bytes allocated %g times", len(text), allocs)
		}
	}
}

func TestEncodeConcurrent(t *testing.T) {
	tok := loadTestTokenizer(t, miniLlamaBytes(t))
	inputs := []string{
		"short", strings.Repeat("abc", 2000),
		strings.Repeat("Hello, 世界! <|end_of_text|>\n", 400),
		strings.Repeat("func main() {}\n", 1400),
	}
	want := make([][]int32, len(inputs))
	for i, text := range inputs {
		want[i] = slices.Clone(tok.Encode(text, false))
	}
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			for j := range 12 {
				k := (i + j) % len(inputs)
				got := tok.Encode(inputs[k], true) // No BOS configured.
				if !slices.Equal(got, want[k]) {
					t.Errorf("caller %d got incorrect IDs on iteration %d", i, j)
					return
				}
				// The result must never alias a worker's scratch space.
				clear(got)
			}
		})
	}
	wg.Wait()
}
