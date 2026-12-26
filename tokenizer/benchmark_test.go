package tokenizer

import (
	"os"
	"strings"
	"sync"
	"testing"
)

const benchmarkSentencePieceJSON = `{
  "model": {
    "type": "BPE",
    "vocab": {
      "\u2581": 0,
      "h": 1,
      "e": 2,
      "l": 3,
      "o": 4,
      "w": 5,
      "r": 6,
      "d": 7,
      "<0x0A>": 8
    },
    "merges": []
  },
  "decoder": {
    "type": "Sequence",
    "decoders": [
      {
        "type": "Replace",
        "pattern": {
          "String": "\u2581"
        }
      }
    ]
  },
  "added_tokens": []
}`

func miniLlamaBytes(tb testing.TB) []byte {
	tb.Helper()
	data, err := os.ReadFile("testdata/mini_llama.json")
	if err != nil {
		tb.Fatal(err)
	}
	return data
}

func loadTestTokenizer(tb testing.TB, data []byte) *Tokenizer {
	tb.Helper()
	tok, err := LoadFromBytes(data)
	if err != nil {
		tb.Fatal(err)
	}
	return tok
}

func BenchmarkTokenizerEncodeBPE(b *testing.B) {
	tok := loadTestTokenizer(b, miniLlamaBytes(b))

	inputs := []struct {
		name string
		text string
	}{
		{name: "short", text: "Hello, world!"},
		{name: "medium", text: strings.Repeat("The quick brown fox jumps over the lazy dog. ", 16)},
		{name: "long_sequential", text: strings.Repeat("The quick brown fox jumps over the lazy dog. ", 80)},
		{name: "long_parallel", text: strings.Repeat("The quick brown fox jumps over the lazy dog. ", 160)},
		{name: "huge_parallel", text: strings.Repeat("The quick brown fox jumps over the lazy dog. ", 640)},
		{name: "special_tokens", text: "<|begin_of_text|>system\nYou are concise.<|end_of_text|>"},
	}

	for _, input := range inputs {
		b.Run(input.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(input.text)))
			for b.Loop() {
				tok.Encode(input.text, false)
			}
		})
	}
}

// Exercise ranked merges with the full vocabulary, including pieces that
// are uncommon in the small round-trip fixture.
func BenchmarkTokenizerLlama32(b *testing.B) {
	tok := loadLlama32FromGGMLFixture(b)
	for _, input := range []struct{ name, text string }{
		{"chat", "<|begin_of_text|>What's the weather in São Paulo today?<|end_of_text|>"},
		{"code", strings.Repeat("func sum(a, b int) int {\n\treturn a + b // 1234567\n}\n", 160)},
		{"unicode", strings.Repeat("Hello 世界!  नमस्ते, café 👋🏽\r\n", 40)},
		{"single_piece", strings.Repeat("abc", 2048)},
		{"whitespace", strings.Repeat(" ", 256<<10)},
		{"digits", strings.Repeat("1", 256<<10)},
	} {
		b.Run(input.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(input.text)))
			for b.Loop() {
				tok.Encode(input.text, false)
			}
		})
	}
}

// Include the cost of an empty cache shared by four concurrent requests.
func BenchmarkTokenizerColdChat(b *testing.B) {
	tok := loadLlama32FromGGMLFixture(b)
	prompts := []string{
		"How do I handle a missing value in this Go expression?",
		"Suggest a short name for the number of active threads.",
		"Translate this sentence into Japanese and French.",
		"What's the weather in São Paulo today?",
	}
	b.ReportAllocs()
	for b.Loop() {
		tok.pieces.tables.Store(newPieceTables())
		var wg sync.WaitGroup
		for _, prompt := range prompts {
			wg.Go(func() {
				tok.EncodeSegments([]Segment{{Text: "<|begin_of_text|>"}, {Text: prompt, Literal: true}}, false)
			})
		}
		wg.Wait()
	}
}

// Measure concurrent lookups in a populated cache without model downloads.
func BenchmarkTokenizerWarmCode(b *testing.B) {
	tok := loadLlama32FromGGMLFixture(b)
	source, err := os.ReadFile("../server/routes.go")
	if err != nil {
		b.Fatal(err)
	}
	text := string(source)
	tok.pieces.tables.Store(makePieceTables(fullPairs))
	tok.Encode(text, false)
	b.SetBytes(int64(len(text)))
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			tok.Encode(text, false)
		}
	})
}

func BenchmarkTokenizerDecodeBPE(b *testing.B) {
	tok := loadTestTokenizer(b, miniLlamaBytes(b))

	inputs := []struct {
		name string
		text string
	}{
		{name: "single", text: " "},
		{name: "medium", text: strings.Repeat("The quick brown fox jumps over the lazy dog. ", 16)},
		{name: "long", text: strings.Repeat("The quick brown fox jumps over the lazy dog. ", 160)},
	}

	for _, input := range inputs {
		ids := tok.Encode(input.text, false)
		b.Run(input.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(input.text)))
			for b.Loop() {
				tok.Decode(ids)
			}
		})
	}
}

func BenchmarkTokenizerLoadFromBytes(b *testing.B) {
	data := miniLlamaBytes(b)

	config := &TokenizerConfig{
		TokenizerConfigJSON: []byte(`{
			"bos_token": {"content": "<|begin_of_text|>"},
			"eos_token": {"content": "<|end_of_text|>"},
			"add_bos_token": true
		}`),
		GenerationConfigJSON: []byte(`{"bos_token_id": 128000, "eos_token_id": 128001}`),
	}

	b.Run("without_config", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(data)))
		for b.Loop() {
			_, err := LoadFromBytes(data)
			if err != nil {
				b.Fatalf("LoadFromBytes failed: %v", err)
			}
		}
	})

	b.Run("with_config", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(data)))
		for b.Loop() {
			_, err := LoadFromBytesWithConfig(data, config)
			if err != nil {
				b.Fatalf("LoadFromBytesWithConfig failed: %v", err)
			}
		}
	})
}

func BenchmarkTokenizerEncodeSentencePiece(b *testing.B) {
	tok := loadTestTokenizer(b, []byte(benchmarkSentencePieceJSON))
	text := strings.Repeat("hello world\n", 64)

	b.ReportAllocs()
	b.SetBytes(int64(len(text)))
	for b.Loop() {
		tok.Encode(text, false)
	}
}

func BenchmarkTokenizerDecodeSentencePiece(b *testing.B) {
	tok := loadTestTokenizer(b, []byte(benchmarkSentencePieceJSON))
	text := strings.Repeat("hello world\n", 64)
	ids := tok.Encode(text, false)

	b.ReportAllocs()
	b.SetBytes(int64(len(text)))
	for b.Loop() {
		tok.Decode(ids)
	}
}
