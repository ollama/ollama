package tokenizer_test

import (
	"crypto/sha256"
	"fmt"
	"io"
	"net/http"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/ollama/ollama/tokenizer"
)

func BenchmarkTokenizerReference(b *testing.B) {
	source, err := os.ReadFile("../server/routes.go")
	if err != nil {
		b.Fatal(err)
	}
	for _, model := range []struct{ name, special string }{
		{"mistral-5-nano", "<unk>"},
		{"deepseek-v4.1-flash", "<｜begin▁of▁sentence｜>"},
		{"qwen3.5:0.8b-mxfp8", "<|endoftext|>"},
		{"qwen3.8:27b-nvfp4", "<|endoftext|>"},
		{"gemma4:e2b-nvfp4", "<pad>"},
		{"nemotron-3.5-lightning:30b-a3b-nvfp4", "<unk>"},
		{"muse-glimmer:30b-nvfp4", "<|begin_of_text|>"},
	} {
		b.Run(model.name, func(b *testing.B) {
			var data []byte
			switch model.name {
			case "mistral-5-nano":
				// Use the tokenizer.json conversion of Mistral's Tekken vocabulary.
				data = loadHuggingFaceTokenizer(b, "botdevhq/Mistral-5-Nano-95B-MLX-Lossless", "faa3a23d60f163830ad79b92947ae7b60d36304b",
					"d995d0952ec4b6fb743eba4c9f8971541b15b94d989013bf4a5c06744a83bf27")
			case "deepseek-v4.1-flash":
				data = loadHuggingFaceTokenizer(b, "deepseek-ai/DeepSeek-V4.1-Flash", "314113f8a7dadb388215396ba5fbee2c610a04d6",
					"c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b")
			default:
				data = loadTokenizerReference(b, model.name)
			}
			tok, err := tokenizer.LoadFromBytes(data)
			if err != nil {
				b.Fatal(err)
			}
			if _, ok := tok.GetSpecialToken(model.special); !ok {
				b.Fatalf("missing special token %q", model.special)
			}
			b.Run("load", func(b *testing.B) {
				b.ReportAllocs()
				b.SetBytes(int64(len(data)))
				for b.Loop() {
					if _, err := tokenizer.LoadFromBytes(data); err != nil {
						b.Fatal(err)
					}
				}
			})
			for _, input := range []struct {
				name string
				text string
			}{
				{"short", "The quick brown fox jumps over the lazy dog. "},
				{"mixed", strings.Repeat("Hi! 中文 e\u0301 1234 Another test with some code...\n    sum(a,b); 🚀\n", 32)},
				{"source", string(source)},
				{"270KB", strings.Repeat("The quick brown fox jumps over the lazy dog. ", 6000)},
				{"whitespace", strings.Repeat(" ", 64<<10)},
				{"digits", strings.Repeat("1", 16<<10)},
				{"special100", strings.Repeat("x"+model.special, 100)},
				{"special800", strings.Repeat("x"+model.special, 800)},
			} {
				b.Run(input.name, func(b *testing.B) {
					b.ReportAllocs()
					b.SetBytes(int64(len(input.text)))
					var ids []int32
					for b.Loop() {
						ids = tok.Encode(input.text, false)
					}
					if len(ids) == 0 {
						b.Fatal("encoding produced no tokens")
					}
					b.ReportMetric(float64(len(ids)), "tokens/op")
					if os.Getenv("VERIFY_TOKENIZERS") != "" {
						benchmarkPython(b, data, input.text, ids)
					}
				})
				for _, callers := range slices.Compact([]int{4, runtime.GOMAXPROCS(0)}) {
					b.Run(fmt.Sprintf("concurrent/%s/%d", input.name, callers), func(b *testing.B) {
						benchmarkConcurrent(b, tok, input.text, callers)
					})
				}
			}
		})
	}
}

// Keep GOMAXPROCS fixed so a small batch and a full load exercise the same
// CPU budget. Divide b.N requests among callers sharing the tokenizer.
func benchmarkConcurrent(b *testing.B, tok *tokenizer.Tokenizer, text string, callers int) {
	b.ReportAllocs()
	b.SetBytes(int64(len(text)))
	want := tok.Encode(text, false)
	results := make([][]int32, min(callers, b.N))
	var wg sync.WaitGroup
	b.ResetTimer()
	for i := range results {
		wg.Go(func() {
			var ids []int32
			for j := i; j < b.N; j += callers {
				ids = tok.Encode(text, false)
			}
			results[i] = ids
		})
	}
	wg.Wait()
	b.StopTimer()
	for _, ids := range results {
		compareReference(b, "token", ids, want)
	}
}

// Some models have no tokenizer.json layer in the Ollama registry. Fetch only
// the pinned tokenizer for opt-in benchmarks and keep it in memory.
func loadHuggingFaceTokenizer(b *testing.B, repo, revision, digest string) []byte {
	b.Helper()
	if os.Getenv("FETCH_TOKENIZERS") == "" && os.Getenv("VERIFY_TOKENIZERS") == "" {
		b.Skip("set FETCH_TOKENIZERS=1 to download tokenizer data only")
	}
	url := "https://huggingface.co/" + repo + "/resolve/" + revision + "/tokenizer.json"
	req, err := http.NewRequestWithContext(b.Context(), http.MethodGet, url, nil)
	if err != nil {
		b.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		b.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b.Fatalf("fetch %s tokenizer: %s", repo, resp.Status)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		b.Fatal(err)
	}
	if fmt.Sprintf("%x", sha256.Sum256(data)) != digest {
		b.Fatalf("unexpected tokenizer digest for %s", repo)
	}
	return data
}

// Run after b.Loop stops the Go timer. Python times only encoding and ID
// extraction, excluding process startup, model loading and JSON transfer.
func benchmarkPython(b *testing.B, data []byte, text string, ids []int32) {
	b.Helper()
	const script = `
import timeit
text = json.load(sys.stdin)
ids = encode(text)
count, seconds = timeit.Timer(lambda: encode(text)).autorange()
print(json.dumps({"ids": ids, "ns": seconds * 1e9 / count}))
`
	var result struct {
		IDs []int32 `json:"ids"`
		NS  float64 `json:"ns"`
	}
	runReference(b, data, huggingFaceSetup+script, text, &result)
	compareReference(b, "token", ids, result.IDs)
	b.ReportMetric(result.NS, "hf-ns/op")
}
