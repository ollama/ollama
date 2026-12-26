package gguf_test

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

// Qwen-sized tokenizer: 151,936 tokens, 151,387 merges.
func writeBigTokenizerFile(b *testing.B) string {
	b.Helper()
	tokens := make([]string, 151936)
	for i := range tokens {
		tokens[i] = fmt.Sprintf("tok%d", i)
	}
	merges := make([]string, 151387)
	for i := range merges {
		merges[i] = fmt.Sprintf("Ġa%d b%d", i, i)
	}
	p := filepath.Join(b.TempDir(), "big.gguf")
	f, err := os.Create(p)
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	kv := gguftest.KV{
		"general.architecture":  "llama",
		"llama.block_count":     uint32(1),
		"tokenizer.ggml.tokens": tokens,
		"tokenizer.ggml.merges": merges,
	}
	tensors := []*gguftest.Tensor{{
		Name: "token_embd.weight", Type: gguf.TensorTypeF32,
		Shape: []uint64{2, 3}, WriterTo: bytes.NewBuffer(make([]byte, 4*2*3)),
	}}
	if err := gguftest.Write(f, kv, tensors); err != nil {
		b.Fatal(err)
	}
	return p
}

func BenchmarkReadModelSkipTokenizer(b *testing.B) {
	p := writeBigTokenizerFile(b)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := gguf.ReadModel(p, 1024); err != nil {
			b.Fatal(err)
		}
	}
}
