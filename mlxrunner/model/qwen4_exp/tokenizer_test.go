package qwen4_exp

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestLoadTokenizer(t *testing.T) {
	const (
		rootTokenizer   = `{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}`
		compatTokenizer = `{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}`
		nativeConfig    = `{"added_tokens_decoder":{"256":{"content":"<|im_start|>"},"257":{"content":"<|im_end|>"},"258":{"content":"<think>"},"259":{"content":"</think>"}}}`
	)
	var ranks strings.Builder
	for i := range 256 {
		fmt.Fprintf(&ranks, "%s %d\n", base64.StdEncoding.EncodeToString([]byte{byte(i)}), i)
	}
	nativeTokenizer, err := json.Marshal(map[string][]byte{"ranks": []byte(ranks.String())})
	if err != nil {
		t.Fatal(err)
	}
	newRoot := func(t *testing.T, layers map[string]string) *model.Root {
		t.Helper()
		root := &model.Root{Manifest: &manifest.Manifest{}}
		for name, data := range layers {
			layer, err := manifest.NewLayer(strings.NewReader(data), manifest.MediaTypeImageJSON)
			if err != nil {
				t.Fatal(err)
			}
			layer.Name = name
			root.Manifest.Layers = append(root.Manifest.Layers, layer)
		}
		return root
	}

	for _, tt := range []struct {
		name            string
		layers          map[string]string
		checkpointVocab int
		wantVocab       int
		wantErr         bool
	}{
		{name: "root tokenizer", layers: map[string]string{"tokenizer.json": rootTokenizer, compatTokenizerPath: compatTokenizer, "tiktoken.json": `{}`}, checkpointVocab: 2, wantVocab: 1},
		{name: "compat tokenizer without a root one", layers: map[string]string{compatTokenizerPath: compatTokenizer, "tiktoken.json": `{}`}, checkpointVocab: 3, wantVocab: 2},
		{
			name: "native tokenizer",
			layers: map[string]string{
				"tiktoken.json":         string(nativeTokenizer),
				"tokenizer_config.json": nativeConfig,
			},
			checkpointVocab: 256 + 276,
			wantVocab:       256 + 276,
		},
		{
			name: "native tokenizer missing a role marker",
			layers: map[string]string{
				"tiktoken.json":         string(nativeTokenizer),
				"tokenizer_config.json": strings.Replace(nativeConfig, `"256":{"content":"<|im_start|>"},`, "", 1),
			},
			checkpointVocab: 256 + 276,
			wantErr:         true,
		},
		{name: "no tokenizer", layers: map[string]string{"generation_config.json": `{}`}, wantErr: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			tok, err := loadTokenizer(newRoot(t, tt.layers), []byte(`{}`), tt.checkpointVocab)
			if tt.wantErr {
				if err == nil {
					t.Fatal("loaded a tokenizer from a manifest without one")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := tok.VocabSize(); got != tt.wantVocab {
				t.Fatalf("vocab size = %d, want %d", got, tt.wantVocab)
			}
		})
	}
}
