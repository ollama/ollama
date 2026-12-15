package qwen4_exp

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestLoadTokenizer(t *testing.T) {
	const (
		rootTokenizer   = `{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}`
		compatTokenizer = `{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}`
	)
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
		name      string
		layers    map[string]string
		wantVocab int
		wantErr   bool
	}{
		{name: "root tokenizer", layers: map[string]string{"tokenizer.json": rootTokenizer, compatTokenizerPath: compatTokenizer}, wantVocab: 1},
		{name: "compat tokenizer without a root one", layers: map[string]string{compatTokenizerPath: compatTokenizer}, wantVocab: 2},
		{name: "no tokenizer", layers: map[string]string{"generation_config.json": `{}`}, wantErr: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			tok, err := loadTokenizer(newRoot(t, tt.layers), []byte(`{}`))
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
