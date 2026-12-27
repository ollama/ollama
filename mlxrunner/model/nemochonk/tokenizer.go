package nemochonk

import (
	"fmt"

	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func loadTokenizer(root *model.Root, cfg *Config) (*tokenizer.Tokenizer, error) {
	data, err := root.Manifest.ReadConfig("tekken.json")
	if err != nil {
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}
	tok, err := tokenizer.LoadTekken(data)
	if err != nil {
		return nil, err
	}
	if tok.VocabSize() != int(cfg.VocabSize) {
		return nil, fmt.Errorf("tokenizer vocabulary size %d does not match the model's %d", tok.VocabSize(), cfg.VocabSize)
	}
	return tok, nil
}
