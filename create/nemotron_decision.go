package create

import (
	"encoding/json"
	"os"
	"path/filepath"

	"github.com/ollama/ollama/mlxrunner/model/nemotrondecision"
)

func nemotronDecisionConfig(inv Inventory) (json.RawMessage, error) {
	sidecar, err := os.ReadFile(filepath.Join(inv.Dir, "decision.json"))
	if err != nil {
		return nil, err
	}
	limit, err := nemotrondecision.ContextLength(inv.RawConfig, sidecar)
	if err != nil {
		return nil, err
	}
	// Show the trained decision limit, not the longer backbone context.
	var cfg map[string]json.RawMessage
	if err := json.Unmarshal(inv.RawConfig, &cfg); err != nil {
		return nil, err
	}
	cfg["max_position_embeddings"], err = json.Marshal(limit)
	if err != nil {
		return nil, err
	}
	return json.Marshal(cfg)
}
