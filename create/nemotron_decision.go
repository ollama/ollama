package create

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/ollama/ollama/mlxrunner/model/nemotrondecision"
)

// The scorer renders this trained template natively, not arbitrary Jinja.
//
//go:embed testdata/nemotron_decision_template.jinja
var nemotronDecisionTemplate []byte

func nemotronDecisionConfig(inv Inventory) (json.RawMessage, error) {
	template, err := os.ReadFile(filepath.Join(inv.Dir, "decision_template.jinja"))
	if err != nil {
		return nil, err
	}
	if !bytes.Equal(bytes.TrimSpace(template), bytes.TrimSpace(nemotronDecisionTemplate)) {
		return nil, fmt.Errorf("unsupported Nemotron decision_template.jinja")
	}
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
