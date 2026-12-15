
package create

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/ollama/ollama/fs/safetensors"
)

// Clef's config and shard index describe only its backbone. RENDERER clef adds
// the joint head and normalizes the output architecture without changing source files.
func prepareClefInventory(inv Inventory) (Inventory, error) {
	const expectedArchitecture = "Qwen3_5ForConditionalGeneration"

	if architecture := inv.Config.Architecture(); architecture != expectedArchitecture {
		return Inventory{}, fmt.Errorf(
			"unsupported Clef backbone %q",
			architecture,
		)
	}

	var backbone struct {
		TextConfig struct {
			HiddenSize int `json:"hidden_size"`
		} `json:"text_config"`
	}

	if err := json.Unmarshal(inv.RawConfig, &backbone); err != nil {
		return Inventory{}, err
	}

	var cfg struct {
		HiddenSize    int `json:"hidden_size"`
		Width         int `json:"width"`
		RoutingLayers int `json:"routing_layers"`
		Layers        int `json:"layers"`
		Heads         int `json:"heads"`
		Feedforward   int `json:"feedforward"`
	}

	configPath := filepath.Join(inv.Dir, "joint_head_config.json")

	data, err := os.ReadFile(configPath)
	if err != nil {
		return Inventory{}, fmt.Errorf("read Clef joint head config: %w", err)
	}

	if err := json.Unmarshal(data, &cfg); err != nil {
		return Inventory{}, fmt.Errorf("parse Clef joint head config: %w", err)
	}

	validConfig :=
		cfg.HiddenSize > 0 &&
			cfg.HiddenSize == backbone.TextConfig.HiddenSize &&
			cfg.Width > 0 &&
			cfg.Heads > 0 &&
			cfg.Width%cfg.Heads == 0 &&
			cfg.Feedforward > 0 &&
			cfg.Layers >= 1 && cfg.Layers <= 16 &&
			cfg.RoutingLayers >= 1 && cfg.RoutingLayers <= 16

	if !validConfig {
		return Inventory{}, fmt.Errorf(
			"invalid Clef joint head configuration for backbone",
		)
	}

	// Open the joint head safetensors file.
	headPath := filepath.Join(inv.Dir, "joint_head.safetensors")

	head, err := safetensors.OpenForExtraction(headPath)
	if err != nil {
		return Inventory{}, fmt.Errorf("read Clef joint head: %w", err)
	}
	defer head.Close()

	// Validate required tensors and their shapes.
	requiredTensors := map[string][]int32{
		"memory_projection.weight": {
			int32(cfg.Width),
			int32(cfg.HiddenSize),
		},
		"type_embedding.weight": {
			3,
			int32(cfg.Width),
		},
	}

	for name, expectedShape := range requiredTensors {
		tensor, err := head.GetTensor(name)

		if err != nil || !slices.Equal(tensor.Shape, expectedShape) {
			return Inventory{}, fmt.Errorf(
				"Clef joint head requires %s with shape %v",
				name,
				expectedShape,
			)
		}
	}

	// Add joint head tensors to the inventory.
	for _, name := range head.ListTensors() {
		// Prevent joint head tensors from overwriting backbone tensors.
		if existing, exists := inv.Tensors[name]; exists &&
			existing.File != "joint_head.safetensors" {
			return Inventory{}, fmt.Errorf(
				"Clef head duplicates backbone tensor %q",
				name,
			)
		}

		tensor, err := head.GetTensor(name)
		if err != nil {
			return Inventory{}, fmt.Errorf(
				"read Clef head tensor %s: %w",
				name,
				err,
			)
		}

		inv.Tensors[name] = SourceTensor{
			Name:  name,
			Dtype: tensor.Dtype,
			Shape: tensor.Shape,
			File:  "joint_head.safetensors",
		}
	}

	var output map[string]json.RawMessage

	if err := json.Unmarshal(inv.RawConfig, &output); err != nil {
		return Inventory{}, err
	}

	output["architectures"] = json.RawMessage(`["ClefForDecision"]`)

	inv.RawConfig, err = json.Marshal(output)
	if err != nil {
		return Inventory{}, err
	}

	inv.Config.Architectures = []string{"ClefForDecision"}

	return inv, nil
}
