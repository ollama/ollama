package create

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/ollama/ollama/fs/safetensors"
)

// Clef's config and shard index describe only its backbone. RENDERER clef adds
// the joint head and normalizes the output architecture without changing source files.
func prepareClefInventory(inv Inventory) (Inventory, error) {
	var architecture string
	switch inv.Config.Architecture() {
	case "Qwen3_5ForConditionalGeneration":
		architecture = "ClefForDecision"
	case "Qwen4MoeForConditionalGeneration":
		architecture = "Clef2ForDecision"
	default:
		return Inventory{}, fmt.Errorf("unsupported Clef backbone %q", inv.Config.Architecture())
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
	data, err := os.ReadFile(filepath.Join(inv.Dir, "joint_head_config.json"))
	if err != nil {
		return Inventory{}, fmt.Errorf("read Clef joint head config: %w", err)
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Inventory{}, fmt.Errorf("parse Clef joint head config: %w", err)
	}
	if cfg.HiddenSize <= 0 || cfg.HiddenSize != backbone.TextConfig.HiddenSize || cfg.Width <= 0 || cfg.Heads <= 0 || cfg.Width%cfg.Heads != 0 || cfg.Feedforward <= 0 || cfg.Layers < 1 || cfg.Layers > 16 || cfg.RoutingLayers < 1 || cfg.RoutingLayers > 16 {
		return Inventory{}, fmt.Errorf("invalid Clef joint head configuration for backbone")
	}
	head, err := safetensors.OpenForExtraction(filepath.Join(inv.Dir, "joint_head.safetensors"))
	if err != nil {
		return Inventory{}, fmt.Errorf("read Clef joint head: %w", err)
	}
	defer head.Close()
	for name, shape := range map[string][]int32{
		"memory_projection.weight": {int32(cfg.Width), int32(cfg.HiddenSize)},
		"type_embedding.weight":    {3, int32(cfg.Width)},
	} {
		tensor, err := head.GetTensor(name)
		if err != nil || !slices.Equal(tensor.Shape, shape) {
			return Inventory{}, fmt.Errorf("Clef joint head requires %s with shape %v", name, shape)
		}
	}
	for _, name := range head.ListTensors() {
		if tensor, ok := inv.Tensors[name]; ok && tensor.File != "joint_head.safetensors" {
			return Inventory{}, fmt.Errorf("Clef head duplicates backbone tensor %q", name)
		}
		tensor, err := head.GetTensor(name)
		if err != nil {
			return Inventory{}, fmt.Errorf("read Clef head tensor %s: %w", name, err)
		}
		inv.Tensors[name] = SourceTensor{Name: name, Dtype: tensor.Dtype, Shape: tensor.Shape, File: "joint_head.safetensors"}
	}
	var output map[string]json.RawMessage
	if err := json.Unmarshal(inv.RawConfig, &output); err != nil {
		return Inventory{}, err
	}
	inv.Config.Architectures = []string{architecture}
	output["architectures"], err = json.Marshal(inv.Config.Architectures)
	if err != nil {
		return Inventory{}, err
	}
	inv.RawConfig, err = json.Marshal(output)
	if err != nil {
		return Inventory{}, err
	}
	return inv, nil
}

type clef2ImportTransform struct{}

func newClef2ImportTransform(json.RawMessage) (quantizePolicy, error) {
	return clef2ImportTransform{}, nil
}

func (clef2ImportTransform) quantizationType(name string, shape []int32, requested string) string {
	// The readout uses full-precision lexical embeddings from lm_head as
	// well as the separate joint head.
	if !strings.HasPrefix(name, "model.") && !strings.HasPrefix(name, "mtp.") {
		return ""
	}
	return qwen4ExpImportTransform{}.quantizationType(name, shape, requested)
}
