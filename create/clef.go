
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

const (
	clefJointHeadConfigFile = "joint_head_config.json"
	clefJointHeadFile       = "joint_head.safetensors"
)

// Clef's config and shard index describe only its backbone. RENDERER clef adds
// the joint head and normalizes the output architecture without changing source files.
func prepareClefInventory(inv Inventory) (Inventory, error) {
	architecture, err := clefOutputArchitecture(inv.Config.Architecture())
	if err != nil {
		return Inventory{}, err
	}

	backbone, err := readClefBackboneConfig(inv.RawConfig)
	if err != nil {
		return Inventory{}, err
	}

	headConfig, err := readClefJointHeadConfig(inv.Dir)
	if err != nil {
		return Inventory{}, err
	}

	if err := validateClefJointHeadConfig(headConfig, backbone.HiddenSize); err != nil {
		return Inventory{}, err
	}

	head, err := safetensors.OpenForExtraction(
		filepath.Join(inv.Dir, clefJointHeadFile),
	)
	if err != nil {
		return Inventory{}, fmt.Errorf("read Clef joint head: %w", err)
	}
	defer head.Close()

	if err := validateClefRequiredTensors(head, headConfig); err != nil {
		return Inventory{}, err
	}

	if err := addClefHeadTensors(&inv, head); err != nil {
		return Inventory{}, err
	}

	if err := setClefArchitecture(&inv, architecture); err != nil {
		return Inventory{}, err
	}

	return inv, nil
}

func clefOutputArchitecture(backbone string) (string, error) {
	switch backbone {
	case "Qwen3_5ForConditionalGeneration":
		return "ClefForDecision", nil
	case "Qwen4MoeForConditionalGeneration":
		return "Clef2ForDecision", nil
	default:
		return "", fmt.Errorf("unsupported Clef backbone %q", backbone)
	}
}

type clefBackboneConfig struct {
	HiddenSize int
}

func readClefBackboneConfig(rawConfig json.RawMessage) (clefBackboneConfig, error) {
	var config struct {
		TextConfig struct {
			HiddenSize int `json:"hidden_size"`
		} `json:"text_config"`
	}

	if err := json.Unmarshal(rawConfig, &config); err != nil {
		return clefBackboneConfig{}, err
	}

	return clefBackboneConfig{
		HiddenSize: config.TextConfig.HiddenSize,
	}, nil
}

type clefJointHeadConfig struct {
	HiddenSize    int `json:"hidden_size"`
	Width         int `json:"width"`
	RoutingLayers int `json:"routing_layers"`
	Layers        int `json:"layers"`
	Heads         int `json:"heads"`
	Feedforward   int `json:"feedforward"`
}

func readClefJointHeadConfig(dir string) (clefJointHeadConfig, error) {
	path := filepath.Join(dir, clefJointHeadConfigFile)

	data, err := os.ReadFile(path)
	if err != nil {
		return clefJointHeadConfig{}, fmt.Errorf(
			"read Clef joint head config: %w",
			err,
		)
	}

	var config clefJointHeadConfig
	if err := json.Unmarshal(data, &config); err != nil {
		return clefJointHeadConfig{}, fmt.Errorf(
			"parse Clef joint head config: %w",
			err,
		)
	}

	return config, nil
}

func validateClefJointHeadConfig(config clefJointHeadConfig, backboneHiddenSize int) error {
	if config.HiddenSize <= 0 ||
		config.HiddenSize != backboneHiddenSize ||
		config.Width <= 0 ||
		config.Heads <= 0 ||
		config.Width%config.Heads != 0 ||
		config.Feedforward <= 0 ||
		config.Layers < 1 ||
		config.Layers > 16 ||
		config.RoutingLayers < 1 ||
		config.RoutingLayers > 16 {
		return fmt.Errorf("invalid Clef joint head configuration for backbone")
	}

	return nil
}

func validateClefRequiredTensors(
	head *safetensors.Model,
	config clefJointHeadConfig,
) error {
	requiredTensors := map[string][]int32{
		"memory_projection.weight": {
			int32(config.Width),
			int32(config.HiddenSize),
		},
		"type_embedding.weight": {
			3,
			int32(config.Width),
		},
	}

	for name, expectedShape := range requiredTensors {
		tensor, err := head.GetTensor(name)
		if err != nil || !slices.Equal(tensor.Shape, expectedShape) {
			return fmt.Errorf(
				"Clef joint head requires %s with shape %v",
				name,
				expectedShape,
			)
		}
	}

	return nil
}

func addClefHeadTensors(inv *Inventory, head *safetensors.Model) error {
	for _, name := range head.ListTensors() {
		if existing, ok := inv.Tensors[name]; ok &&
			existing.File != clefJointHeadFile {
			return fmt.Errorf("Clef head duplicates backbone tensor %q", name)
		}

		tensor, err := head.GetTensor(name)
		if err != nil {
			return fmt.Errorf("read Clef head tensor %s: %w", name, err)
		}

		inv.Tensors[name] = SourceTensor{
			Name:  name,
			Dtype: tensor.Dtype,
			Shape: tensor.Shape,
			File:  clefJointHeadFile,
		}
	}

	return nil
}

func setClefArchitecture(inv *Inventory, architecture string) error {
	var output map[string]json.RawMessage

	if err := json.Unmarshal(inv.RawConfig, &output); err != nil {
		return err
	}

	architectures := []string{architecture}

	data, err := json.Marshal(architectures)
	if err != nil {
		return err
	}

	output["architectures"] = data

	rawConfig, err := json.Marshal(output)
	if err != nil {
		return err
	}

	inv.Config.Architectures = architectures
	inv.RawConfig = rawConfig

	return nil
}

type clef2ImportTransform struct{}

func newClef2ImportTransform(json.RawMessage) (quantizePolicy, error) {
	return clef2ImportTransform{}, nil
}

func (clef2ImportTransform) quantizationType(
	name string,
	shape []int32,
	requested string,
) string {
	// The readout uses full-precision lexical embeddings from lm_head
	// as well as the separate joint head.
	if !strings.HasPrefix(name, "model.") &&
		!strings.HasPrefix(name, "mtp.") {
		return ""
	}

	return qwen4ExpImportTransform{}.quantizationType(name, shape, requested)
}
