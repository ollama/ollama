// Package clef implements Cloudflare's joint-schema decision models.
package clef

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
	"github.com/ollama/ollama/mlxrunner/model/qwen4_exp"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type config struct {
	HiddenSize    int `json:"hidden_size"`
	Width         int `json:"width"`
	RoutingLayers int `json:"routing_layers"`
	Layers        int `json:"layers"`
	Heads         int `json:"heads"`
	Feedforward   int `json:"feedforward"`
}

type Model struct {
	model.Model
	model.MediaModel
	Head            head
	OutputEmbedding nn.EmbeddingLayer
	config          config
	root            *model.Root
	clef2           bool
}

func init() {
	model.Register("ClefForDecision", func(root *model.Root) (model.Model, error) {
		return newModel(root, false)
	})
	model.Register("Clef2ForDecision", func(root *model.Root) (model.Model, error) {
		return newModel(root, true)
	})
	model.RegisterHostBackedTensors("Clef2ForDecision", qwen4_exp.HostBackedTensorNames)
}

func newModel(root *model.Root, clef2 bool) (model.Model, error) {
	var backboneConfig struct {
		ModelType  string `json:"model_type"`
		TextConfig struct {
			HiddenSize int `json:"hidden_size"`
		} `json:"text_config"`
	}
	if err := root.Manifest.ReadConfigJSON("config.json", &backboneConfig); err != nil {
		return nil, err
	}
	var cfg config
	if err := root.Manifest.ReadConfigJSON("joint_head_config.json", &cfg); err != nil {
		return nil, err
	}
	if cfg.HiddenSize <= 0 || cfg.Width <= 0 || cfg.Heads <= 0 || cfg.Width%cfg.Heads != 0 || cfg.Feedforward <= 0 || cfg.Layers < 1 || cfg.Layers > 16 || cfg.RoutingLayers < 1 || cfg.RoutingLayers > 16 {
		return nil, fmt.Errorf("invalid Clef joint head configuration")
	}
	switch {
	case !clef2 && backboneConfig.ModelType == "qwen3_5":
		backbone, err := qwen3_5.NewModel(root)
		if err != nil {
			return nil, err
		}
		qwen := backbone.(*qwen3_5.Model)
		if cfg.HiddenSize != int(qwen.Config.HiddenSize) {
			return nil, fmt.Errorf("Clef head and backbone hidden sizes differ")
		}
		return &legacyModel{
			Model:    qwen,
			Decision: Model{Model: qwen, MediaModel: qwen, config: cfg, root: root},
		}, nil
	case clef2 && backboneConfig.ModelType == "qwen4_moe":
		if cfg.HiddenSize != backboneConfig.TextConfig.HiddenSize {
			return nil, fmt.Errorf("Clef 2 head and backbone hidden sizes differ")
		}
		backbone, err := qwen4_exp.NewModel(root)
		if err != nil {
			return nil, err
		}
		qwen := backbone.(*qwen4_exp.Model)
		return &clef2Model{
			Model: Model{Model: qwen, MediaModel: qwen, config: cfg, root: root, clef2: true},
			qwen:  qwen,
		}, nil
	default:
		return nil, fmt.Errorf("unsupported Clef backbone %q", backboneConfig.ModelType)
	}
}

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	if err := m.Model.LoadWeights(tensors); err != nil {
		return err
	}
	group, bits, mode, quant := m.root.Quantization()
	m.OutputEmbedding = model.MakeEmbeddingLayer(tensors, "lm_head", group, bits, mode, quant)
	if m.OutputEmbedding == nil {
		return fmt.Errorf("Clef requires its untied output embedding")
	}
	return m.Head.load(tensors, m.config)
}

// legacyModel retains the backbone methods used by attached draft models.
type legacyModel struct {
	*qwen3_5.Model
	Decision Model
}

func (m *legacyModel) LoadWeights(tensors map[string]*mlx.Array) error {
	return m.Decision.LoadWeights(tensors)
}

type clef2Model struct {
	Model
	qwen *qwen4_exp.Model
}

func (*clef2Model) AlignPrefillToSnapshots() {}

func (m *clef2Model) Close() error { return m.qwen.Close() }

func (m *clef2Model) SkippedTensorNames() []string { return m.qwen.SkippedTensorNames() }
