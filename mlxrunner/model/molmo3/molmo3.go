// Package molmo3 provides the Molmo 3 model implementation for MLX.
package molmo3

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func init() {
	model.Register("Molmo3ForConditionalGeneration", newModel)
}

// Model is a Molmo 3 conditional-generation model.
type Model struct {
	Config *Config
	tok    *tokenizer.Tokenizer

	EmbedTokens       nn.EmbeddingLayer
	Layers            []*Layer
	Norm              *nn.RMSNorm
	LMHead            nn.LinearLayer
	Vision            *Vision
	SuppressLogitBias *mlx.Array
	EndMask           *mlx.Array
	GroundingHead     *GroundingHead

	quantGroupSize int
	quantBits      int
	quantMode      string
	tensorQuant    map[string]*model.TensorQuantInfo
}

func newModel(root *model.Root) (model.Model, error) {
	configData, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}
	var cfg Config
	if err := json.Unmarshal(configData, &cfg); err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	if _, ok := root.Manifest.ConfigLayer("processor_config.json"); ok {
		processorData, err := root.Manifest.ReadConfig("processor_config.json")
		if err != nil {
			return nil, fmt.Errorf("load processor config: %w", err)
		}
		if err := validateProcessorConfig(processorData); err != nil {
			return nil, err
		}
	}
	tok, err := root.LoadTokenizer(configData)
	if err != nil {
		return nil, err
	}
	m := &Model{Config: &cfg, tok: tok}
	m.quantGroupSize, m.quantBits, m.quantMode, m.tensorQuant = root.Quantization()
	m.Layers = make([]*Layer, cfg.TextConfig.NumHiddenLayers)
	for i := range m.Layers {
		m.Layers[i] = &Layer{}
	}
	if cfg.VisionConfig.HiddenSize > 0 {
		m.Vision = &Vision{Config: &m.Config.VisionConfig, Adapter: &m.Config.AdapterConfig}
		var grounding groundingConfig
		if err := json.Unmarshal(configData, &grounding); err != nil {
			return nil, fmt.Errorf("parse grounding config: %w", err)
		}
		if len(grounding.PointQueryDims) > 0 {
			if err := grounding.validate(&cfg); err != nil {
				return nil, err
			}
			m.GroundingHead = &GroundingHead{Config: grounding}
		}
	}
	return m, nil
}

func (m *Model) NewCaches() []cache.Cache {
	caches := make([]cache.Cache, len(m.Layers))
	for i := range caches {
		caches[i] = cache.NewKVCache()
	}
	return caches
}

func (m *Model) Forward(b *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	return m.forward(b, caches, m.embedInput(b))
}

func (m *Model) forward(b *batch.Batch, caches []cache.Layer, hidden *mlx.Array) (*mlx.Array, *mlx.Array) {
	positions := mlx.FromValues(b.SeqOffsets, len(b.SeqOffsets))
	mask := m.mediaMask(b)
	for i, layer := range m.Layers {
		var c cache.Layer
		if caches != nil {
			c = caches[i]
		}
		hidden = layer.Forward(hidden, b, c, positions, &m.Config.TextConfig, mask)
	}
	return hidden, hidden
}

func (m *Model) ValidatePromptToken(token int32) error {
	if m.isGroundingToken(token) {
		return fmt.Errorf("molmo3: grounding input is not supported")
	}
	return nil
}

func (m *Model) isGroundingToken(token int32) bool {
	if token <= 0 {
		return false
	}
	switch token {
	case m.Config.PointPatchID, m.Config.PointSubpatchID, m.Config.PointLocID,
		m.Config.SegMaskID, m.Config.CenterPatchID, m.Config.CorrespondingPatchID:
		return true
	}
	return false
}

func (m *Model) Unembed(x *mlx.Array) *mlx.Array {
	logits := m.LMHead.Forward(m.Norm.Forward(x, m.Config.TextConfig.RMSNormEps))
	if m.EndMask != nil {
		// Only the grounding decoder can resolve a point, so here starting one
		// ends the turn: EOS takes the grounding tokens' probability, and the
		// bias below then blocks the grounding tokens themselves.
		negInf := mlx.FromValue(float32(math.Inf(-1))).AsType(logits.DType())
		end := mlx.Where(m.EndMask, logits, negInf).LogsumexpAxis(-1, true)
		logits = mlx.Where(m.EndMask, end, logits)
	}
	if m.SuppressLogitBias != nil {
		logits = logits.Add(m.SuppressLogitBias.AsType(logits.DType()))
	}
	return logits
}

func (m *Model) Tokenizer() *tokenizer.Tokenizer {
	return m.tok
}

func (m *Model) MaxContextLength() int {
	return int(m.Config.TextConfig.MaxPositionEmbeddings)
}
