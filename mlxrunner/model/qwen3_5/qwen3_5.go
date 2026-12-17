// Package qwen3_5 provides the Qwen 3.5 text and MoE implementation for MLX.
package qwen3_5

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"slices"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func init() {
	model.Register("Qwen3_5ForCausalLM", NewModel)
	model.Register("Qwen3_5ForConditionalGeneration", NewModel)
	model.Register("Qwen3NextForCausalLM", NewModel)
	model.Register("Qwen3NextForConditionalGeneration", NewModel)
}

var (
	_ model.Model      = (*Model)(nil)
	_ model.SelfDraft  = (*Model)(nil)
	_ model.DraftModel = (*mtpDraft)(nil)
	_ model.MediaModel = (*Model)(nil)
)

// RopeParameters carries optional rope metadata embedded under rope_parameters.
type RopeParameters struct {
	nn.RopeParameters
	MropeSection []int32 `json:"mrope_section"`
}

// Config holds Qwen 3.5 text config (top-level or nested text_config).
type Config struct {
	ModelType             string   `json:"model_type"`
	HiddenSize            int32    `json:"hidden_size"`
	IntermediateSize      int32    `json:"intermediate_size"`
	NumHiddenLayers       int32    `json:"num_hidden_layers"`
	NumAttentionHeads     int32    `json:"num_attention_heads"`
	NumKeyValueHeads      int32    `json:"num_key_value_heads"`
	HeadDim               int32    `json:"head_dim"`
	RMSNormEps            float32  `json:"rms_norm_eps"`
	VocabSize             int32    `json:"vocab_size"`
	MaxPositionEmbeddings int32    `json:"max_position_embeddings"`
	AttentionBias         bool     `json:"attention_bias"`
	TieWordEmbeddings     bool     `json:"tie_word_embeddings"`
	LayerTypes            []string `json:"layer_types"`

	FullAttentionInterval int32 `json:"full_attention_interval"`

	LinearNumValueHeads  int32 `json:"linear_num_value_heads"`
	LinearNumKeyHeads    int32 `json:"linear_num_key_heads"`
	LinearKeyHeadDim     int32 `json:"linear_key_head_dim"`
	LinearValueHeadDim   int32 `json:"linear_value_head_dim"`
	LinearConvKernelDim  int32 `json:"linear_conv_kernel_dim"`
	DecoderSparseStep    int32 `json:"decoder_sparse_step"`
	SharedExpertGateRank int32 `json:"-"`

	NumExperts                   int32   `json:"num_experts"`
	NumExpertsPerTok             int32   `json:"num_experts_per_tok"`
	SharedExpertIntermediateSize int32   `json:"shared_expert_intermediate_size"`
	MoeIntermediateSize          int32   `json:"moe_intermediate_size"`
	NormTopKProb                 bool    `json:"norm_topk_prob"`
	MLPOnlyLayers                []int32 `json:"mlp_only_layers"`

	RopeTheta           float32         `json:"rope_theta"`
	PartialRotaryFactor float32         `json:"partial_rotary_factor"`
	RopeScaling         *RopeParameters `json:"rope_scaling"`
	RopeParameters      *RopeParameters `json:"rope_parameters"`

	MropeSection []int32 `json:"-"`

	// Quantization metadata.
	QuantGroupSize         int                               `json:"-"`
	QuantBits              int                               `json:"-"`
	QuantMode              string                            `json:"-"`
	TensorQuant            map[string]*model.TensorQuantInfo `json:"-"`
	PreciseGatedDeltaDecay bool                              `json:"-"`
	NoncausalFullAttention bool                              `json:"-"`

	// Computed fields.
	Scale        float32    `json:"-"`
	RopeDim      int32      `json:"-"`
	RopeFreqs    *mlx.Array `json:"-"`
	RopeInvFreqs []float32  `json:"-"`
	RopeScale    *float32   `json:"-"`
}

// Model is the Qwen 3.5 model.
type Model struct {
	EmbedTokens nn.EmbeddingLayer
	Layers      []*Layer
	Norm        *nn.RMSNorm
	LMHead      nn.LinearLayer

	MTP             *MTPHead
	auxHiddenLayers []int

	// Vision components; nil for text-only checkpoints.
	Vision      *VisionConfig
	VisionTower *VisionTower
	MM          multimodalConfig
	// Zero uses the Qwen family default. Decision checkpoints may save a lower cap.
	VisionMaxPixels int32

	tok *tokenizer.Tokenizer
	*Config

	weightPrefix string
}

// MTPHead is the multi-token-prediction draft head; it writes one KV cache
// and reuses the model's lm_head.
type MTPHead struct {
	Enorm *nn.RMSNorm
	Hnorm *nn.RMSNorm
	FC    nn.LinearLayer
	Layer *Layer
	Norm  *nn.RMSNorm
}

// Layer is a transformer decoder layer.
type Layer struct {
	InputNorm         *nn.RMSNorm
	PostAttentionNorm *nn.RMSNorm

	IsLinear bool
	FullAttn *FullAttention
	Linear   *GatedDeltaNet
	MLP      MLPBlock
}

// FullAttention is the full-attention branch used every N layers.
type FullAttention struct {
	QProj nn.LinearLayer
	KProj nn.LinearLayer
	VProj nn.LinearLayer
	OProj nn.LinearLayer

	QNorm *nn.RMSNorm
	KNorm *nn.RMSNorm
}

// GatedDeltaNet is the recurrent linear-attention branch.
type GatedDeltaNet struct {
	InProjQKVZ nn.LinearLayer
	InProjBA   nn.LinearLayer
	OutProj    nn.LinearLayer

	Conv1D     *nn.Conv1d
	NormWeight *mlx.Array
	DtBias     *mlx.Array
	ALog       *mlx.Array
	AExp       *mlx.Array
}

// MLPBlock is the feed-forward interface for dense and MoE blocks.
type MLPBlock interface {
	Forward(x *mlx.Array, cfg *Config) *mlx.Array
}

// DenseMLP is SwiGLU feed-forward.
type DenseMLP struct {
	GateProj nn.LinearLayer
	UpProj   nn.LinearLayer
	DownProj nn.LinearLayer
}

// SparseMoE is Qwen3.5's sparse MoE with shared expert.
type SparseMoE struct {
	Gate             nn.LinearLayer
	SwitchMLP        *SwitchMLP
	SharedExpert     *DenseMLP
	SharedExpertGate nn.LinearLayer
}

// SwitchMLP executes selected expert MLPs. Gate and up stay fused when the
// checkpoint layout and quantization parameters allow it.
type SwitchMLP struct {
	GateUpWeight *mlx.Array
	DownWeight   *mlx.Array
	GateWeight   *mlx.Array
	UpWeight     *mlx.Array

	GateUpWeightQ, GateUpScales, GateUpBias *mlx.Array
	DownWeightQ, DownScales, DownBiases     *mlx.Array
	GateUpGlobalScales, DownGlobalScales    *mlx.Array
	GateWeightQ, GateScales, GateBiases     *mlx.Array
	UpWeightQ, UpScales, UpBiases           *mlx.Array
	GateGlobalScales, UpGlobalScales        *mlx.Array

	GateUpBits      int
	DownBits        int
	GateUpGroupSize int
	DownGroupSize   int
	GateUpMode      string
	DownMode        string
	GateBits        int
	UpBits          int
	GateGroupSize   int
	UpGroupSize     int
	GateMode        string
	UpMode          string

	// The per-expert scales the fused Metal kernels read: each bank's global
	// scale, or MLX's identity for a bank the checkpoint ships without one,
	// which gather_qmm leaves unscaled. nil for an unquantized or split bank.
	// Exported like the banks above: the runner collects a model's arrays by
	// field to keep them past the load scope.
	GateUpKernelScale, DownKernelScale *mlx.Array
}

type stackedExpertWeights struct {
	Weight       *mlx.Array
	Scales       *mlx.Array
	Biases       *mlx.Array
	GlobalScales *mlx.Array
	Bits         int
	GroupSize    int
	Mode         string
}

func parseConfig(configData []byte) (Config, error) {
	var rawTop map[string]json.RawMessage
	if err := json.Unmarshal(configData, &rawTop); err != nil {
		return Config{}, fmt.Errorf("parse config envelope: %w", err)
	}

	var cfg Config
	activeRaw := rawTop
	if textRaw, ok := rawTop["text_config"]; ok {
		if err := json.Unmarshal(textRaw, &cfg); err != nil {
			return Config{}, fmt.Errorf("parse text_config: %w", err)
		}
		if err := json.Unmarshal(textRaw, &activeRaw); err != nil {
			return Config{}, fmt.Errorf("parse text_config envelope: %w", err)
		}
	} else {
		if err := json.Unmarshal(configData, &cfg); err != nil {
			return Config{}, fmt.Errorf("parse config: %w", err)
		}
	}

	if cfg.HiddenSize <= 0 {
		return Config{}, fmt.Errorf("invalid hidden_size: %d", cfg.HiddenSize)
	}
	if cfg.NumHiddenLayers <= 0 {
		return Config{}, fmt.Errorf("invalid num_hidden_layers: %d", cfg.NumHiddenLayers)
	}
	if cfg.NumAttentionHeads <= 0 {
		return Config{}, fmt.Errorf("invalid num_attention_heads: %d", cfg.NumAttentionHeads)
	}
	if cfg.NumKeyValueHeads <= 0 {
		cfg.NumKeyValueHeads = cfg.NumAttentionHeads
	}
	if cfg.HeadDim <= 0 {
		if cfg.HiddenSize%cfg.NumAttentionHeads != 0 {
			return Config{}, fmt.Errorf("hidden_size (%d) must be divisible by num_attention_heads (%d)", cfg.HiddenSize, cfg.NumAttentionHeads)
		}
		cfg.HeadDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	if cfg.HeadDim <= 0 {
		return Config{}, fmt.Errorf("invalid head_dim: %d", cfg.HeadDim)
	}

	if cfg.RMSNormEps == 0 {
		cfg.RMSNormEps = 1e-6
	}
	if cfg.LinearConvKernelDim <= 0 {
		cfg.LinearConvKernelDim = 4
	}
	if cfg.LinearNumKeyHeads <= 0 || cfg.LinearNumValueHeads <= 0 || cfg.LinearKeyHeadDim <= 0 || cfg.LinearValueHeadDim <= 0 {
		return Config{}, fmt.Errorf("invalid linear attention config (k_heads=%d v_heads=%d k_dim=%d v_dim=%d)",
			cfg.LinearNumKeyHeads, cfg.LinearNumValueHeads, cfg.LinearKeyHeadDim, cfg.LinearValueHeadDim)
	}
	if cfg.LinearNumValueHeads%cfg.LinearNumKeyHeads != 0 {
		return Config{}, fmt.Errorf("linear_num_value_heads (%d) must be divisible by linear_num_key_heads (%d)", cfg.LinearNumValueHeads, cfg.LinearNumKeyHeads)
	}

	rope := cfg.RopeParameters
	if rope == nil {
		rope = cfg.RopeScaling
	}
	if rope != nil {
		if rope.RopeTheta > 0 {
			cfg.RopeTheta = rope.RopeTheta
		}
		if rope.PartialRotaryFactor > 0 {
			cfg.PartialRotaryFactor = rope.PartialRotaryFactor
		}
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 100000.0
	}
	if cfg.PartialRotaryFactor == 0 {
		cfg.PartialRotaryFactor = 0.25
	}
	if cfg.PartialRotaryFactor < 0 {
		cfg.PartialRotaryFactor = 0.25
	}
	ropeDim := int32(float32(cfg.HeadDim) * cfg.PartialRotaryFactor)
	if ropeDim <= 0 {
		ropeDim = cfg.HeadDim
	}
	if ropeDim > cfg.HeadDim {
		ropeDim = cfg.HeadDim
	}
	cfg.RopeDim = ropeDim
	cfg.MropeSection = []int32{11, 11, 10}
	if rope != nil && len(rope.MropeSection) == 3 {
		cfg.MropeSection = rope.MropeSection
	}
	if rope != nil && rope.TypeName() == "yarn" {
		params := rope.RopeParameters
		if params.OriginalMaxPositionEmbeddings <= 0 {
			params.OriginalMaxPositionEmbeddings = cfg.MaxPositionEmbeddings
		}
		var scale float32
		cfg.RopeFreqs, scale = nn.BuildYarnRopeFreqs(int(cfg.RopeDim), cfg.RopeTheta, &params)
		cfg.RopeScale = &scale
		cfg.MaxPositionEmbeddings = max(cfg.MaxPositionEmbeddings, int32(float64(params.Factor)*float64(params.OriginalMaxPositionEmbeddings)))
		if cfg.RopeFreqs != nil {
			freqs := cfg.RopeFreqs.Floats()
			cfg.RopeInvFreqs = make([]float32, len(freqs))
			for i, freq := range freqs {
				cfg.RopeInvFreqs[i] = 1 / freq
			}
		}
	}

	if cfg.FullAttentionInterval <= 0 {
		for i, lt := range cfg.LayerTypes {
			if strings.Contains(strings.ToLower(lt), "full") {
				cfg.FullAttentionInterval = int32(i + 1)
				break
			}
		}
		if cfg.FullAttentionInterval <= 0 {
			cfg.FullAttentionInterval = 4
		}
	}
	if cfg.FullAttentionInterval > cfg.NumHiddenLayers {
		cfg.FullAttentionInterval = cfg.NumHiddenLayers
	}

	if cfg.NumExperts > 0 {
		if cfg.NumExpertsPerTok <= 0 {
			cfg.NumExpertsPerTok = 1
		}
		if cfg.MoeIntermediateSize <= 0 {
			cfg.MoeIntermediateSize = cfg.IntermediateSize
		}
		if cfg.SharedExpertIntermediateSize <= 0 {
			cfg.SharedExpertIntermediateSize = cfg.IntermediateSize
		}
		if _, ok := activeRaw["norm_topk_prob"]; !ok {
			cfg.NormTopKProb = true
		}
		if cfg.DecoderSparseStep <= 0 {
			cfg.DecoderSparseStep = 1
		}
	}

	cfg.Scale = float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	return cfg, nil
}

type tensorPathLayout struct {
	containerPrefix string
	modelPrefix     string
}

func (l tensorPathLayout) modelPath(suffix string) string {
	return l.containerPrefix + l.modelPrefix + suffix
}

func resolveTensorPathLayout(tensors map[string]*mlx.Array) tensorPathLayout {
	for _, layout := range []tensorPathLayout{
		{containerPrefix: "", modelPrefix: "model."},
		{containerPrefix: "", modelPrefix: ""},
		{containerPrefix: "language_model.", modelPrefix: "model."},
		{containerPrefix: "language_model.", modelPrefix: ""},
		{containerPrefix: "model.language_model.", modelPrefix: "model."},
		{containerPrefix: "model.language_model.", modelPrefix: ""},
	} {
		if tensors[layout.modelPath("embed_tokens.weight")] != nil {
			return layout
		}
	}

	return tensorPathLayout{modelPrefix: "model."}
}

func layerIsLinear(cfg *Config, layer int32) bool {
	if len(cfg.LayerTypes) == int(cfg.NumHiddenLayers) {
		t := strings.ToLower(cfg.LayerTypes[layer])
		return !strings.Contains(t, "full")
	}
	if cfg.FullAttentionInterval <= 0 {
		return true
	}
	return (layer+1)%cfg.FullAttentionInterval != 0
}

func layerUsesMoE(cfg *Config, layer int32) bool {
	if cfg.NumExperts <= 0 {
		return false
	}
	for _, l := range cfg.MLPOnlyLayers {
		if l == layer {
			return false
		}
	}
	if cfg.DecoderSparseStep <= 1 {
		return true
	}
	return (layer+1)%cfg.DecoderSparseStep == 0
}

// NewModel creates a Qwen 3.5 model from a manifest root.
func NewModel(root *model.Root) (model.Model, error) {
	configData, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}

	cfg, err := parseConfig(configData)
	if err != nil {
		return nil, err
	}

	cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode, cfg.TensorQuant = root.Quantization()

	tok, err := root.LoadTokenizer(configData)
	if err != nil {
		return nil, err
	}

	mm, err := parseMultimodalConfig(configData)
	if err != nil {
		return nil, err
	}

	m := &Model{
		Layers: make([]*Layer, cfg.NumHiddenLayers),
		Config: &cfg,
		MM:     mm,
		Vision: mm.VisionConfig,
		tok:    tok,
	}

	for i := range cfg.NumHiddenLayers {
		m.Layers[i] = &Layer{IsLinear: layerIsLinear(&cfg, i)}
	}

	return m, nil
}

func tensorByBase(tensors map[string]*mlx.Array, base string) (*mlx.Array, string) {
	return model.TensorAny(tensors, base+".weight", base)
}

// fuseGateUpProjections joins gate and up stacks along the output dimension,
// which is exact for quantized stacks: groups run along the input dimension,
// and a global scale covers the whole bank row.
func fuseGateUpProjections(gate, up *stackedExpertWeights) *stackedExpertWeights {
	if gate == nil || up == nil {
		return nil
	}
	if gate.Weight == nil || gate.Weight.NumDims() != 3 || up.Weight == nil || up.Weight.NumDims() != 3 {
		return nil
	}
	if gate.Scales != nil && up.Scales != nil &&
		model.SameGlobalScales(gate.GlobalScales, up.GlobalScales) &&
		gate.Bits == up.Bits && gate.GroupSize == up.GroupSize && gate.Mode == up.Mode &&
		(gate.Biases == nil) == (up.Biases == nil) {
		fused := &stackedExpertWeights{
			Weight:       model.FuseExpertStacks(gate.Weight, up.Weight, 1),
			Scales:       model.FuseExpertStacks(gate.Scales, up.Scales, 1),
			GlobalScales: gate.GlobalScales,
			Bits:         gate.Bits,
			GroupSize:    gate.GroupSize,
			Mode:         gate.Mode,
		}
		if gate.Biases != nil {
			fused.Biases = model.FuseExpertStacks(gate.Biases, up.Biases, 1)
		}
		return fused
	}
	if gate.Scales != nil || up.Scales != nil {
		return nil
	}
	return &stackedExpertWeights{
		Weight:    mlx.Concatenate([]*mlx.Array{gate.Weight, up.Weight}, 1),
		Bits:      gate.Bits,
		GroupSize: gate.GroupSize,
		Mode:      gate.Mode,
	}
}

func loadStackedProjection(tensors map[string]*mlx.Array, cfg *Config, useQuantized bool, bases ...string) *stackedExpertWeights {
	for _, base := range bases {
		w, key := tensorByBase(tensors, base)
		if w == nil {
			continue
		}

		scales := tensors[key+"_scale"]
		if scales == nil {
			return &stackedExpertWeights{Weight: w}
		}

		qbiases := tensors[key+"_qbias"]
		globalScale, _ := model.ReadGlobalScale(tensors, key, base+".weight", base)
		groupSize, bits, mode := model.ResolveLinearQuantParams(
			cfg.QuantGroupSize,
			cfg.QuantBits,
			cfg.QuantMode,
			cfg.TensorQuant,
			key,
			w,
			scales,
		)
		globalScale = model.PrepareGatherQMMGlobalScale(globalScale, w.Dim(0))
		if useQuantized && model.SupportsGatherQMM(mode, bits) {
			return &stackedExpertWeights{
				Weight:       w,
				Scales:       scales,
				Biases:       qbiases,
				GlobalScales: globalScale,
				Bits:         bits,
				GroupSize:    groupSize,
				Mode:         mode,
			}
		}

		if useQuantized {
			slog.Warn("dequantizing expert weights: no gather kernel for format", "tensor", key, "mode", mode, "bits", bits)
		}
		return &stackedExpertWeights{
			Weight:    mlx.Dequantize(w, scales, qbiases, groupSize, bits, mode, globalScale),
			Bits:      bits,
			GroupSize: groupSize,
			Mode:      mode,
		}
	}

	return nil
}

func collectPerExpertProjection(tensors map[string]*mlx.Array, cfg *Config, useQuantized bool, layerPrefix, proj string, numExperts int32) *stackedExpertWeights {
	weights := make([]*mlx.Array, 0, numExperts)
	scales := make([]*mlx.Array, 0, numExperts)
	biases := make([]*mlx.Array, 0, numExperts)
	globalScales := make([]*mlx.Array, 0, numExperts)
	numGlobalScales := 0
	consumedKeys := make([]string, 0, numExperts*3)
	numDequantized := 0
	bits := 0
	groupSize := 0
	mode := cfg.QuantMode
	quantized := false
	sourceQuantized := false

	for e := range numExperts {
		base := fmt.Sprintf("%s.mlp.experts.%d.%s", layerPrefix, e, proj)
		w, key := tensorByBase(tensors, base)
		if w == nil {
			return nil
		}
		consumedKeys = append(consumedKeys, key)

		s := tensors[key+"_scale"]
		if s == nil {
			if e == 0 {
				sourceQuantized = false
			} else if sourceQuantized {
				return nil
			}
			weights = append(weights, w)
			continue
		}
		if e == 0 {
			sourceQuantized = true
		} else if !sourceQuantized {
			return nil
		}
		consumedKeys = append(consumedKeys, key+"_scale")
		qb := tensors[key+"_qbias"]
		if qb != nil {
			consumedKeys = append(consumedKeys, key+"_qbias")
		}
		gs, b, m := model.ResolveLinearQuantParams(
			cfg.QuantGroupSize,
			cfg.QuantBits,
			cfg.QuantMode,
			cfg.TensorQuant,
			key,
			w,
			s,
		)
		if bits == 0 {
			bits = b
			groupSize = gs
			mode = m
		}
		globalScale, globalScaleKeys := model.ReadGlobalScale(tensors, key, base+".weight", base)
		consumedKeys = append(consumedKeys, globalScaleKeys...)
		keepQuantized := useQuantized && model.SupportsGatherQMM(m, b)
		if e == 0 {
			quantized = keepQuantized
		} else if quantized != keepQuantized ||
			(sourceQuantized && (b != bits || gs != groupSize || m != mode)) {
			return nil
		}
		if qb != nil {
			biases = append(biases, qb)
		}
		if globalScale != nil {
			numGlobalScales++
		}
		if keepQuantized {
			weights = append(weights, w)
			scales = append(scales, s)
			if globalScale != nil {
				globalScales = append(globalScales, globalScale)
			}
		} else {
			weights = append(weights, mlx.Dequantize(w, s, qb, gs, b, m, globalScale))
			numDequantized++
		}
	}
	if useQuantized && numDequantized > 0 {
		slog.Warn("dequantizing expert weights: no gather kernel for format",
			"tensor", fmt.Sprintf("%s.mlp.experts.*.%s", layerPrefix, proj), "mode", mode, "bits", bits)
	}

	if len(weights) == 0 {
		return nil
	}
	// A global scale on some experts but not others is a malformed checkpoint.
	if (len(biases) != 0 && len(biases) != len(weights)) ||
		(len(globalScales) != 0 && len(globalScales) != len(weights)) ||
		(numGlobalScales != 0 && numGlobalScales != len(weights)) {
		return nil
	}

	out := &stackedExpertWeights{Weight: model.StackAndClone(weights), Bits: bits, GroupSize: groupSize, Mode: mode}
	if len(scales) == len(weights) {
		out.Scales = model.StackAndClone(scales)
	}
	if quantized && len(biases) == len(weights) {
		out.Biases = model.StackAndClone(biases)
	}
	if len(globalScales) == len(weights) {
		out.GlobalScales = mlx.Reshape(model.StackAndClone(globalScales), int32(len(weights)))
	}
	model.FreeTensorKeys(tensors, consumedKeys...)
	return out
}

// combinedGateUpProjection loads the packed mlp.experts.gate_up_proj stack;
// nil when the checkpoint ships gate/up separately.
func combinedGateUpProjection(tensors map[string]*mlx.Array, cfg *Config, useQuantized bool, layerPrefix string) *stackedExpertWeights {
	gateUp, key := model.TensorAny(
		tensors,
		layerPrefix+".mlp.experts.gate_up_proj.weight",
		layerPrefix+".mlp.experts.gate_up_proj",
	)
	if gateUp == nil || gateUp.NumDims() != 3 {
		return nil
	}

	scales := tensors[key+"_scale"]
	if scales == nil {
		return &stackedExpertWeights{Weight: gateUp}
	}

	qbiases := tensors[key+"_qbias"]
	globalScale, _ := model.ReadGlobalScale(tensors, key,
		layerPrefix+".mlp.experts.gate_up_proj.weight",
		layerPrefix+".mlp.experts.gate_up_proj")
	groupSize, bits, mode := model.ResolveLinearQuantParams(
		cfg.QuantGroupSize,
		cfg.QuantBits,
		cfg.QuantMode,
		cfg.TensorQuant,
		key,
		gateUp,
		scales,
	)
	globalScale = model.PrepareGatherQMMGlobalScale(globalScale, gateUp.Dim(0))
	if useQuantized && model.SupportsGatherQMM(mode, bits) {
		return &stackedExpertWeights{
			Weight:       gateUp,
			Scales:       scales,
			Biases:       qbiases,
			GlobalScales: globalScale,
			Bits:         bits,
			GroupSize:    groupSize,
			Mode:         mode,
		}
	}
	if useQuantized {
		slog.Warn("dequantizing expert weights: no gather kernel for format", "tensor", key, "mode", mode, "bits", bits)
	}
	return &stackedExpertWeights{
		Weight:    mlx.Dequantize(gateUp, scales, qbiases, groupSize, bits, mode, globalScale),
		Bits:      bits,
		GroupSize: groupSize,
		Mode:      mode,
	}
}

// splitLastAxisHalves views the two halves of a's last axis.
func splitLastAxisHalves(a *mlx.Array) (lo, hi *mlx.Array) {
	dims := a.Dims()
	nd := len(dims)
	beg := make([]int32, nd)
	end := make([]int32, nd)
	for i, d := range dims {
		end[i] = int32(d)
	}
	mid := int32(dims[nd-1]) / 2
	endLo := append([]int32(nil), end...)
	endLo[nd-1] = mid
	begHi := append([]int32(nil), beg...)
	begHi[nd-1] = mid
	return mlx.SliceStartStop(a, beg, endLo), mlx.SliceStartStop(a, begHi, end)
}

// loadSwitchMLP assembles a layer's routed experts from any supported
// checkpoint layout.
func loadSwitchMLP(tensors map[string]*mlx.Array, cfg *Config, useQuantized bool, layerPrefix string) (*SwitchMLP, error) {
	var gateW, upW *stackedExpertWeights
	gateUpW := combinedGateUpProjection(tensors, cfg, useQuantized, layerPrefix)
	downW := loadStackedProjection(tensors, cfg, useQuantized,
		layerPrefix+".mlp.switch_mlp.down_proj",
		layerPrefix+".mlp.experts.down_proj",
	)
	if gateUpW == nil {
		gateW = loadStackedProjection(tensors, cfg, useQuantized,
			layerPrefix+".mlp.switch_mlp.gate_proj",
			layerPrefix+".mlp.experts.gate_proj",
		)
		upW = loadStackedProjection(tensors, cfg, useQuantized,
			layerPrefix+".mlp.switch_mlp.up_proj",
			layerPrefix+".mlp.experts.up_proj",
		)
		if gateW == nil {
			gateW = collectPerExpertProjection(tensors, cfg, useQuantized, layerPrefix, "gate_proj", cfg.NumExperts)
		}
		if upW == nil {
			upW = collectPerExpertProjection(tensors, cfg, useQuantized, layerPrefix, "up_proj", cfg.NumExperts)
		}
		gateUpW = fuseGateUpProjections(gateW, upW)
	}
	if downW == nil {
		downW = collectPerExpertProjection(tensors, cfg, useQuantized, layerPrefix, "down_proj", cfg.NumExperts)
	}
	if (gateUpW == nil && (gateW == nil || upW == nil)) || downW == nil {
		return nil, fmt.Errorf("missing switch expert weights")
	}

	switchMLP := &SwitchMLP{}
	if gateUpW != nil {
		if gateUpW.Scales != nil {
			switchMLP.GateUpWeightQ = gateUpW.Weight
			switchMLP.GateUpScales = gateUpW.Scales
			switchMLP.GateUpBias = gateUpW.Biases
			switchMLP.GateUpGlobalScales = gateUpW.GlobalScales
			switchMLP.GateUpBits = gateUpW.Bits
			switchMLP.GateUpGroupSize = gateUpW.GroupSize
			switchMLP.GateUpMode = gateUpW.Mode
		} else {
			switchMLP.GateUpWeight = model.TransposeExpertWeightForGatherMM(gateUpW.Weight)
		}
	} else {
		if gateW.Scales != nil {
			switchMLP.GateWeightQ = gateW.Weight
			switchMLP.GateScales = gateW.Scales
			switchMLP.GateBiases = gateW.Biases
			switchMLP.GateGlobalScales = gateW.GlobalScales
			switchMLP.GateBits = gateW.Bits
			switchMLP.GateGroupSize = gateW.GroupSize
			switchMLP.GateMode = gateW.Mode
		} else {
			switchMLP.GateWeight = model.TransposeExpertWeightForGatherMM(gateW.Weight)
		}
		if upW.Scales != nil {
			switchMLP.UpWeightQ = upW.Weight
			switchMLP.UpScales = upW.Scales
			switchMLP.UpBiases = upW.Biases
			switchMLP.UpGlobalScales = upW.GlobalScales
			switchMLP.UpBits = upW.Bits
			switchMLP.UpGroupSize = upW.GroupSize
			switchMLP.UpMode = upW.Mode
		} else {
			switchMLP.UpWeight = model.TransposeExpertWeightForGatherMM(upW.Weight)
		}
	}
	if downW.Scales != nil {
		switchMLP.DownWeightQ = downW.Weight
		switchMLP.DownScales = downW.Scales
		switchMLP.DownBiases = downW.Biases
		switchMLP.DownGlobalScales = downW.GlobalScales
		switchMLP.DownBits = downW.Bits
		switchMLP.DownGroupSize = downW.GroupSize
		switchMLP.DownMode = downW.Mode
	} else {
		switchMLP.DownWeight = model.TransposeExpertWeightForGatherMM(downW.Weight)
	}
	// The fused Metal kernels take the two NVFP4 banks and scale each expert
	// by a global scale, as gather_qmm does.
	if switchMLP.GateUpWeightQ != nil && switchMLP.DownWeightQ != nil && switchMLP.GateUpBias == nil &&
		switchMLP.DownBiases == nil && switchMLP.GateUpBits == 4 && switchMLP.GateUpGroupSize == 16 &&
		switchMLP.GateUpMode == "nvfp4" && switchMLP.DownBits == 4 && switchMLP.DownGroupSize == 16 &&
		switchMLP.DownMode == "nvfp4" {
		switchMLP.GateUpKernelScale = kernelGlobalScale(switchMLP.GateUpGlobalScales, cfg.NumExperts)
		switchMLP.DownKernelScale = kernelGlobalScale(switchMLP.DownGlobalScales, cfg.NumExperts)
	}
	return switchMLP, nil
}

// kernelGlobalScale is the per-expert scale the fused Metal kernels read for
// a bank: its global scale, or MLX's identity for a bank the checkpoint ships
// without one, which gather_qmm leaves unscaled.
func kernelGlobalScale(globalScale *mlx.Array, experts int32) *mlx.Array {
	if globalScale != nil {
		return globalScale
	}
	return model.PrepareGatherQMMGlobalScale(model.GatherQMMIdentityScale(), int(experts))
}

func sanitizeConvWeight(w *mlx.Array) *mlx.Array {
	if w == nil {
		return nil
	}
	if w.NumDims() == 3 {
		if w.Dim(1) == 1 {
			return mlx.Reshape(w, int32(w.Dim(0)), int32(w.Dim(2)))
		}
		if w.Dim(2) == 1 {
			return mlx.Reshape(w, int32(w.Dim(0)), int32(w.Dim(1)))
		}
	}
	return w
}

// loadNorm builds an RMSNorm from tensors[key], adding 1 to weights from
// checkpoints that store them zero-centered.
func loadNorm(tensors map[string]*mlx.Array, key string, shift bool, eps float32) *nn.RMSNorm {
	w := tensors[key]
	if w == nil {
		return nil
	}
	if shift && w.NumDims() == 1 {
		w = mlx.AddScalar(w, 1.0)
	}
	return nn.NewRMSNorm(w, eps)
}

// LoadWeights assigns tensors to model fields.
func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	layout := resolveTensorPathLayout(tensors)
	m.weightPrefix = layout.containerPrefix
	prefix := m.weightPrefix
	modelPrefix := layout.containerPrefix + layout.modelPrefix
	cfg := m.Config

	linears := model.NewLinearFactory(tensors, cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode, cfg.TensorQuant)

	shouldShiftNormWeights := false
	for name, t := range tensors {
		if strings.Contains(name, "mtp.") ||
			(strings.Contains(name, ".linear_attn.conv1d.weight") && t != nil && t.NumDims() == 3 && t.Dim(2) != 1) {
			shouldShiftNormWeights = true
			break
		}
	}

	embedTokens := model.MakeEmbeddingLayer(tensors, modelPrefix+"embed_tokens", cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode, cfg.TensorQuant)
	if embedTokens == nil {
		return fmt.Errorf("missing embedding weight: %sembed_tokens.weight", modelPrefix)
	}
	m.EmbedTokens = embedTokens

	m.Norm = loadNorm(tensors, modelPrefix+"norm.weight", shouldShiftNormWeights, cfg.RMSNormEps)
	if m.Norm == nil {
		return fmt.Errorf("missing final norm weight: %snorm.weight", modelPrefix)
	}

	if cfg.TieWordEmbeddings {
		m.LMHead = m.EmbedTokens.AsLinear()
	} else if lmHead := linears.Make(prefix + "lm_head"); lmHead != nil {
		m.LMHead = lmHead
	} else if lmHead := linears.Make("lm_head"); lmHead != nil {
		m.LMHead = lmHead
	} else {
		m.LMHead = m.EmbedTokens.AsLinear()
	}

	useQuantizedExperts := model.SupportsGatherQMM(cfg.QuantMode, cfg.QuantBits)
	if !useQuantizedExperts && cfg.TensorQuant != nil {
		for _, tq := range cfg.TensorQuant {
			if tq == nil {
				continue
			}
			_, bits, mode := model.QuantizationParams(tq.QuantType)
			if model.SupportsGatherQMM(mode, bits) {
				useQuantizedExperts = true
				break
			}
		}
	}

	for i := range cfg.NumHiddenLayers {
		layerPrefix := fmt.Sprintf("%slayers.%d", modelPrefix, i)
		layer, err := loadLayer(linears, tensors, cfg, layerPrefix, layerIsLinear(cfg, i), layerUsesMoE(cfg, i), useQuantizedExperts, shouldShiftNormWeights)
		if err != nil {
			return err
		}
		m.Layers[i] = layer
	}

	// Load the MTP head only when its tensors are present: a config may declare
	// num_nextn_predict_layers while a package ships without them. mtp.* names
	// carry no container prefix.
	if fc, _ := tensorByBase(tensors, "mtp.fc"); fc != nil {
		if err := m.loadMTPHead(linears, tensors, useQuantizedExperts, shouldShiftNormWeights); err != nil {
			return err
		}
	}

	return m.loadVisionWeights(tensors, linears)
}

// loadLayer builds a decoder layer from tensors at layerPrefix. It serves both
// the main stack and the MTP head's single full-attention layer.
func loadLayer(linears model.LinearFactory, tensors map[string]*mlx.Array, cfg *Config, layerPrefix string, isLinear, useMoE, useQuantizedExperts, shiftNorms bool) (*Layer, error) {
	layer := &Layer{IsLinear: isLinear}

	layer.InputNorm = loadNorm(tensors, layerPrefix+".input_layernorm.weight", shiftNorms, cfg.RMSNormEps)
	layer.PostAttentionNorm = loadNorm(tensors, layerPrefix+".post_attention_layernorm.weight", shiftNorms, cfg.RMSNormEps)
	if layer.InputNorm == nil || layer.PostAttentionNorm == nil {
		return nil, fmt.Errorf("layer %s: missing layer norms", layerPrefix)
	}

	if isLinear {
		lin := &GatedDeltaNet{}
		var err error
		lin.InProjQKVZ, lin.InProjBA, err = packGatedDeltaProjections(
			linears.Make(layerPrefix+".linear_attn.in_proj_qkv"),
			linears.Make(layerPrefix+".linear_attn.in_proj_z"),
			linears.Make(layerPrefix+".linear_attn.in_proj_b"),
			linears.Make(layerPrefix+".linear_attn.in_proj_a"),
			linears.Make(layerPrefix+".linear_attn.in_proj_qkvz"),
			linears.Make(layerPrefix+".linear_attn.in_proj_ba"),
			cfg,
		)
		if err != nil {
			return nil, fmt.Errorf("layer %s: %w", layerPrefix, err)
		}
		lin.OutProj = linears.Make(layerPrefix + ".linear_attn.out_proj")

		convWeight := sanitizeConvWeight(tensors[layerPrefix+".linear_attn.conv1d.weight"])
		if convWeight == nil {
			convWeight = sanitizeConvWeight(tensors[layerPrefix+".linear_attn.conv1d"])
		}
		lin.NormWeight, _ = model.TensorAny(tensors,
			layerPrefix+".linear_attn.norm.weight",
			layerPrefix+".linear_attn.norm",
		)
		lin.DtBias, _ = model.TensorAny(tensors,
			layerPrefix+".linear_attn.dt_bias",
			layerPrefix+".linear_attn.dt_proj",
		)
		lin.ALog, _ = model.TensorAny(tensors,
			layerPrefix+".linear_attn.A_log",
			layerPrefix+".linear_attn.a_log",
		)
		if lin.ALog != nil {
			lin.AExp = mlx.Exp(lin.ALog.AsType(mlx.DTypeFloat32))
		}

		if lin.OutProj == nil {
			return nil, fmt.Errorf("layer %s: missing linear attention projections", layerPrefix)
		}
		if convWeight == nil || lin.NormWeight == nil || lin.DtBias == nil || lin.ALog == nil || lin.AExp == nil {
			return nil, fmt.Errorf("layer %s: missing linear attention state tensors", layerPrefix)
		}
		if convWeight.NumDims() != 2 {
			return nil, fmt.Errorf("layer %s: conv1d weight must be 2D after sanitization, got %dD", layerPrefix, convWeight.NumDims())
		}
		// MLX grouped conv expects [Cout, K, Cin/groups]; for depthwise
		// conv (groups=C) the [C, K] kernel becomes [C, K, 1].
		lin.Conv1D = nn.NewConv1d(mlx.ExpandDims(convWeight, 2), nil, 1, 0, 1, int32(convWeight.Dim(0)))

		layer.Linear = lin
	} else {
		attn := &FullAttention{}
		attn.QProj = linears.Make(layerPrefix + ".self_attn.q_proj")
		attn.KProj = linears.Make(layerPrefix + ".self_attn.k_proj")
		attn.VProj = linears.Make(layerPrefix + ".self_attn.v_proj")
		attn.OProj = linears.Make(layerPrefix + ".self_attn.o_proj")

		attn.QNorm = loadNorm(tensors, layerPrefix+".self_attn.q_norm.weight", shiftNorms, cfg.RMSNormEps)
		attn.KNorm = loadNorm(tensors, layerPrefix+".self_attn.k_norm.weight", shiftNorms, cfg.RMSNormEps)

		if attn.QProj == nil || attn.KProj == nil || attn.VProj == nil || attn.OProj == nil {
			return nil, fmt.Errorf("layer %s: missing full attention projections", layerPrefix)
		}
		if attn.QNorm == nil || attn.KNorm == nil {
			return nil, fmt.Errorf("layer %s: missing full attention q/k norms", layerPrefix)
		}
		layer.FullAttn = attn
	}

	if useMoE {
		moe := &SparseMoE{}
		moe.Gate = linears.Make(layerPrefix + ".mlp.gate")
		if moe.Gate == nil {
			return nil, fmt.Errorf("layer %s: missing moe gate", layerPrefix)
		}

		switchMLP, err := loadSwitchMLP(tensors, cfg, useQuantizedExperts, layerPrefix)
		if err != nil {
			return nil, fmt.Errorf("layer %s: %w", layerPrefix, err)
		}
		moe.SwitchMLP = switchMLP

		sharedGateProj := linears.Make(layerPrefix + ".mlp.shared_expert.gate_proj")
		sharedUpProj := linears.Make(layerPrefix + ".mlp.shared_expert.up_proj")
		sharedDownProj := linears.Make(layerPrefix + ".mlp.shared_expert.down_proj")
		if sharedGateProj != nil && sharedUpProj != nil && sharedDownProj != nil {
			moe.SharedExpert = &DenseMLP{
				GateProj: sharedGateProj,
				UpProj:   sharedUpProj,
				DownProj: sharedDownProj,
			}
			moe.SharedExpertGate = linears.Make(layerPrefix + ".mlp.shared_expert_gate")
		}

		layer.MLP = moe
	} else {
		mlp := &DenseMLP{
			GateProj: linears.Make(layerPrefix + ".mlp.gate_proj"),
			UpProj:   linears.Make(layerPrefix + ".mlp.up_proj"),
			DownProj: linears.Make(layerPrefix + ".mlp.down_proj"),
		}
		if mlp.GateProj == nil || mlp.UpProj == nil || mlp.DownProj == nil {
			return nil, fmt.Errorf("layer %s: missing dense mlp projections", layerPrefix)
		}
		layer.MLP = mlp
	}

	return layer, nil
}

// loadMTPHead builds the MTP head from the mtp.* tensors. Its single decoder
// layer is full attention even when the main stack is hybrid; lm_head and
// embeddings are shared with the target.
func (m *Model) loadMTPHead(linears model.LinearFactory, tensors map[string]*mlx.Array, useQuantizedExperts, shiftNorms bool) error {
	cfg := m.Config
	mtpPrefix := "mtp."

	head := &MTPHead{}
	head.Enorm = loadNorm(tensors, mtpPrefix+"pre_fc_norm_embedding.weight", shiftNorms, cfg.RMSNormEps)
	head.Hnorm = loadNorm(tensors, mtpPrefix+"pre_fc_norm_hidden.weight", shiftNorms, cfg.RMSNormEps)
	head.FC = linears.Make(mtpPrefix + "fc")
	head.Norm = loadNorm(tensors, mtpPrefix+"norm.weight", shiftNorms, cfg.RMSNormEps)
	if head.Enorm == nil || head.Hnorm == nil || head.FC == nil || head.Norm == nil {
		return fmt.Errorf("mtp head: missing enorm/hnorm/fc/norm tensors")
	}

	layer, err := loadLayer(linears, tensors, cfg, mtpPrefix+"layers.0", false, cfg.NumExperts > 0, useQuantizedExperts, shiftNorms)
	if err != nil {
		return err
	}
	head.Layer = layer

	m.MTP = head
	return nil
}

func (a *FullAttention) Forward(x *mlx.Array, b *batch.Batch, c cache.Layer, positions *mlx.Array, B, L int32, cfg *Config, mropeCos, mropeSin *mlx.Array) *mlx.Array {
	qg := a.QProj.Forward(x)
	qg = mlx.Reshape(qg, B, L, cfg.NumAttentionHeads, cfg.HeadDim*2)
	q := mlx.SliceStartStop(qg, []int32{0, 0, 0, 0}, []int32{B, L, cfg.NumAttentionHeads, cfg.HeadDim})
	gate := mlx.SliceStartStop(qg, []int32{0, 0, 0, cfg.HeadDim}, []int32{B, L, cfg.NumAttentionHeads, cfg.HeadDim * 2})
	gate = mlx.Reshape(gate, B, L, cfg.NumAttentionHeads*cfg.HeadDim)

	k := a.KProj.Forward(x)
	v := a.VProj.Forward(x)
	k = mlx.Reshape(k, B, L, cfg.NumKeyValueHeads, cfg.HeadDim)
	v = mlx.Reshape(v, B, L, cfg.NumKeyValueHeads, cfg.HeadDim)

	q = a.QNorm.Forward(q, cfg.RMSNormEps)
	k = a.KNorm.Forward(k, cfg.RMSNormEps)

	q = mlx.Transpose(q, 0, 2, 1, 3)
	k = mlx.Transpose(k, 0, 2, 1, 3)
	v = mlx.Transpose(v, 0, 2, 1, 3)

	if mropeCos != nil {
		q = applyMRoPE(q, mropeCos, mropeSin, cfg.RopeDim)
		k = applyMRoPE(k, mropeCos, mropeSin, cfg.RopeDim)
	} else {
		q = mlx.RoPEWithFreqs(q, int(cfg.RopeDim), false, cfg.RopeTheta, 1.0, positions, cfg.RopeFreqs)
		k = mlx.RoPEWithFreqs(k, int(cfg.RopeDim), false, cfg.RopeTheta, 1.0, positions, cfg.RopeFreqs)
		if cfg.RopeScale != nil {
			q = nn.ScaleRotaryPart(q, int(cfg.RopeDim), *cfg.RopeScale)
			k = nn.ScaleRotaryPart(k, int(cfg.RopeDim), *cfg.RopeScale)
		}
	}

	var kv nn.SDPAOption
	if c != nil {
		history := c.(cache.Attention).Update(b, k, v)
		kv = nn.WithKVHistory(history)
	} else {
		kv = nn.WithKV(k, v, b.SeqQueryLens)
	}
	mask := nn.CausalMask()
	if cfg.NoncausalFullAttention {
		mask = nn.AttentionMask{}
	}
	if len(b.Layout) == 1 {
		if layout, ok := b.Layout[0].(*IsolatedLayout); ok {
			if cached, found := b.Memo.Get(layout); found {
				mask = cached.(nn.AttentionMask)
			} else {
				mask = layout.attentionMask(L)
				b.Memo.Put(layout, mask)
			}
		}
	}
	out := nn.ScaledDotProductAttention(b, q, cfg.Scale, kv, nn.WithMask(mask))
	out = mlx.Reshape(mlx.Transpose(out, 0, 2, 1, 3), B, L, cfg.NumAttentionHeads*cfg.HeadDim)
	gateSigmoid := mlx.Sigmoid(gate)
	out = mlx.Mul(out, gateSigmoid)
	out = a.OProj.Forward(out)
	return out
}

func (g *GatedDeltaNet) Forward(x *mlx.Array, b *batch.Batch, c cache.Layer, B, L int32, cfg *Config) *mlx.Array {
	keyDim := cfg.LinearNumKeyHeads * cfg.LinearKeyHeadDim
	valueDim := cfg.LinearNumValueHeads * cfg.LinearValueHeadDim
	qkvDim := 2*keyDim + valueDim

	mixedQKVZ := g.InProjQKVZ.Forward(x)
	mixedBA := g.InProjBA.Forward(x)
	qkv := mlx.SliceStartStop(mixedQKVZ, []int32{0, 0, 0}, []int32{B, L, qkvDim})
	z := mlx.SliceStartStop(mixedQKVZ, []int32{0, 0, qkvDim}, []int32{B, L, qkvDim + valueDim})
	z = mlx.Reshape(z, B, L, cfg.LinearNumValueHeads, cfg.LinearValueHeadDim)
	convTail := cfg.LinearConvKernelDim - 1
	var rc cache.Recurrent
	// A speculative verification batch defers its recurrent inputs and
	// resolves them once acceptance picks each row's rollback boundary, so
	// the conv and the scan run unsegmented instead of capturing per-token
	// states: no snapshot splits are requested, and the conv window defers
	// with the scan for resolve to reconstruct each boundary's tail from.
	deferred, canDefer := c.(cache.RecurrentReplay)
	canDefer = canDefer && B > 1 && L > 1
	var splits []int
	opts := make([]nn.RecurrentOption, 0, 3)
	opts = append(opts, nn.WithConvSiLU())
	if cfg.PreciseGatedDeltaDecay {
		opts = append(opts, nn.WithPreciseGatedDeltaDecay())
	}
	if typed, ok := c.(cache.Recurrent); ok {
		rc = typed
		opts = append(opts, nn.WithRecurrentHistory(rc.Get(b, x.DType())))
		// When the cache has scheduled per-token snapshots and the forward
		// captures them, segment the recurrent kernels at the interior
		// offsets so each boundary state can be captured.
		if !canDefer {
			if splits = rc.SnapshotSplits(int(L)); len(splits) > 0 {
				opts = append(opts, nn.WithSnapshotSplits(splits))
			}
		}
	} else {
		opts = append(opts, nn.WithRecurrentState(
			mlx.Zeros(x.DType(), int(B), int(convTail), qkv.Dim(2)),
			mlx.Zeros(mlx.DTypeFloat32, int(B), int(cfg.LinearNumValueHeads), int(cfg.LinearValueHeadDim), int(cfg.LinearKeyHeadDim)),
		))
	}

	var convOut, window *mlx.Array
	var convStates, deltaStates []*mlx.Array
	var out, end *mlx.Array
	var replay nn.GatedDeltaReplay
	if canDefer {
		convOut, window = nn.CausalConv1DWindow(b, qkv, g.Conv1D, int(convTail), opts...)
		out, end, replay = nn.GatedDeltaForReplay(b, convOut, mixedBA, g.DtBias, g.AExp, opts...)
	} else {
		convOut, convStates = nn.CausalConv1D(b, qkv, g.Conv1D, int(convTail), opts...)
		out, deltaStates = nn.GatedDelta(b, convOut, mixedBA, g.DtBias, g.AExp, opts...)
	}
	outDType := out.DType()
	out = mlx.RMSNormFn(out, g.NormWeight, cfg.RMSNormEps)
	out = mlx.Mul(out.AsType(mlx.DTypeFloat32), mlx.SiLU(z.AsType(mlx.DTypeFloat32))).AsType(outDType)
	out = mlx.Reshape(out, B, L, valueDim)
	out = g.OutProj.Forward(out)
	if canDefer {
		deferred.PutReplay(b, window, end, replay)
	} else if rc != nil {
		rc.Put(b, convStates, deltaStates)
	}
	return out
}

func (m *DenseMLP) Forward(x *mlx.Array, _ *Config) *mlx.Array {
	return m.DownProj.Forward(nn.SwiGLU(m.GateProj, m.UpProj, x))
}

func (s *SwitchMLP) Forward(x *mlx.Array, indices *mlx.Array, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	down, slots := s.forwardRouted(x, indices, cfg)
	if slots != nil {
		down = mlx.Take(down, slots, 0)
	}
	return mlx.Reshape(down, B, L, cfg.NumExpertsPerTok, cfg.HiddenSize)
}

// forwardRouted multiplies x by each route's expert and returns the routed
// outputs flat, [rows*topK, hidden]. Rows sit in route order, or in the
// expert-sorted order the routed GEMMs ran in with slots, the map from each
// route position to its row, when the forward sorted the routes.
func (s *SwitchMLP) forwardRouted(x, indices *mlx.Array, cfg *Config) (routed, slots *mlx.Array) {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	topK := cfg.NumExpertsPerTok
	rows := B * L
	n := rows * topK

	xFlat := mlx.Reshape(mlx.ExpandDims(mlx.ExpandDims(x, -2), -2), rows, 1, 1, cfg.HiddenSize)
	idxFlat := mlx.Reshape(indices, rows, topK)

	doSort := rows >= 64
	if doSort {
		// The counting scatter orders the routes expert-major without the
		// sort pair; the GEMMs only need each expert's rows contiguous.
		if xSorted, idsSorted, s := MoERouteScatter(mlx.Reshape(x, rows, cfg.HiddenSize), idxFlat, int(topK), int(cfg.NumExperts)); s != nil {
			xFlat = mlx.Reshape(xSorted, n, 1, 1, cfg.HiddenSize)
			idxFlat = idsSorted
			slots = s
		} else {
			idxAll := mlx.Flatten(idxFlat)
			order := mlx.Argsort(idxAll, 0)
			slots = mlx.Argsort(order, 0)
			xFlat = mlx.ExpandDims(mlx.Take(mlx.Squeeze(xFlat, 1), mlx.FloorDivideScalar(order, topK), 0), 1)
			idxFlat = mlx.Reshape(mlx.Take(idxAll, order, 0), n, 1)
		}
	}

	var gate, up, down *mlx.Array
	if s.GateUpWeightQ != nil {
		gateUp := mlx.GatherQMM(xFlat, s.GateUpWeightQ, s.GateUpScales, s.GateUpBias,
			nil, idxFlat, true, s.GateUpGroupSize, s.GateUpBits, s.GateUpMode,
			s.GateUpGlobalScales, doSort)
		gate, up = splitLastAxisHalves(gateUp)
	} else if s.GateUpWeight != nil {
		gateUp := mlx.GatherMM(xFlat, s.GateUpWeight, nil, idxFlat, doSort)
		gate, up = splitLastAxisHalves(gateUp)
	} else {
		if s.GateWeightQ != nil {
			gate = mlx.GatherQMM(xFlat, s.GateWeightQ, s.GateScales, s.GateBiases,
				nil, idxFlat, true, s.GateGroupSize, s.GateBits, s.GateMode,
				s.GateGlobalScales, doSort)
		} else {
			gate = mlx.GatherMM(xFlat, s.GateWeight, nil, idxFlat, doSort)
		}
		if s.UpWeightQ != nil {
			up = mlx.GatherQMM(xFlat, s.UpWeightQ, s.UpScales, s.UpBiases,
				nil, idxFlat, true, s.UpGroupSize, s.UpBits, s.UpMode,
				s.UpGlobalScales, doSort)
		} else {
			up = mlx.GatherMM(xFlat, s.UpWeight, nil, idxFlat, doSort)
		}
	}
	hidden := mlx.SwiGLU(gate, up)
	if s.DownWeightQ != nil {
		down = mlx.GatherQMM(hidden, s.DownWeightQ, s.DownScales, s.DownBiases,
			nil, idxFlat, true, s.DownGroupSize, s.DownBits, s.DownMode,
			s.DownGlobalScales, doSort)
	} else {
		down = mlx.GatherMM(hidden, s.DownWeight, nil, idxFlat, doSort)
	}

	if doSort {
		// The routed GEMM's outputs sit in the expert-sorted order.
		return mlx.Squeeze(mlx.Squeeze(down, 2), 1), slots
	}
	return mlx.Reshape(down, n, cfg.HiddenSize), nil
}

func (m *SparseMoE) Forward(x *mlx.Array, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	rows := B * L
	topK := cfg.NumExpertsPerTok

	logits := m.Gate.Forward(x)
	// The router kernel renormalizes the chosen experts' probabilities, so it
	// stands in for the graph only while the config renormalizes too.
	var indices, scores *mlx.Array
	if cfg.NormTopKProb && topK > 1 {
		indices, scores = RouteSoftmaxTopK(logits, int(topK))
	}
	if indices != nil {
		// The fused path reads the rows flat; only the wider fallbacks below
		// want [B, L, topK].
		indices, scores = indices.Reshape(int(B), int(L), int(topK)), scores.Reshape(int(B), int(L), int(topK))
	} else {
		probs := mlx.SoftmaxAxis(logits, -1, true)
		neg := mlx.Neg(probs)
		inds := mlx.Argpartition(neg, int(topK)-1, -1)
		shape := inds.Dims()
		inds = mlx.SliceStartStop(inds, []int32{0, 0, 0}, []int32{int32(shape[0]), int32(shape[1]), topK})

		scores = mlx.TakeAlongAxis(probs, inds, -1)
		if cfg.NormTopKProb && topK > 1 {
			sumScores := mlx.Sum(scores, -1, true)
			scores = mlx.Div(scores, sumScores)
		}
		indices = inds
	}

	var shared, sharedGate *mlx.Array
	if m.SharedExpert != nil {
		shared = m.SharedExpert.Forward(x, cfg)
		if m.SharedExpertGate != nil {
			sharedGate = m.SharedExpertGate.Forward(x)
		}
	}

	if rows < 64 && shared != nil && sharedGate != nil {
		if out := m.fusedExperts(x, indices, scores, shared, sharedGate, int(topK)); out != nil {
			return out
		}
	}

	down, slots := m.SwitchMLP.forwardRouted(x, indices, cfg)
	if slots != nil {
		// The routed GEMM's outputs sit in the expert-sorted order; the
		// combine gathers each row's routes through the slot map instead of a
		// whole separate permutation pass over them. Both combines need the
		// shared expert the kernels gate in their epilogue.
		if shared != nil && sharedGate != nil {
			if out := MoECombineSorted(down, slots, mlx.Reshape(scores, rows, topK),
				mlx.Reshape(shared, rows, cfg.HiddenSize), mlx.Reshape(sharedGate, rows, 1), int(topK)); out != nil {
				return mlx.Reshape(out, B, L, cfg.HiddenSize)
			}
		}
		down = mlx.Take(down, slots, 0)
	}
	if shared != nil && sharedGate != nil {
		if out := MoECombine(mlx.Reshape(down, rows, topK, cfg.HiddenSize), mlx.Reshape(scores, rows, topK),
			mlx.Reshape(shared, rows, cfg.HiddenSize), mlx.Reshape(sharedGate, rows, 1)); out != nil {
			return mlx.Reshape(out, B, L, cfg.HiddenSize)
		}
	}

	expertOut := mlx.Reshape(down, B, L, topK, cfg.HiddenSize)
	y := mlx.Sum(mlx.Mul(expertOut, mlx.ExpandDims(scores, -1)), 2, false)

	if m.SharedExpert != nil {
		if sharedGate != nil {
			shared = mlx.Mul(shared, mlx.Sigmoid(sharedGate))
		}
		y = mlx.Add(y, shared)
	}

	return mlx.Reshape(y, B, L, cfg.HiddenSize)
}

// fusedExperts runs the routed experts of a short forward through the two
// Metal kernels, which read every selected expert once and finish the
// SwiGLU, the weighted route sum and the gated shared expert in their
// epilogues. It returns nil when the kernels cannot take the inputs.
func (m *SparseMoE) fusedExperts(x, indices, scores, shared, sharedGate *mlx.Array, topK int) *mlx.Array {
	s := m.SwitchMLP
	if s.GateUpKernelScale == nil || s.DownKernelScale == nil {
		return nil
	}
	hidden := MoEGateUpSwiGLU(x, s.GateUpWeightQ, s.GateUpScales, s.GateUpKernelScale, indices, topK)
	if hidden == nil {
		return nil
	}
	return MoEDownCombine(hidden, s.DownWeightQ, s.DownScales, s.DownKernelScale, indices, scores, shared, sharedGate, topK)
}

func (l *Layer) Forward(x *mlx.Array, b *batch.Batch, c cache.Layer, positions *mlx.Array, B, L int32, cfg *Config, mropeCos, mropeSin *mlx.Array) *mlx.Array {
	var r *mlx.Array
	normed := l.InputNorm.Forward(x, cfg.RMSNormEps)
	if l.IsLinear {
		if len(b.Layout) == 1 {
			if layout, ok := b.Layout[0].(*IsolatedLayout); ok {
				r = l.Linear.forwardIsolated(normed, b, cfg, layout)
			} else {
				r = l.Linear.Forward(normed, b, c, B, L, cfg)
			}
		} else {
			r = l.Linear.Forward(normed, b, c, B, L, cfg)
		}
	} else {
		r = l.FullAttn.Forward(normed, b, c, positions, B, L, cfg, mropeCos, mropeSin)
	}
	h := mlx.Add(x, r)
	r = l.MLP.Forward(l.PostAttentionNorm.Forward(h, cfg.RMSNormEps), cfg)
	return mlx.Add(h, r)
}

func (m *Model) Forward(b *batch.Batch, caches []cache.Layer) (hidden, auxHidden *mlx.Array) {
	dims := b.InputIDs.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	positions := mlx.FromValues(b.SeqOffsets, len(b.SeqOffsets))

	h := m.EmbedTokens.Forward(b.InputIDs)
	if len(b.Media) > 0 {
		h = m.scatterMedia(h, b, 0)
	}

	// One shared table pair per forward: every full-attention layer applies
	// the same chunk positions.
	var mropeCos, mropeSin *mlx.Array
	if mp := ropePositions(b, L); mp != nil {
		mropeCos, mropeSin = mropeCosSin(m.Config, mp, L)
	}

	var features []*mlx.Array
	for i, layer := range m.Layers {
		var c cache.Layer
		if caches != nil && i < len(caches) {
			c = caches[i]
		}
		h = layer.Forward(h, b, c, positions, B, L, m.Config, mropeCos, mropeSin)
		if slices.Contains(m.auxHiddenLayers, i) {
			features = append(features, h)
		}
	}
	out := m.Norm.Forward(h, m.RMSNormEps)
	if len(features) > 0 {
		return out, mlx.Concatenate(features, -1)
	}
	return out, out
}

func (m *Model) Unembed(x *mlx.Array) *mlx.Array {
	return m.LMHead.Forward(x)
}

// mtpDraft is the model viewed as its own draft: the same struct, carrying
// the DraftModel method set for the inline MTP head.
type mtpDraft Model

// NewCaches builds the MTP head's KV cache.
func (m *mtpDraft) NewCaches() []cache.Cache {
	if m.MTP == nil {
		return nil
	}
	return []cache.Cache{cache.NewKVCache()}
}

// LoadWeights does nothing: an inline head's weights load with the target's.
func (m *mtpDraft) LoadWeights(map[string]*mlx.Array) error { return nil }

func (m *mtpDraft) Unembed(x *mlx.Array) *mlx.Array { return (*Model)(m).Unembed(x) }

// SelfDraft returns the model's drafting view, or nil when no MTP head was
// loaded. The methods exist either way, so this is what decides availability.
func (m *Model) SelfDraft() model.DraftModel {
	if m.MTP == nil {
		return nil
	}
	return (*mtpDraft)(m)
}

// Forward runs one MTP step; the head's hidden also serves as the aux
// hidden seeding the next step.
func (m *mtpDraft) Forward(b *batch.Batch, _, draftCaches []cache.Layer) (hidden, auxHidden *mlx.Array) {
	dims := b.InputIDs.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	positions := mlx.FromValues(b.SeqOffsets, len(b.SeqOffsets))

	raw := m.EmbedTokens.Forward(b.InputIDs)
	if len(b.Media) > 0 {
		// The pair at slot S embeds the look-ahead token S+1, so each row's
		// column 0 holds the prompt token one past its offset.
		raw = (*Model)(m).scatterMedia(raw, b, 1)
	}
	emb := m.MTP.Enorm.Forward(raw, m.RMSNormEps)
	h := m.MTP.Hnorm.Forward(b.Hidden, m.RMSNormEps)
	fused := m.MTP.FC.Forward(emb.Concatenate(-1, h))

	var mropeCos, mropeSin *mlx.Array
	if mp := ropePositions(b, L); mp != nil {
		mropeCos, mropeSin = mropeCosSin(m.Config, mp, L)
	}

	out := m.MTP.Layer.Forward(fused, b, draftCaches[0], positions, B, L, m.Config, mropeCos, mropeSin)
	hidden = m.MTP.Norm.Forward(out, m.RMSNormEps)
	return hidden, hidden
}

func (m *Model) NumLayers() int {
	return len(m.Layers)
}

func (m *Model) MaxContextLength() int {
	return int(m.MaxPositionEmbeddings)
}

func (m *Model) Tokenizer() *tokenizer.Tokenizer {
	return m.tok
}

func (m *Model) NewCaches() []cache.Cache {
	caches := make([]cache.Cache, len(m.Layers))
	convTail := m.LinearConvKernelDim - 1
	convDim := 2*m.LinearNumKeyHeads*m.LinearKeyHeadDim + m.LinearNumValueHeads*m.LinearValueHeadDim
	for i, layer := range m.Layers {
		if layer.IsLinear {
			caches[i] = cache.NewRecurrentCache(convTail, convDim, m.LinearNumValueHeads, m.LinearValueHeadDim, m.LinearKeyHeadDim)
		} else {
			caches[i] = cache.NewKVCache()
		}
	}
	return caches
}

// SetAuxHiddenLayers taps the listed layers' outputs, which Forward then
// returns concatenated as the draft-conditioning features.
func (m *Model) SetAuxHiddenLayers(layers []int) { m.auxHiddenLayers = append([]int(nil), layers...) }

// TokenEmbeddings is the raw lookup, for a draft that embeds with the
// target's table.
func (m *Model) TokenEmbeddings(ids *mlx.Array) *mlx.Array { return m.EmbedTokens.Forward(ids) }

// RawLogits is the head projection without any output decoration.
func (m *Model) RawLogits(hidden *mlx.Array) *mlx.Array { return m.LMHead.Forward(hidden) }
