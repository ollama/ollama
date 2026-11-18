// Package dflash implements the DFlash block-diffusion draft model:
// qwen3-shaped layers drafting a whole block per forward, conditioned on
// tapped target hidden states as key/value context.
package dflash

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func init() {
	model.RegisterDraft("DFlash2DraftModel", newModel2)
	model.RegisterDraft("DFlashDraftModel", func(root *model.Root, target model.Model) (model.DraftModel, error) {
		return newModel(root, target, false)
	})
	model.RegisterDraft("DFlashLagunaForCausalLM", func(root *model.Root, target model.Model) (model.DraftModel, error) {
		return newModel(root, target, true)
	})
	model.RegisterDraft("MuseGlimmerAssistantModel", func(root *model.Root, target model.Model) (model.DraftModel, error) {
		return newModel(root, target, false)
	})
}

var _ model.BlockDraft = (*Model)(nil)

// Bound allocations driven by draft metadata before weights are inspected.
const (
	maxDraftLayers = 1024
	maxBlockSize   = 1024
	// The selector scores every pair of its top_k candidates.
	maxSelectorTopK = 64
)

type Config struct {
	HiddenSize        int32
	NumHiddenLayers   int32
	NumAttentionHeads int32
	NumKeyValueHeads  int32
	HeadDim           int32
	RMSNormEps        float32
	RopeTheta         float32
	Scale             float32
	SlidingWindow     int32
	LayerTypes        []string
	NoRoPELayers      []int

	BlockSize      int
	MaskTokenID    int32
	VocabSize      int32
	TargetLayerIDs []int
	HasOwnLMHead   bool

	// RopeInterleaved selects the draft's rotary pairing convention:
	// true pairs adjacent dims (torch view_as_complex over pairs, the glimmer
	// publisher convention); false pairs split halves (HF rotate_half, the
	// laguna convention). Defaults to false for backwards compatibility with
	// laguna drafts.
	RopeInterleaved bool

	// Causal, when set, overrides every layer's attention direction;
	// otherwise only sliding layers run causal.
	Causal *bool
	// isCausal is the checkpoint's top-level is_causal, which only DFlash2 reads.
	isCausal *bool

	ConvGroupSize  int
	ConvKernelSize int
	SelectorRank   int
	SelectorTopK   int

	// FinalLogitSoftcap, when positive, caps the selector's candidate scores
	// as cap*tanh(x/cap): the unary logits before the edge correction is added,
	// or the corrected scores when SoftcapAfterCorrection.
	FinalLogitSoftcap      float32
	SoftcapAfterCorrection bool
}

// draftTarget is what dflash requires of its target beyond model.Model.
type draftTarget interface {
	model.Model

	// TokenEmbeddings borrows the target table and its input scaling; the
	// draft has no table of its own.
	TokenEmbeddings(ids *mlx.Array) *mlx.Array

	// RawLogits is the raw head projection, skipping any output decoration
	// the target's own Unembed applies.
	RawLogits(hidden *mlx.Array) *mlx.Array

	// SetAuxHiddenLayers taps layer outputs: id i means the hidden state
	// after layer i, the same convention as checkpoint target_layer_ids.
	SetAuxHiddenLayers(layers []int)

	// NumLayers is used to validate the config's tap ids.
	NumLayers() int
}

type Model struct {
	FC         nn.LinearLayer
	LMHead     nn.LinearLayer
	HiddenNorm *nn.RMSNorm
	Norm       *nn.RMSNorm
	Layers     []*Layer

	// AuxNorms, when shipped, normalize each target slice before fusion.
	AuxNorms []*nn.RMSNorm

	// ctxLayerNorm passes context rows through each layer's input norm, a
	// laguna convention that neither tensors nor config indicate.
	ctxLayerNorm bool

	*Config

	target draftTarget

	tensorPrefix string

	QuantGroupSize int
	QuantBits      int
	QuantMode      string
	TensorQuant    map[string]*model.TensorQuantInfo
}

type Layer struct {
	InputNorm    *nn.RMSNorm
	PostAttnNorm *nn.RMSNorm
	Attention    *Attention
	MLP          *MLP
	IsSliding    bool
	IsCausal     bool
	// DFlash2's convolutions around each sublayer; nil for DFlash, where they pass through.
	AttentionConv *convolution
	MLPConv       *convolution
}

// Attention holds a q projection and a fused k|v projection: split
// checkpoints are stacked at load, fused ones sliced. Context rows produce
// no queries, so the context path uses only KVProj.
type Attention struct {
	QProj  nn.LinearLayer
	KVProj nn.LinearLayer
	GProj  nn.LinearLayer
	OProj  nn.LinearLayer
	QNorm  *nn.RMSNorm
	KNorm  *nn.RMSNorm
	NoRoPE bool

	// ctxInputNorm applies the layer's input norm to context rows (laguna).
	ctxInputNorm *nn.RMSNorm
}

type MLP struct {
	// GateUpProj is gate|up stacked at load; SwiGLU splits the halves.
	GateUpProj nn.LinearLayer
	DownProj   nn.LinearLayer
}

func parseConfig(data []byte) (*Config, error) {
	var raw struct {
		HiddenSize        int32   `json:"hidden_size"`
		NumHiddenLayers   int32   `json:"num_hidden_layers"`
		NumAttentionHeads int32   `json:"num_attention_heads"`
		NumKeyValueHeads  int32   `json:"num_key_value_heads"`
		HeadDim           int32   `json:"head_dim"`
		RMSNormEps        float32 `json:"rms_norm_eps"`
		RopeTheta         float32 `json:"rope_theta"`
		RopeParameters    struct {
			RopeTheta float32 `json:"rope_theta"`
		} `json:"rope_parameters"`
		BlockSize    int   `json:"block_size"`
		IsCausal     *bool `json:"is_causal"`
		DFlashConfig struct {
			BlockSize       int    `json:"block_size"`
			MaskTokenID     *int32 `json:"mask_token_id"`
			TargetLayerIDs  []int  `json:"target_layer_ids"`
			NumTargetLayers int    `json:"num_target_layers"`
			Causal          *bool  `json:"causal"`
			ConvGroupSize   int    `json:"conv_group_size"`
			ConvKernelSize  int    `json:"conv_kernel_size"`
			SelectorRank    int    `json:"selector_rank"`
			SelectorTopK    int    `json:"selector_top_k"`
			// Softcap is an optional float; mode defaults to before_correction.
			Softcap     float32 `json:"final_logit_softcapping"`
			SoftcapMode string  `json:"selector_softcap_mode"`
		} `json:"dflash_config"`
		NumTargetLayers int      `json:"num_target_layers"`
		VocabSize       int32    `json:"vocab_size"`
		HasOwnLMHead    bool     `json:"has_own_lm_head"`
		LayerTypes      []string `json:"layer_types"`
		NoRoPELayers    []int    `json:"no_rope_layers"`
		SlidingWindow   int32    `json:"sliding_window"`
		RopeInterleaved *bool    `json:"rope_interleaved"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse dflash config: %w", err)
	}

	cfg := &Config{
		HiddenSize:        raw.HiddenSize,
		NumHiddenLayers:   raw.NumHiddenLayers,
		NumAttentionHeads: raw.NumAttentionHeads,
		NumKeyValueHeads:  raw.NumKeyValueHeads,
		HeadDim:           raw.HeadDim,
		RMSNormEps:        raw.RMSNormEps,
		RopeTheta:         raw.RopeTheta,
		SlidingWindow:     raw.SlidingWindow,
		LayerTypes:        raw.LayerTypes,
		NoRoPELayers:      raw.NoRoPELayers,
		BlockSize:         raw.DFlashConfig.BlockSize,
		VocabSize:         raw.VocabSize,
		HasOwnLMHead:      raw.HasOwnLMHead,
		TargetLayerIDs:    raw.DFlashConfig.TargetLayerIDs,
		Causal:            raw.DFlashConfig.Causal,
		isCausal:          raw.IsCausal,
		ConvGroupSize:     raw.DFlashConfig.ConvGroupSize,
		ConvKernelSize:    raw.DFlashConfig.ConvKernelSize,
		SelectorRank:      raw.DFlashConfig.SelectorRank,
		SelectorTopK:      raw.DFlashConfig.SelectorTopK,
		FinalLogitSoftcap: raw.DFlashConfig.Softcap,
	}
	switch raw.DFlashConfig.SoftcapMode {
	case "", "before_correction":
	case "after_correction":
		cfg.SoftcapAfterCorrection = true
	default:
		return nil, fmt.Errorf("unsupported dflash selector_softcap_mode %q", raw.DFlashConfig.SoftcapMode)
	}
	if cfg.FinalLogitSoftcap < 0 || math.IsNaN(float64(cfg.FinalLogitSoftcap)) || math.IsInf(float64(cfg.FinalLogitSoftcap), 0) {
		return nil, fmt.Errorf("dflash final_logit_softcapping must be a finite non-negative number, got %g", cfg.FinalLogitSoftcap)
	}
	if cfg.HiddenSize <= 0 || cfg.NumHiddenLayers <= 0 || cfg.NumAttentionHeads <= 0 || cfg.NumKeyValueHeads <= 0 || cfg.HeadDim <= 0 {
		return nil, fmt.Errorf("dflash dimensions must be positive: hidden_size %d, num_hidden_layers %d, num_attention_heads %d, num_key_value_heads %d, head_dim %d", cfg.HiddenSize, cfg.NumHiddenLayers, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim)
	}
	if cfg.NumHiddenLayers > maxDraftLayers {
		return nil, fmt.Errorf("dflash num_hidden_layers %d exceeds supported maximum %d", cfg.NumHiddenLayers, maxDraftLayers)
	}
	for _, id := range cfg.NoRoPELayers {
		if id < 0 || id >= int(cfg.NumHiddenLayers) {
			return nil, fmt.Errorf("dflash no_rope_layers index %d out of range for %d layers", id, cfg.NumHiddenLayers)
		}
	}
	// The fused projection holds the query, key and value rows.
	if (int64(cfg.NumAttentionHeads)+2*int64(cfg.NumKeyValueHeads))*int64(cfg.HeadDim) > math.MaxInt32 {
		return nil, fmt.Errorf("dflash attention projection dimensions exceed int32")
	}
	if cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 || cfg.HeadDim%2 != 0 {
		return nil, fmt.Errorf("dflash requires divisible query/KV head counts and an even head dimension: num_attention_heads %d, num_key_value_heads %d, head_dim %d", cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim)
	}
	if raw.RopeInterleaved != nil {
		cfg.RopeInterleaved = *raw.RopeInterleaved
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = raw.RopeParameters.RopeTheta
	}
	if cfg.BlockSize == 0 {
		cfg.BlockSize = raw.BlockSize
	}
	cfg.Scale = float32(math.Pow(float64(cfg.HeadDim), -0.5))

	if cfg.BlockSize < 2 || cfg.BlockSize > maxBlockSize {
		return nil, fmt.Errorf("dflash block size %d must be in [2, %d]", cfg.BlockSize, maxBlockSize)
	}
	if raw.DFlashConfig.MaskTokenID == nil {
		return nil, fmt.Errorf("dflash config missing mask_token_id")
	}
	cfg.MaskTokenID = *raw.DFlashConfig.MaskTokenID
	if len(cfg.TargetLayerIDs) == 0 {
		return nil, fmt.Errorf("dflash config missing target_layer_ids")
	}
	for i, id := range cfg.TargetLayerIDs {
		if id < 0 || (i > 0 && id <= cfg.TargetLayerIDs[i-1]) {
			return nil, fmt.Errorf("dflash target_layer_ids must be ascending and non-negative")
		}
	}
	// A tap equal to the layer count reads the final norm's output, which only
	// some targets provide; newModel checks it against the target.
	if n := max(raw.NumTargetLayers, raw.DFlashConfig.NumTargetLayers); n > 0 && cfg.TargetLayerIDs[len(cfg.TargetLayerIDs)-1] > n {
		return nil, fmt.Errorf("dflash target layer %d out of range for %d target layers",
			cfg.TargetLayerIDs[len(cfg.TargetLayerIDs)-1], n)
	}
	if len(cfg.LayerTypes) == 0 {
		cfg.LayerTypes = make([]string, cfg.NumHiddenLayers)
		for i := range cfg.LayerTypes {
			cfg.LayerTypes[i] = "full_attention"
		}
	}
	if len(cfg.LayerTypes) != int(cfg.NumHiddenLayers) {
		return nil, fmt.Errorf("dflash layer_types length %d != num_hidden_layers %d", len(cfg.LayerTypes), cfg.NumHiddenLayers)
	}
	for _, t := range cfg.LayerTypes {
		switch t {
		case "full_attention":
		case "sliding_attention":
			if cfg.SlidingWindow <= 0 {
				return nil, fmt.Errorf("dflash sliding_attention layers require sliding_window")
			}
		default:
			return nil, fmt.Errorf("unsupported dflash layer type %q", t)
		}
	}
	return cfg, nil
}

func newModel(root *model.Root, targetModel model.Model, ctxLayerNorm bool) (*Model, error) {
	if root == nil || root.Draft == nil {
		return nil, fmt.Errorf("draft metadata missing")
	}

	configPath := root.Draft.Config
	if configPath == "" {
		configPath = "draft/config.json"
	}
	configData, err := root.Manifest.ReadConfig(configPath)
	if err != nil {
		return nil, fmt.Errorf("load draft config: %w", err)
	}
	cfg, err := parseConfig(configData)
	if err != nil {
		return nil, err
	}

	target, ok := targetModel.(draftTarget)
	if !ok {
		return nil, fmt.Errorf("dflash draft is not supported with this target model")
	}

	var trained struct {
		NumTargetLayers int `json:"num_target_layers"`
		DFlashConfig    struct {
			NumTargetLayers int `json:"num_target_layers"`
		} `json:"dflash_config"`
	}
	_ = json.Unmarshal(configData, &trained)
	if n := max(trained.NumTargetLayers, trained.DFlashConfig.NumTargetLayers); n > 0 && n != target.NumLayers() {
		return nil, fmt.Errorf("dflash draft trained for %d target layers, target has %d", n, target.NumLayers())
	}
	finalNorm := false
	if t, ok := target.(interface{ FinalNormTap() bool }); ok {
		finalNorm = t.FinalNormTap()
	}
	if last := cfg.TargetLayerIDs[len(cfg.TargetLayerIDs)-1]; last > target.NumLayers() || (last == target.NumLayers() && !finalNorm) {
		return nil, fmt.Errorf("dflash target layer %d out of range for %d target layers", last, target.NumLayers())
	}

	// The manifest can pair any draft with any target; probe the borrowed
	// table and head (static shapes, nothing evaluated) to verify the fit.
	emb := target.TokenEmbeddings(mlx.FromValues([]int32{0}, 1, 1))
	if w := emb.Dim(2); w != int(cfg.HiddenSize) {
		return nil, fmt.Errorf("dflash draft trained for hidden size %d, target has %d", cfg.HiddenSize, w)
	}
	// A target may score a prefix of the draft's vocabulary, leaving out the
	// padded rows a checkpoint stores but never predicts.
	vocab := target.RawLogits(emb).Dim(2)
	if cfg.VocabSize > 0 && vocab > int(cfg.VocabSize) {
		return nil, fmt.Errorf("dflash draft trained for a %d-token vocabulary, target has %d", cfg.VocabSize, vocab)
	}
	if cfg.MaskTokenID < 0 || int(cfg.MaskTokenID) >= vocab {
		return nil, fmt.Errorf("dflash mask token %d outside the target's %d-token vocabulary", cfg.MaskTokenID, vocab)
	}
	target.SetAuxHiddenLayers(cfg.TargetLayerIDs)

	tensorPrefix := root.Draft.TensorPrefix
	if tensorPrefix == "" {
		tensorPrefix = "draft."
	}

	m := &Model{
		Config:       cfg,
		target:       target,
		ctxLayerNorm: ctxLayerNorm,
		tensorPrefix: tensorPrefix,
		Layers:       make([]*Layer, cfg.NumHiddenLayers),
	}
	m.QuantGroupSize, m.QuantBits, m.QuantMode, m.TensorQuant = root.Quantization()
	return m, nil
}

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	prefix := m.tensorPrefix
	linears := model.NewLinearFactory(tensors, m.QuantGroupSize, m.QuantBits, m.QuantMode, m.TensorQuant)

	if m.FC = linears.Make(prefix + "fc"); m.FC == nil {
		return fmt.Errorf("missing dflash fc weight")
	}
	if m.HasOwnLMHead {
		m.LMHead = linears.Make(prefix + "lm_head")
		if m.LMHead == nil {
			return fmt.Errorf("dflash config requires its own lm_head weight")
		}
	}
	for name, dst := range map[string]**nn.RMSNorm{
		"hidden_norm.weight": &m.HiddenNorm,
		"norm.weight":        &m.Norm,
	} {
		w := tensors[prefix+name]
		if w == nil {
			return fmt.Errorf("missing dflash %s", name)
		}
		*dst = nn.NewRMSNorm(w, m.RMSNormEps)
	}

	for i := 0; ; i++ {
		w := tensors[fmt.Sprintf("%saux_hidden_norms.%d.weight", prefix, i)]
		if w == nil {
			break
		}
		m.AuxNorms = append(m.AuxNorms, nn.NewRMSNorm(w, m.RMSNormEps))
	}
	if len(m.AuxNorms) > 0 && len(m.AuxNorms) != len(m.TargetLayerIDs) {
		return fmt.Errorf("dflash has %d aux hidden norms for %d target layers", len(m.AuxNorms), len(m.TargetLayerIDs))
	}

	for i := range m.Layers {
		layerPrefix := fmt.Sprintf("%slayers.%d", prefix, i)
		layer := &Layer{
			IsSliding: m.LayerTypes[i] == "sliding_attention",
			Attention: &Attention{
				NoRoPE: slices.Contains(m.NoRoPELayers, i),
				GProj:  linears.Make(layerPrefix + ".self_attn.g_proj"),
				OProj:  linears.Make(layerPrefix + ".self_attn.o_proj"),
			},
			MLP: &MLP{
				DownProj: linears.Make(layerPrefix + ".mlp.down_proj"),
			},
		}
		a := layer.Attention
		qDim := m.NumAttentionHeads * m.HeadDim
		kvDim := m.NumKeyValueHeads * m.HeadDim
		if fused := linears.Make(layerPrefix + ".self_attn.qkv_proj"); fused != nil {
			a.QProj = sliceLinearRows(fused, 0, qDim)
			a.KVProj = sliceLinearRows(fused, qDim, qDim+2*kvDim)
		} else if q := linears.Make(layerPrefix + ".self_attn.q_proj"); q != nil {
			k := linears.Make(layerPrefix + ".self_attn.k_proj")
			v := linears.Make(layerPrefix + ".self_attn.v_proj")
			if k != nil && v != nil {
				kv, err := stackLinears(k, v)
				if err != nil {
					return fmt.Errorf("dflash layer %d k|v: %w", i, err)
				}
				a.QProj, a.KVProj = q, kv
			}
		}
		if gate := linears.Make(layerPrefix + ".mlp.gate_proj"); gate != nil {
			if up := linears.Make(layerPrefix + ".mlp.up_proj"); up != nil {
				gu, err := stackLinears(gate, up)
				if err != nil {
					return fmt.Errorf("dflash layer %d gate|up: %w", i, err)
				}
				layer.MLP.GateUpProj = gu
			}
		}
		layer.IsCausal = layer.IsSliding
		if m.Causal != nil {
			layer.IsCausal = *m.Causal
		}
		if w := tensors[layerPrefix+".input_layernorm.weight"]; w != nil {
			layer.InputNorm = nn.NewRMSNorm(w, m.RMSNormEps)
		}
		if w := tensors[layerPrefix+".post_attention_layernorm.weight"]; w != nil {
			layer.PostAttnNorm = nn.NewRMSNorm(w, m.RMSNormEps)
		}
		if w := tensors[layerPrefix+".self_attn.q_norm.weight"]; w != nil {
			layer.Attention.QNorm = nn.NewRMSNorm(w, m.RMSNormEps)
		}
		if w := tensors[layerPrefix+".self_attn.k_norm.weight"]; w != nil {
			layer.Attention.KNorm = nn.NewRMSNorm(w, m.RMSNormEps)
		}
		if m.ctxLayerNorm {
			layer.Attention.ctxInputNorm = layer.InputNorm
		}

		if a.QProj == nil || a.KVProj == nil || a.OProj == nil || a.QNorm == nil || a.KNorm == nil {
			return fmt.Errorf("dflash layer %d: missing attention weights", i)
		}
		if layer.MLP.GateUpProj == nil || layer.MLP.DownProj == nil {
			return fmt.Errorf("dflash layer %d: missing mlp weights", i)
		}
		if layer.InputNorm == nil || layer.PostAttnNorm == nil {
			return fmt.Errorf("dflash layer %d: missing norm weights", i)
		}
		m.Layers[i] = layer
	}
	return nil
}

// stackLinears concatenates two linears along the output dimension. Quant
// groups run along the input dimension, so this is exact; per-tensor global
// scales are expanded to per-row so each half keeps its own.
func stackLinears(a, b nn.LinearLayer) (nn.LinearLayer, error) {
	if pa, ok := a.(*nn.Linear); ok {
		pb, ok := b.(*nn.Linear)
		if !ok {
			return nil, fmt.Errorf("stack linears: mixed plain and quantized parts")
		}
		return &nn.Linear{
			Weight: mlx.Concatenate([]*mlx.Array{pa.Weight, pb.Weight}, 0),
			Bias:   concatBias(pa.Bias, int32(pa.Weight.Dim(0)), pb.Bias, int32(pb.Weight.Dim(0))),
		}, nil
	}
	qa, ok := a.(*nn.QuantizedLinear)
	if !ok {
		return nil, fmt.Errorf("stack linears: unsupported layer type %T", a)
	}
	qb, ok := b.(*nn.QuantizedLinear)
	if !ok {
		return nil, fmt.Errorf("stack linears: mixed plain and quantized parts")
	}
	if qa.GroupSize != qb.GroupSize || qa.Bits != qb.Bits || qa.Mode != qb.Mode {
		return nil, fmt.Errorf("stack linears: quant mode mismatch %s/%d/%d vs %s/%d/%d",
			qa.Mode, qa.Bits, qa.GroupSize, qb.Mode, qb.Bits, qb.GroupSize)
	}
	if (qa.QBiases == nil) != (qb.QBiases == nil) {
		return nil, fmt.Errorf("stack linears: quant bias layout mismatch")
	}
	out := &nn.QuantizedLinear{
		Weight:    mlx.Concatenate([]*mlx.Array{qa.Weight, qb.Weight}, 0),
		Scales:    mlx.Concatenate([]*mlx.Array{qa.Scales, qb.Scales}, 0),
		GroupSize: qa.GroupSize,
		Bits:      qa.Bits,
		Mode:      qa.Mode,
	}
	if qa.QBiases != nil {
		out.QBiases = mlx.Concatenate([]*mlx.Array{qa.QBiases, qb.QBiases}, 0)
	}
	out.Bias = concatBias(qa.Bias, int32(qa.Scales.Dim(0)), qb.Bias, int32(qb.Scales.Dim(0)))
	if qa.GlobalScale != nil || qb.GlobalScale != nil {
		out.GlobalScale = mlx.Concatenate([]*mlx.Array{
			perRowGlobal(qa.GlobalScale, int32(qa.Scales.Dim(0))),
			perRowGlobal(qb.GlobalScale, int32(qb.Scales.Dim(0))),
		}, 0)
	}
	return out, nil
}

// perRowGlobal expands a per-tensor global scale to a per-row vector; an
// already per-row scale passes through unchanged. A nil scale fills with the
// identity, which in MLX's representation is Nvfp4MaxProduct rather than 1.
func perRowGlobal(g *mlx.Array, rows int32) *mlx.Array {
	identity := make([]float32, rows)
	for i := range identity {
		identity[i] = mlx.Nvfp4MaxProduct
	}
	v := mlx.FromValues(identity, int(rows))
	if g == nil {
		return v
	}
	return mlx.Mul(mlx.DivScalar(v, mlx.Nvfp4MaxProduct), g)
}

func concatBias(a *mlx.Array, aRows int32, b *mlx.Array, bRows int32) *mlx.Array {
	if a == nil && b == nil {
		return nil
	}
	fill := func(bias *mlx.Array, rows int32, like *mlx.Array) *mlx.Array {
		if bias != nil {
			return bias
		}
		return mlx.ZerosF32([]int32{rows}).AsType(like.DType())
	}
	if a == nil {
		a = fill(nil, aRows, b)
	}
	if b == nil {
		b = fill(nil, bRows, a)
	}
	return mlx.Concatenate([]*mlx.Array{a, b}, 0)
}

// sliceLinearRows returns rows [start, stop) of l along the output dimension.
func sliceLinearRows(l nn.LinearLayer, start, stop int32) nn.LinearLayer {
	rows := func(t *mlx.Array) *mlx.Array {
		if t == nil {
			return nil
		}
		dims := t.Dims()
		starts := make([]int32, len(dims))
		stops := make([]int32, len(dims))
		for i, d := range dims {
			stops[i] = int32(d)
		}
		starts[0], stops[0] = start, stop
		return mlx.SliceStartStop(t, starts, stops)
	}
	switch q := l.(type) {
	case *nn.Linear:
		return &nn.Linear{Weight: rows(q.Weight), Bias: rows(q.Bias)}
	case *nn.QuantizedLinear:
		g := q.GlobalScale
		if g != nil && len(g.Dims()) == 1 && g.Dim(0) == q.Scales.Dim(0) {
			g = rows(g)
		}
		return &nn.QuantizedLinear{
			Weight:      rows(q.Weight),
			Scales:      rows(q.Scales),
			QBiases:     rows(q.QBiases),
			Bias:        rows(q.Bias),
			GlobalScale: g,
			GroupSize:   q.GroupSize,
			Bits:        q.Bits,
			Mode:        q.Mode,
		}
	}
	return nil
}

func (m *Model) BlockParams() (int, int32) { return m.BlockSize, m.MaskTokenID }

// NewCaches builds the per-layer context caches.
func (m *Model) NewCaches() []cache.Cache {
	caches := make([]cache.Cache, len(m.Layers))
	draftWindow := 0
	if target, ok := m.target.(interface{ DraftWindow() int }); ok {
		draftWindow = target.DraftWindow()
	}
	for i, layer := range m.Layers {
		if layer.IsSliding {
			window := int(m.SlidingWindow)
			if draftWindow > 0 {
				window = min(window, draftWindow)
			}
			caches[i] = cache.NewRotatingKVCache(window)
		} else if draftWindow > 0 {
			caches[i] = cache.NewRotatingKVCache(draftWindow)
		} else {
			caches[i] = cache.NewKVCache()
		}
	}
	return caches
}

func (m *Model) Unembed(x *mlx.Array) *mlx.Array {
	if m.LMHead != nil {
		return m.LMHead.Forward(x)
	}
	return m.target.RawLogits(x)
}

// Forward writes b.Hidden's rows into each layer's context cache starting at
// SeqOffsets[0] and runs b.InputIDs as a block positioned after them; queries
// come from the block only. Either input may be absent: with no block the
// call just extends the context, with no context the block drafts from
// whatever is already cached.
func (m *Model) Forward(b *batch.Batch, _, draftCaches []cache.Layer) (hidden, auxHidden *mlx.Array) {
	return m.forward(b, draftCaches, nil)
}

// ForwardBatch shares the projections for equal-width proposal blocks. Only
// the new context features are padded; each cache still receives its own real
// context and block in one write, with no padded positions in its history.
func (m *Model) ForwardBatch(rows []*batch.Batch, caches [][]cache.Cache) *mlx.Array {
	if len(rows) == 0 || len(rows) != len(caches) {
		panic("dflash: proposal batch has no rows or mismatched caches")
	}
	width := rows[0].InputIDs.Dim(1)
	contextLengths := make([]int, len(rows))
	ids := make([]*mlx.Array, len(rows))
	offsets, lengths := make([]int32, len(rows)), make([]int32, len(rows))
	var feature *mlx.Array
	maxContext := 0
	for i, row := range rows {
		if row.InputIDs.Dim(0) != 1 || row.InputIDs.Dim(1) != width || len(row.SeqOffsets) != 1 ||
			len(row.SeqQueryLens) != 1 || int(row.SeqQueryLens[0]) != width || len(caches[i]) != len(m.Layers) {
			panic("dflash: expected equal-width, unpadded proposal rows")
		}
		ids[i], offsets[i], lengths[i] = row.InputIDs, row.SeqOffsets[0], int32(width)
		if row.Hidden != nil {
			if row.Hidden.Dim(0) != 1 || (feature != nil && (row.Hidden.Dim(2) != feature.Dim(2) || row.Hidden.DType() != feature.DType())) {
				panic("dflash: incompatible proposal context features")
			}
			feature = row.Hidden
			contextLengths[i] = row.Hidden.Dim(1)
			maxContext = max(maxContext, contextLengths[i])
		}
	}
	b := &batch.Batch{InputIDs: mlx.Concatenate(ids, 0), SeqOffsets: offsets, SeqQueryLens: lengths}
	if maxContext > 0 {
		features := make([]*mlx.Array, len(rows))
		for i, row := range rows {
			switch {
			case contextLengths[i] == 0:
				features[i] = mlx.Zeros(feature.DType(), 1, maxContext, feature.Dim(2))
			case contextLengths[i] < maxContext:
				features[i] = mlx.PadConstant(row.Hidden, []int{1}, []int{0}, []int{maxContext - contextLengths[i]})
			default:
				features[i] = row.Hidden
			}
		}
		b.Hidden = mlx.Concatenate(features, 0)
	}
	layers := make([]cache.Layer, len(m.Layers))
	for layer := range layers {
		owners := make([]cache.Cache, len(rows))
		for i := range rows {
			owners[i] = caches[i][layer]
		}
		layers[layer] = &proposalCache{rows: owners, contextLengths: contextLengths, paddedContext: maxContext}
	}
	hidden, _ := m.forward(b, layers, contextLengths)
	return hidden
}

// proposalCache strips feature padding before the combined context/block
// write. Splitting that write would materialize wrapped rollback snapshots.
type proposalCache struct {
	rows           []cache.Cache
	contextLengths []int
	paddedContext  int
}

func (c *proposalCache) State() []*mlx.Array {
	var state []*mlx.Array
	for _, row := range c.rows {
		state = append(state, row.State()...)
	}
	return state
}

func (c *proposalCache) View(b *batch.Batch) *nn.KVHistory {
	histories := make([]*nn.KVHistory, len(c.rows))
	for i, row := range c.rows {
		histories[i] = row.(cache.Attention).View(b.Row(i))
	}
	return nn.NewRowKVHistory(histories)
}

func (c *proposalCache) Update(b *batch.Batch, keys, values *mlx.Array) *nn.KVHistory {
	histories := make([]*nn.KVHistory, len(c.rows))
	for i, row := range c.rows {
		k := keys.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
		v := values.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
		if n := c.contextLengths[i]; n < c.paddedContext {
			k = k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, n), mlx.Slice()).Concatenate(2,
				k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(c.paddedContext, mlx.End), mlx.Slice()))
			v = v.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, n), mlx.Slice()).Concatenate(2,
				v.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(c.paddedContext, mlx.End), mlx.Slice()))
		} else if row.Offset() == 0 {
			// An empty rotating cache can retain its first write directly.
			// Give it a compact row so it cannot retain its peers' storage.
			index := mlx.FromValues([]int32{0}, 1)
			k, v = k.TakeAxis(index, 0), v.TakeAxis(index, 0)
		}
		histories[i] = row.(cache.Attention).Update(b.Row(i), k, v)
	}
	return nn.NewRowKVHistory(histories)
}

func (m *Model) forward(b *batch.Batch, kv []cache.Layer, contextLengths []int) (hidden, auxHidden *mlx.Array) {
	var hctx *mlx.Array
	nCtx := int32(0)
	if b.Hidden != nil {
		features := b.Hidden
		if len(m.AuxNorms) > 0 {
			slices := make([]*mlx.Array, len(m.AuxNorms))
			for i, norm := range m.AuxNorms {
				lo := int32(i) * m.HiddenSize
				slices[i] = norm.Forward(features.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(int(lo), int(lo+m.HiddenSize))), m.RMSNormEps)
			}
			features = mlx.Concatenate(slices, -1)
		}
		hctx = m.HiddenNorm.Forward(m.FC.Forward(features), m.RMSNormEps)
		nCtx = int32(b.Hidden.Dim(1))
	}
	ctxPositions := mlx.FromValues(b.SeqOffsets, len(b.SeqOffsets))

	var h, blockPositions *mlx.Array
	var bb *batch.Batch
	var B, L int32
	if b.InputIDs != nil {
		dims := b.InputIDs.Dims()
		B, L = int32(dims[0]), int32(dims[1])
		h = m.target.TokenEmbeddings(b.InputIDs)
		blockStarts := make([]int32, len(b.SeqOffsets))
		for i, offset := range b.SeqOffsets {
			n := nCtx
			if contextLengths != nil {
				n = int32(contextLengths[i])
			}
			blockStarts[i] = offset + n
		}
		bb = &batch.Batch{InputIDs: b.InputIDs, SeqOffsets: blockStarts, SeqQueryLens: b.SeqQueryLens}
		blockPositions = mlx.FromValues(blockStarts, len(blockStarts))
	}

	x := h
	var normed *mlx.Array
	for i, layer := range m.Layers {
		var ctxK, ctxV *mlx.Array
		if hctx != nil {
			ctxK, ctxV = layer.Attention.contextKV(hctx, ctxPositions, m.Config)
		}
		if h == nil {
			if ctxK != nil {
				kv[i].(cache.Attention).Update(b, ctxK, ctxV)
			}
			continue
		}
		var mask nn.AttentionMask
		// A sliding layer's window comes from its cache, not from this mask.
		if layer.IsCausal {
			mask = nn.CausalMask()
		}
		if normed == nil {
			normed = layer.InputNorm.Forward(x, m.RMSNormEps)
		}
		hA, tapsA := layer.AttentionConv.prepare(normed)
		hA = layer.Attention.Forward(hA, ctxK, ctxV, kv[i], bb, blockPositions, mask, B, L, m.Config)
		x, normed = dflashConvAddNorm(x, hA, tapsA, layer.AttentionConv, layer.PostAttnNorm, m.RMSNormEps)
		hM, tapsM := layer.MLPConv.prepare(normed)
		hM = layer.MLP.Forward(hM)
		next := m.Norm
		if i+1 < len(m.Layers) {
			next = m.Layers[i+1].InputNorm
		}
		x, normed = dflashConvAddNorm(x, hM, tapsM, layer.MLPConv, next, m.RMSNormEps)
	}
	if normed == nil {
		return nil, nil
	}
	return normed, normed
}

// contextKV projects feature rows into the layer's context K/V.
func (a *Attention) contextKV(hctx *mlx.Array, positions *mlx.Array, cfg *Config) (k, v *mlx.Array) {
	if a.ctxInputNorm != nil {
		hctx = a.ctxInputNorm.Forward(hctx, cfg.RMSNormEps)
	}
	dims := hctx.Dims()
	B, S := int32(dims[0]), int32(dims[1])
	k, v = a.splitKV(a.KVProj.Forward(hctx), B, S, cfg)
	if out := a.normRope(k, a.KNorm, positions, int(cfg.NumKeyValueHeads), cfg); out != nil {
		k = out
	} else {
		k = a.KNorm.Forward(k, cfg.RMSNormEps)
		k = mlx.Transpose(k, 0, 2, 1, 3)
		if !a.NoRoPE {
			k = mlx.RoPEWithBase(k, int(cfg.HeadDim), cfg.RopeInterleaved, cfg.RopeTheta, 1.0, positions)
		}
	}
	v = mlx.Transpose(v, 0, 2, 1, 3)
	return k, v
}

func (a *Attention) splitKV(kv *mlx.Array, B, L int32, cfg *Config) (k, v *mlx.Array) {
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	k = mlx.Reshape(mlx.SliceStartStop(kv, []int32{0, 0, 0}, []int32{B, L, kvDim}), B, L, cfg.NumKeyValueHeads, cfg.HeadDim)
	v = mlx.Reshape(mlx.SliceStartStop(kv, []int32{0, 0, kvDim}, []int32{B, L, 2 * kvDim}), B, L, cfg.NumKeyValueHeads, cfg.HeadDim)
	return k, v
}

func (a *Attention) Forward(x, ctxK, ctxV *mlx.Array, c cache.Layer, bb *batch.Batch, positions *mlx.Array, mask nn.AttentionMask, B, L int32, cfg *Config) *mlx.Array {
	q := mlx.Reshape(a.QProj.Forward(x), B, L, cfg.NumAttentionHeads, cfg.HeadDim)
	k, v := a.splitKV(a.KVProj.Forward(x), B, L, cfg)

	if out := a.normRope(q, a.QNorm, positions, int(cfg.NumAttentionHeads), cfg); out != nil {
		q = out
	} else {
		q = a.QNorm.Forward(q, cfg.RMSNormEps)
		q = mlx.Transpose(q, 0, 2, 1, 3)
		if !a.NoRoPE {
			q = mlx.RoPEWithBase(q, int(cfg.HeadDim), cfg.RopeInterleaved, cfg.RopeTheta, 1.0, positions)
		}
	}
	if out := a.normRope(k, a.KNorm, positions, int(cfg.NumKeyValueHeads), cfg); out != nil {
		k = out
	} else {
		k = a.KNorm.Forward(k, cfg.RMSNormEps)
		k = mlx.Transpose(k, 0, 2, 1, 3)
		if !a.NoRoPE {
			k = mlx.RoPEWithBase(k, int(cfg.HeadDim), cfg.RopeInterleaved, cfg.RopeTheta, 1.0, positions)
		}
	}
	v = mlx.Transpose(v, 0, 2, 1, 3)

	if ctxK != nil {
		k = ctxK.Concatenate(2, k)
		v = ctxV.Concatenate(2, v)
	}

	// Write the context and block K/V together: a rollback point between two
	// writes would force a wrapped rotating cache to copy its window out.
	hist := c.(cache.Attention).Update(bb, k, v)

	out := nn.ScaledDotProductAttention(bb, q, cfg.Scale, nn.WithKVHistory(hist), nn.WithMask(mask))
	if a.GProj != nil {
		// Per-head softplus output gate, applied before the head merge.
		gate := mlx.ExpandDims(mlx.SoftplusF32(a.GProj.Forward(x)), -1)
		out = mlx.Mul(mlx.Transpose(out, 0, 2, 1, 3), gate)
		out = mlx.Reshape(out, B, L, cfg.NumAttentionHeads*cfg.HeadDim)
	} else {
		out = mlx.Reshape(mlx.Transpose(out, 0, 2, 1, 3), B, L, cfg.NumAttentionHeads*cfg.HeadDim)
	}
	return a.OProj.Forward(out)
}

func (m *MLP) Forward(x *mlx.Array) *mlx.Array {
	gu := m.GateUpProj.Forward(x)
	dims := gu.Dims()
	B, L, half := int32(dims[0]), int32(dims[1]), int32(dims[2])/2
	gate := mlx.SliceStartStop(gu, []int32{0, 0, 0}, []int32{B, L, half})
	up := mlx.SliceStartStop(gu, []int32{0, 0, half}, []int32{B, L, 2 * half})
	return m.DownProj.Forward(mlx.SwiGLU(gate, up))
}
