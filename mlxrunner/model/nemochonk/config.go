// Package nemochonk implements Mistral's NemoChonk (Mistral 5) model for
// MLX: a hybrid of Gated DeltaProduct linear attention and NoPE sparse MQA
// blocks over three wide-residual streams, with latent shortcut MoE layers.
//
// The checkpoint is Mistral's native format; config.json is its params.json.
// The reference is Mistral's vLLM implementation (MistralLarge5ForCausalLM).
package nemochonk

import (
	"encoding/json"
	"fmt"
	"strings"
)

// Config is params.json, with the architecture the importer adds.
type Config struct {
	Dim                   int32   `json:"dim"`
	NumLayers             int32   `json:"n_layers"`
	HeadDim               int32   `json:"head_dim"`
	HiddenDim             int32   `json:"hidden_dim"`
	NumHeads              int32   `json:"n_heads"`
	NumKVHeads            int32   `json:"n_kv_heads"`
	NormEps               float32 `json:"norm_eps"`
	VocabSize             int32   `json:"vocab_size"`
	TiedEmbeddings        bool    `json:"tied_embeddings"`
	MaxPositionEmbeddings int32   `json:"max_position_embeddings"`
	NoPE                  string  `json:"nope"`
	HybridLayerPattern    string  `json:"hybrid_layer_pattern"`
	LayerNaming           string  `json:"layer_naming_convention"`
	FFNType               string  `json:"ffn_type"`
	ClampScale            float32 `json:"squared_relu_tanh_clamp_scale"`
	LogitsInFP32          bool    `json:"unemb_logits_in_fp32"`

	DSA *struct {
		TopK        int     `json:"topk"`
		NumHeads    int32   `json:"n_heads"`
		HeadDim     int32   `json:"head_dim"`
		RopeHeadDim int32   `json:"rope_head_dim"`
		NormEps     float32 `json:"norm_eps"`
		Sharing     *string `json:"sharing"`
	} `json:"dsa"`

	MoE struct {
		NumExperts          int32   `json:"num_experts"`
		NumExpertsPerTok    int32   `json:"num_experts_per_tok"`
		NumExpertGroups     int32   `json:"num_expert_groups"`
		RoutedScale         float32 `json:"routed_scale"`
		ExpertHiddenDim     int32   `json:"expert_hidden_dim"`
		NumSharedExperts    int32   `json:"num_shared_experts"`
		ExpertLatentDim     int32   `json:"expert_latent_dim"`
		ExpertLatentRMSNorm bool    `json:"expert_latent_rms_norm"`
		ShortcutMoEPos1     bool    `json:"shortcut_moe_pos1"`
		RenormStrategy      string  `json:"renorm_strategy"`
		RouterBiasSpace     string  `json:"router_bias_space"`
	} `json:"moe"`

	GDP struct {
		NumQKHeads     int32  `json:"n_qk_heads"`
		NumVHeads      int32  `json:"n_v_heads"`
		QKHeadDim      int32  `json:"qk_head_dim"`
		VHeadDim       int32  `json:"v_head_dim"`
		ConvKernelSize int32  `json:"conv_kernel_size"`
		OutputGate     string `json:"output_gate"`
		NumHouseholder int32  `json:"num_householder"`
		Decay          struct {
			Activation string   `json:"activation"`
			LowerBound *float32 `json:"lower_bound"`
		} `json:"decay"`
	} `json:"gdp"`

	Residual struct {
		WideResidual struct {
			NumResiduals int32 `json:"num_residuals"`
			Retention    struct {
				MaxForget float32 `json:"max_forget"`
			} `json:"retention"`
		} `json:"wide_residual"`
	} `json:"residual"`

	// MTP is the multi-token prediction head: one sparse-MQA + MoE layer over
	// the target's hidden state, applied once per draft token.
	MTP *struct {
		NumLayers    int32  `json:"n_layers"`
		Depth        int32  `json:"depth"`
		NormStrategy string `json:"norm_strategy"`
		IsMoE        bool   `json:"is_moe"`
		ShortcutMoE  bool   `json:"shortcut_moe"`
		DSA          *struct {
			TopK     int   `json:"topk"`
			NumHeads int32 `json:"n_heads"`
			HeadDim  int32 `json:"head_dim"`
		} `json:"dsa"`
	} `json:"mtp"`

	Vision *visionConfig `json:"vision_encoder"`

	// Blocks is the hybrid pattern resolved into decoder blocks.
	Blocks []BlockSpec `json:"-"`
}

// BlockSpec is one decoder block: a mixer sublayer and at most one
// feed-forward sublayer after it, with their checkpoint sublayer indices.
type BlockSpec struct {
	Mixer    byte // 'M' Gated DeltaProduct, '*' sparse MQA
	FFN      byte // 0 none, '-' dense, 'E' shortcut MoE
	MixerIdx int
	FFNIdx   int
}

func parseConfig(data []byte) (*Config, error) {
	var cfg Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &cfg, nil
}

func (c *Config) validate() error {
	if c.Dim <= 0 || c.VocabSize <= 0 || c.HeadDim <= 0 || c.NumHeads <= 0 {
		return fmt.Errorf("nemochonk: invalid dimensions")
	}
	if c.NumKVHeads != 1 {
		return fmt.Errorf("nemochonk: sparse MQA attends over one KV head, got %d", c.NumKVHeads)
	}
	if c.NoPE != "nope" || c.FFNType != "squared_relu" || c.LayerNaming != "megatron" {
		return fmt.Errorf("nemochonk: unsupported nope=%q ffn_type=%q layer_naming_convention=%q", c.NoPE, c.FFNType, c.LayerNaming)
	}
	if c.ClampScale <= 0 {
		return fmt.Errorf("nemochonk: invalid squared_relu_tanh_clamp_scale %v", c.ClampScale)
	}
	g := c.GDP
	if g.NumQKHeads != g.NumVHeads || g.OutputGate != "mamba2" || g.Decay.Activation != "softplus" ||
		g.NumHouseholder < 1 || g.ConvKernelSize < 1 || g.QKHeadDim%32 != 0 {
		return fmt.Errorf("nemochonk: unsupported GDP config %+v", g)
	}
	m := c.MoE
	if !m.ShortcutMoEPos1 || !m.ExpertLatentRMSNorm || m.RenormStrategy != "NORMALIZED_SIGMOID" ||
		m.NumSharedExperts != 1 || (m.NumExpertGroups != 0 && m.NumExpertGroups != 1) ||
		(m.RouterBiasSpace != "score" && m.RouterBiasSpace != "logit") ||
		m.NumExpertsPerTok < 1 || m.NumExpertsPerTok > m.NumExperts {
		return fmt.Errorf("nemochonk: unsupported MoE config %+v", m)
	}
	if c.Residual.WideResidual.NumResiduals < 1 {
		return fmt.Errorf("nemochonk: missing wide residual config")
	}
	if c.DSA != nil && c.DSA.TopK > 0 && c.DSA.RopeHeadDim != 0 {
		return fmt.Errorf("nemochonk: indexer RoPE is not supported")
	}

	blocks, err := parsePattern(c.HybridLayerPattern)
	if err != nil {
		return err
	}
	if len(c.HybridLayerPattern) != int(c.NumLayers) {
		return fmt.Errorf("nemochonk: hybrid_layer_pattern has %d sublayers, n_layers is %d", len(c.HybridLayerPattern), c.NumLayers)
	}
	if c.DSA != nil && c.DSA.TopK > 0 && c.DSA.Sharing != nil {
		modes := strings.Split(*c.DSA.Sharing, ",")
		if len(modes) != len(c.HybridLayerPattern) {
			return fmt.Errorf("nemochonk: dsa.sharing has %d entries, want %d", len(modes), len(c.HybridLayerPattern))
		}
		for _, b := range blocks {
			if b.Mixer == '*' && modes[b.MixerIdx] != "full" {
				// Shared indexers reuse another layer's selection; no
				// published checkpoint uses them yet.
				return fmt.Errorf("nemochonk: dsa.sharing %q at sublayer %d is not supported", modes[b.MixerIdx], b.MixerIdx)
			}
		}
	}
	c.Blocks = blocks
	return nil
}

// mtpSupported reports whether the MTP head matches what mtpHead runs: one
// MoE layer, megatron input norms, and the trunk's indexer shape.
func (c *Config) mtpSupported() error {
	m := c.MTP
	if m == nil || m.NumLayers == 0 {
		return fmt.Errorf("no MTP head")
	}
	if m.NumLayers != 1 || m.NormStrategy != "megatron" || !m.IsMoE {
		return fmt.Errorf("unsupported MTP head: n_layers=%d norm_strategy=%q is_moe=%v", m.NumLayers, m.NormStrategy, m.IsMoE)
	}
	if m.DSA == nil || c.DSA == nil || m.DSA.TopK != c.DSA.TopK || m.DSA.NumHeads != c.DSA.NumHeads || m.DSA.HeadDim != c.DSA.HeadDim {
		return fmt.Errorf("MTP indexer differs from the trunk's")
	}
	return nil
}

// parsePattern splits a hybrid layer pattern into blocks: each mixer (M or *)
// owns the feed-forward (- or E) that immediately follows it, if any.
func parsePattern(pattern string) ([]BlockSpec, error) {
	var blocks []BlockSpec
	for i := range len(pattern) {
		switch ch := pattern[i]; ch {
		case 'M', '*':
			blocks = append(blocks, BlockSpec{Mixer: ch, MixerIdx: i, FFNIdx: -1})
		case '-', 'E':
			if len(blocks) == 0 || blocks[len(blocks)-1].FFN != 0 {
				return nil, fmt.Errorf("nemochonk: unexpected %q at position %d of hybrid_layer_pattern", ch, i)
			}
			blocks[len(blocks)-1].FFN = ch
			blocks[len(blocks)-1].FFNIdx = i
		default:
			return nil, fmt.Errorf("nemochonk: unexpected %q at position %d of hybrid_layer_pattern", ch, i)
		}
	}
	if len(blocks) == 0 {
		return nil, fmt.Errorf("nemochonk: empty hybrid_layer_pattern")
	}
	return blocks, nil
}

func (c *Config) numStreams() int32 { return c.Residual.WideResidual.NumResiduals }

func (c *Config) dsaTopK() int {
	if c.DSA == nil {
		return 0
	}
	return c.DSA.TopK
}

// gdpConvDim is the width of the causal convolution: q plus the P keys and
// P values of every head.
func (c *Config) gdpConvDim() int32 {
	g := c.GDP
	return g.NumQKHeads*g.QKHeadDim + g.NumHouseholder*g.NumQKHeads*g.QKHeadDim + g.NumHouseholder*g.NumVHeads*g.VHeadDim
}
