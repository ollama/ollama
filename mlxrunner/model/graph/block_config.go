package graph

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"

	contract "github.com/ollama/ollama/model/graph"
)

type blockDimensions struct {
	HiddenSize int `json:"hidden_size"`
	Layers     int `json:"num_hidden_layers"`
	VocabSize  int `json:"vocab_size"`
}

// validateBlockAssets checks source metadata before importing any callable.
func validateBlockAssets(d contract.Descriptor, assets map[string][]byte) error {
	if d.Version != contract.BlockDraftVersion {
		return nil
	}
	if d.Draft == nil || d.Draft.Block == nil {
		return fmt.Errorf("missing block draft")
	}
	b := d.Draft.Block
	var target struct {
		blockDimensions
		TextConfig *blockDimensions `json:"text_config"`
	}
	if err := json.Unmarshal(assets["config.json"], &target); err != nil {
		return fmt.Errorf("parse target source config: %w", err)
	}
	dims := target.blockDimensions
	if target.TextConfig != nil {
		dims = *target.TextConfig
	}
	if dims != (blockDimensions{HiddenSize: d.HiddenSize, Layers: b.TargetLayers, VocabSize: d.VocabSize}) {
		return fmt.Errorf("target source dimensions differ from block descriptor")
	}
	var cfg struct {
		blockDimensions
		Architectures         []string `json:"architectures"`
		QueryHeads            int32    `json:"num_attention_heads"`
		KVHeads               int32    `json:"num_key_value_heads"`
		HeadDim               int32    `json:"head_dim"`
		LayerTypes            []string `json:"layer_types"`
		SlidingWindow         int32    `json:"sliding_window"`
		BlockSize             int      `json:"block_size"`
		TargetLayers          int      `json:"num_target_layers"`
		HasOwnHead            bool     `json:"has_own_lm_head"`
		NoRoPELayers          []int    `json:"no_rope_layers"`
		IsCausal              *bool    `json:"is_causal"`
		MaxPositionEmbeddings int      `json:"max_position_embeddings"`
		Draft                 struct {
			BlockSize    int    `json:"block_size"`
			MaskToken    *int32 `json:"mask_token_id"`
			Taps         []int  `json:"target_layer_ids"`
			TargetLayers int    `json:"num_target_layers"`
			ConvGroup    int    `json:"conv_group_size"`
			ConvKernel   int    `json:"conv_kernel_size"`
			SelectorRank int    `json:"selector_rank"`
			TopK         int    `json:"selector_top_k"`
			Causal       *bool  `json:"causal"`
		} `json:"dflash_config"`
	}
	if err := json.Unmarshal(assets[b.Config], &cfg); err != nil {
		return fmt.Errorf("parse block source config: %w", err)
	}
	if !slices.Equal(cfg.Architectures, []string{"DFlash2DraftModel"}) {
		return fmt.Errorf("block source architecture differs")
	}
	if cfg.HiddenSize <= 0 || cfg.VocabSize <= 0 || cfg.HiddenSize != d.HiddenSize || cfg.VocabSize != d.VocabSize || cfg.Layers < 1 || cfg.Layers > 1024 || cfg.Layers != len(d.Draft.Caches) {
		return fmt.Errorf("block source dimensions differ from descriptor")
	}
	if cfg.QueryHeads <= 0 || cfg.KVHeads <= 0 || cfg.HeadDim <= 0 || cfg.HeadDim%2 != 0 || cfg.QueryHeads%cfg.KVHeads != 0 || int64(cfg.QueryHeads)+2*int64(cfg.KVHeads) > math.MaxInt32/int64(cfg.HeadDim) {
		return fmt.Errorf("invalid block source attention dimensions")
	}
	if cfg.Draft.BlockSize != 0 {
		cfg.BlockSize = cfg.Draft.BlockSize
	}
	if cfg.BlockSize != b.BlockSize || cfg.Draft.MaskToken == nil || *cfg.Draft.MaskToken != b.MaskToken || cfg.Draft.TopK != b.TopK || cfg.Draft.TopK < 1 || cfg.Draft.TopK > min(cfg.VocabSize, 64) {
		return fmt.Errorf("block source proposal settings differ from descriptor")
	}
	if cfg.TargetLayers != 0 && cfg.Draft.TargetLayers != 0 && cfg.TargetLayers != cfg.Draft.TargetLayers {
		return fmt.Errorf("conflicting block source target layer counts")
	}
	if cfg.TargetLayers == 0 {
		cfg.TargetLayers = cfg.Draft.TargetLayers
	}
	if cfg.TargetLayers != b.TargetLayers || !slices.Equal(cfg.Draft.Taps, b.Taps) || int64(len(cfg.Draft.Taps))*int64(d.HiddenSize) != int64(b.FeatureSize) {
		return fmt.Errorf("block source target taps differ from descriptor")
	}
	if cfg.HasOwnHead != (b.HeadSource == "own") {
		return fmt.Errorf("block source head ownership differs from descriptor")
	}
	if len(cfg.NoRoPELayers) != 0 {
		return fmt.Errorf("unsupported block source no_rope_layers")
	}
	causal := cfg.IsCausal != nil && *cfg.IsCausal
	if cfg.Draft.Causal != nil {
		causal = *cfg.Draft.Causal
	}
	mask := "none"
	if causal {
		mask = "causal"
	}
	for _, p := range b.Forward {
		for _, s := range p.Program.Steps {
			if s.Attention != nil && s.Attention.Mask != mask {
				return fmt.Errorf("block attention %s differs from source direction", s.Attention.Cache)
			}
		}
	}
	if cfg.Draft.ConvGroup <= 0 || cfg.HiddenSize%cfg.Draft.ConvGroup != 0 || cfg.Draft.ConvKernel <= 0 || cfg.Draft.ConvKernel > cfg.BlockSize || cfg.Draft.SelectorRank <= 0 || cfg.Draft.SelectorRank > math.MaxInt32 {
		return fmt.Errorf("invalid block source convolution or selector dimensions")
	}
	if int64(cfg.Draft.ConvKernel) > math.MaxInt32/(2*int64(cfg.HiddenSize/cfg.Draft.ConvGroup)) {
		return fmt.Errorf("block source convolution projection exceeds int32")
	}
	if cfg.MaxPositionEmbeddings != 0 && d.ContextLength > cfg.MaxPositionEmbeddings {
		return fmt.Errorf("block descriptor exceeds source context limit")
	}
	if len(cfg.LayerTypes) != 0 && len(cfg.LayerTypes) != cfg.Layers {
		return fmt.Errorf("block source layer type count differs")
	}
	states := make(map[string]contract.State, len(d.Draft.States))
	for _, s := range d.Draft.States {
		states[s.Name] = s
	}
	shape := []int{1, int(cfg.KVHeads), d.ContextLength, int(cfg.HeadDim)}
	for i, c := range d.Draft.Caches {
		kind, window := "kv", 0
		if len(cfg.LayerTypes) != 0 {
			switch cfg.LayerTypes[i] {
			case "full_attention":
			case "sliding_attention":
				kind, window = "rotating_kv", int(cfg.SlidingWindow)
				if window <= 0 {
					return fmt.Errorf("block source sliding window must be positive")
				}
			default:
				return fmt.Errorf("unsupported block source layer type %q", cfg.LayerTypes[i])
			}
		}
		if c.Kind != kind || c.Window != window {
			return fmt.Errorf("block cache %s differs from source layer %d", c.Name, i)
		}
		for _, name := range []string{c.Key, c.Value} {
			if s, ok := states[name]; !ok || s.DType != "BF16" || !slices.Equal(s.Shape, shape) {
				return fmt.Errorf("block state %s differs from source attention geometry", name)
			}
		}
	}
	return nil
}
