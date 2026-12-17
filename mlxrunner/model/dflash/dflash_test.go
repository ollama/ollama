package dflash

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
	modeltypes "github.com/ollama/ollama/types/model"
)

func TestDraftConfigBoundsAndCausality(t *testing.T) {
	config := map[string]any{
		"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 8,
		"is_causal": false, "layer_types": []string{"sliding_attention", "sliding_attention"}, "sliding_window": 16,
		"dflash_config": map[string]any{"block_size": 8, "mask_token_id": 7, "target_layer_ids": []int{1, 3}},
	}
	for _, tt := range []struct {
		name, key string
		value     any
		valid     bool
	}{
		{"publisher noncausal", "is_causal", false, true},
		{"explicit causal", "is_causal", true, true},
		{"negative layers", "num_hidden_layers", -1, false},
		{"too many layers", "num_hidden_layers", maxDraftLayers + 1, false},
		{"zero heads", "num_key_value_heads", 0, false},
		{"mismatched heads", "num_key_value_heads", 3, false},
		{"overflowing projection", "head_dim", 2147483646, false},
		{"overflowing fused projection", "head_dim", 200000000, false},
		{"odd head dim", "head_dim", 7, false},
		{"zero hidden size", "hidden_size", 0, false},
		{"oversized block", "dflash_config", map[string]any{"block_size": maxBlockSize + 1, "mask_token_id": 7, "target_layer_ids": []int{1, 3}}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := maps.Clone(config)
			c[tt.key] = tt.value
			b, err := json.Marshal(c)
			if err != nil {
				t.Fatal(err)
			}
			got, err := parseConfig(b)
			if (err == nil) != tt.valid {
				t.Fatalf("parseConfig error=%v valid=%v", err, tt.valid)
			}
			// Only DFlash2 reads the top-level is_causal; the shared parse must not apply it.
			if tt.valid && (got.Causal != nil || got.isCausal == nil || *got.isCausal != tt.value.(bool)) {
				t.Fatalf("causal=%v is_causal=%v, want only is_causal %v", got.Causal, got.isCausal, tt.value)
			}
		})
	}
}

// Keep the policy in JSON so these tests exercise parsing and loader wiring.
func draftRotaryTestConfig(noRoPEField string) []byte {
	return []byte(fmt.Sprintf(`{
		"hidden_size": 2, "num_hidden_layers": 2,
		"num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 2,
		"rms_norm_eps": 0.000001, "rope_theta": 10000,
		"layer_types": ["sliding_attention", "full_attention"], "sliding_window": 64,
		"dflash_config": {"block_size": 4, "mask_token_id": 0, "target_layer_ids": [0], "causal": false}
		%s
	}`, noRoPEField))
}

func TestDraftConfigNoRoPELayers(t *testing.T) {
	for _, tt := range []struct {
		name, field string
		valid       bool
	}{
		{"omitted", "", true},
		{"empty", `,"no_rope_layers":[]`, true},
		{"first", `,"no_rope_layers":[0]`, true},
		{"last", `,"no_rope_layers":[1]`, true},
		{"unordered", `,"no_rope_layers":[1,0]`, true},
		{"negative", `,"no_rope_layers":[-1]`, false},
		{"past_last", `,"no_rope_layers":[2]`, false},
		{"invalid_after_valid", `,"no_rope_layers":[0,2]`, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := parseConfig(draftRotaryTestConfig(tt.field))
			if tt.valid {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil {
				t.Fatalf("parseConfig accepted invalid %s", tt.field)
			}
			if !strings.Contains(err.Error(), "no_rope_layers") {
				t.Fatalf("error %q does not identify no_rope_layers", err)
			}
		})
	}
}

// Drafts exported from SpecForge/SGLang were trained on the hidden state
// passed into the layer after each tap; others on the layer output. The
// loader hands that choice to targets that can honor it.
func TestDraftConfigTapsLayerInputs(t *testing.T) {
	const base = `"hidden_size":2,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"vocab_size":2,"dflash_config":{"block_size":8,"mask_token_id":1,"target_layer_ids":[1]}`
	for _, tc := range []struct {
		name, extra string
		want        bool
	}{
		{"no artifact", ``, false},
		{"sglang artifact", `,"specforge_artifact":{"format":"sglang","version":1}`, true},
		{"other artifact", `,"specforge_artifact":{"format":"hf"}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			layer, err := manifest.NewLayer(strings.NewReader("{"+base+tc.extra+"}"), manifest.MediaTypeImageJSON)
			if err != nil {
				t.Fatal(err)
			}
			layer.Name = "draft/config.json"
			root := &model.Root{Manifest: &manifest.Manifest{Layers: []manifest.Layer{layer}}, Draft: &modeltypes.Draft{}}
			mlxtest.Run(t, func(t *mlxtest.T) {
				target := &layerInputRecordingTarget{draftRotaryTarget: &draftRotaryTarget{embeddings: mlx.FromValues([]float32{1, 2, -2, 1, 0.5, -1}, 3, 2)}}
				if _, err := newModel(root, target, false); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(target.layerInputs, []bool{tc.want}) {
					t.Fatalf("TapLayerInputs calls = %v, want [%v]", target.layerInputs, tc.want)
				}
			})
		})
	}
}

type layerInputRecordingTarget struct {
	*draftRotaryTarget
	layerInputs []bool
}

func (t *layerInputRecordingTarget) TapLayerInputs(inputs bool) {
	t.layerInputs = append(t.layerInputs, inputs)
}

func FuzzDraftConfig(f *testing.F) {
	f.Add([]byte(`{"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"is_causal":false,"vocab_size":64,"dflash_config":{"block_size":8,"mask_token_id":7,"target_layer_ids":[1,3],"conv_group_size":16,"conv_kernel_size":2,"selector_rank":4,"selector_top_k":2}}`))
	f.Add([]byte(`{"num_hidden_layers":-1}`))
	// The largest fused attention projection that fits int32.
	f.Add([]byte(`{"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":715827882,"dflash_config":{"block_size":2,"mask_token_id":0,"target_layer_ids":[0]}}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		c, err := parseConfig(data)
		if err != nil {
			return
		}
		if c.NumHiddenLayers <= 0 || c.NumHiddenLayers > maxDraftLayers || len(c.LayerTypes) != int(c.NumHiddenLayers) || c.BlockSize < 2 || c.BlockSize > maxBlockSize {
			t.Fatalf("unsafe accepted dimensions: %+v", c)
		}
		if c.HiddenSize <= 0 || c.NumAttentionHeads <= 0 || c.NumKeyValueHeads <= 0 || c.HeadDim <= 0 ||
			c.NumAttentionHeads%c.NumKeyValueHeads != 0 || c.HeadDim%2 != 0 ||
			(int64(c.NumAttentionHeads)+2*int64(c.NumKeyValueHeads))*int64(c.HeadDim) > math.MaxInt32 {
			t.Fatalf("unsafe accepted attention dimensions: %+v", c)
		}
		if len(c.TargetLayerIDs) == 0 || !slices.IsSorted(c.TargetLayerIDs) {
			t.Fatalf("invalid target taps: %v", c.TargetLayerIDs)
		}
		if c.validateDFlash2() != nil {
			return
		}
		// LoadWeights sizes the convolutions and the selector from these.
		if c.ConvGroupSize < 1 || int(c.HiddenSize)%c.ConvGroupSize != 0 || c.ConvKernelSize < 1 || c.ConvKernelSize > c.BlockSize ||
			2*int64(c.ConvKernelSize)*int64(c.HiddenSize)/int64(c.ConvGroupSize) > math.MaxInt32 ||
			c.SelectorTopK < 1 || c.SelectorTopK > min(int(c.VocabSize), maxSelectorTopK) || c.SelectorRank < 1 {
			t.Fatalf("unsafe accepted dflash2 dimensions: %+v", c)
		}
	})
}

// The selector softcap is read from dflash_config, and a tap may equal the
// trained layer count (a final-norm tap, checked against the target later).
func TestDFlash2SoftcapAndFinalTapConfig(t *testing.T) {
	base := `{"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"vocab_size":64,"num_target_layers":48,"dflash_config":{"block_size":8,"mask_token_id":7,"target_layer_ids":[5,23,41,48]%s}}`
	for _, tt := range []struct {
		name, extra string
		valid       bool
		capValue    float32
		after       bool
	}{
		{"no softcap", "", true, 0, false},
		{"before by default", `,"final_logit_softcapping":30`, true, 30, false},
		{"before explicit", `,"final_logit_softcapping":30,"selector_softcap_mode":"before_correction"`, true, 30, false},
		{"after correction", `,"final_logit_softcapping":30,"selector_softcap_mode":"after_correction"`, true, 30, true},
		{"unknown mode", `,"final_logit_softcapping":30,"selector_softcap_mode":"sometimes"`, false, 0, false},
		{"negative cap", `,"final_logit_softcapping":-1`, false, 0, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c, err := parseConfig([]byte(fmt.Sprintf(base, tt.extra)))
			if (err == nil) != tt.valid {
				t.Fatalf("parseConfig error=%v valid=%v", err, tt.valid)
			}
			if tt.valid && (c.FinalLogitSoftcap != tt.capValue || c.SoftcapAfterCorrection != tt.after) {
				t.Fatalf("softcap %g after %v, want %g after %v", c.FinalLogitSoftcap, c.SoftcapAfterCorrection, tt.capValue, tt.after)
			}
		})
	}
	if _, err := parseConfig([]byte(`{"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"num_target_layers":48,"dflash_config":{"block_size":8,"mask_token_id":7,"target_layer_ids":[5,49]}}`)); err == nil {
		t.Fatal("a tap past the final norm was accepted")
	}
}
