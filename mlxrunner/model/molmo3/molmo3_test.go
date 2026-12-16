package molmo3

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestConfig(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, testConfig))
	if err != nil {
		t.Fatal(err)
	}
	if got := loaded.MaxContextLength(); got != 16384 {
		t.Fatalf("context length = %d, want 16384", got)
	}
	if loaded.Tokenizer() == nil {
		t.Fatal("missing tokenizer")
	}
}

func TestUnembedEndsTurnOnGroundingTokens(t *testing.T) {
	var cfg map[string]any
	if err := json.Unmarshal([]byte(tinyConfig(t)), &cfg); err != nil {
		t.Fatal(err)
	}
	for i, name := range []string{"point_patch_id", "point_subpatch_id", "point_loc_id", "seg_mask_id", "center_patch_id", "corresponding_patch_id"} {
		cfg[name] = 130 + i
	}
	const eos = 128
	cfg["eos_token_id"] = eos
	data, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	loaded, err := newModel(testModelRoot(t, string(data)))
	if err != nil {
		t.Fatal(err)
	}
	m := loaded.(*Model)
	mlxtest.Run(t, func(t *mlxtest.T) {
		if err := m.LoadWeights(testTensors(&m.Config.TextConfig)); err != nil {
			t.Fatal(err)
		}
		retained := mlx.Collect(m)
		if !slices.Contains(retained, m.SuppressLogitBias) || !slices.Contains(retained, m.EndMask) {
			t.Fatal("output suppression arrays are not retained with the model")
		}
		hidden := mlx.FromValues(slices.Repeat([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 4), 2, 2, 8)
		raw := m.LMHead.Forward(m.Norm.Forward(hidden, m.Config.TextConfig.RMSNormEps)).Floats()
		got := m.Unembed(hidden).Floats()
		vocab := int(m.Config.TextConfig.VocabSize)
		for row := range 4 {
			for id := range vocab {
				at := row*vocab + id
				if id >= 130 && id < 136 {
					if !math.IsInf(float64(got[at]), -1) || math.IsInf(float64(raw[at]), 0) {
						t.Errorf("row %d grounding token %d logit = %g, raw = %g", row, id, got[at], raw[at])
					}
				} else if id == eos {
					// EOS takes the grounding tokens' probability.
					sum := math.Exp(float64(raw[at]))
					for g := 130; g < 136; g++ {
						sum += math.Exp(float64(raw[row*vocab+g]))
					}
					if want := math.Log(sum); math.Abs(float64(got[at])-want) > 1e-4*max(1, math.Abs(want)) {
						t.Errorf("row %d EOS logit = %g, want %g", row, got[at], want)
					}
				} else if got[at] != raw[at] {
					t.Errorf("row %d ordinary token %d logit = %g, want %g", row, id, got[at], raw[at])
				}
			}
		}
	})
}

func TestLoadWeights(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, tinyConfig(t)))
	if err != nil {
		t.Fatal(err)
	}
	m := loaded.(*Model)
	mlxtest.Run(t, func(t *mlxtest.T) {
		if err := m.LoadWeights(testTensors(&m.Config.TextConfig)); err != nil {
			t.Fatal(err)
		}
		caches := m.NewCaches()
		if len(caches) != 2 {
			t.Fatalf("cache count = %d, want 2", len(caches))
		}
		defer func() {
			for _, c := range caches {
				c.Free()
			}
		}()
		for i, c := range caches {
			if _, ok := c.(*cache.KVCache); !ok {
				t.Fatalf("cache %d has type %T, want full KV cache", i, c)
			}
		}
	})
}

func tinyConfig(t *testing.T) string {
	t.Helper()
	var raw map[string]any
	if err := json.Unmarshal([]byte(testConfig), &raw); err != nil {
		t.Fatal(err)
	}
	text := raw["text_config"].(map[string]any)
	for key, value := range map[string]any{
		"hidden_size": 8, "num_hidden_layers": 2, "intermediate_size": 12,
		"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
		"vocab_size": 140, "max_position_embeddings": 128,
	} {
		text[key] = value
	}
	data, err := json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func testTensors(cfg *TextConfig) map[string]*mlx.Array {
	tensors := make(map[string]*mlx.Array)
	tensor := func(shape ...int) *mlx.Array {
		n := 1
		for _, d := range shape {
			n *= d
		}
		values := make([]float32, n)
		for i := range values {
			values[i] = float32(i%17-8) / 32
		}
		return mlx.FromValues(values, shape...)
	}
	h := int(cfg.HiddenSize)
	tensors["model.transformer.wte.embedding"] = tensor(int(cfg.baseVocabSize()), h)
	tensors["model.transformer.wte.new_embedding"] = tensor(additionalVocabSize, h)
	tensors["model.transformer.ln_f.weight"] = tensor(h)
	tensors["lm_head.weight"] = tensor(int(cfg.VocabSize), h)
	for i := range int(cfg.NumHiddenLayers) {
		prefix := fmt.Sprintf("model.transformer.blocks.%d.", i)
		tensors[prefix+"att_proj.weight"] = tensor(int((cfg.NumAttentionHeads+2*cfg.NumKeyValueHeads)*cfg.HeadDim), h)
		tensors[prefix+"attn_out.weight"] = tensor(h, int(cfg.NumAttentionHeads*cfg.HeadDim))
		tensors[prefix+"attn_norm.weight"] = tensor(h)
		tensors[prefix+"ff_norm.weight"] = tensor(h)
		tensors[prefix+"ff_proj.weight"] = tensor(2*int(cfg.IntermediateSize), h)
		tensors[prefix+"ff_out.weight"] = tensor(h, int(cfg.IntermediateSize))
		tensors[prefix+"q_norm.weight"] = tensor(int(cfg.HeadDim))
		tensors[prefix+"k_norm.weight"] = tensor(int(cfg.HeadDim))
	}
	return tensors
}

func TestConfigRejectsUnsupportedSettings(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(map[string]any)
		want   string
	}{
		{name: "rope type", mutate: textConfigMutation("rope_parameters", map[string]any{"rope_theta": 5000000, "rope_type": "yarn"}), want: "rope_type"},
		{name: "qk norm", mutate: textConfigMutation("qk_norm_type", "other"), want: "qk_norm_type"},
		{name: "activation", mutate: textConfigMutation("hidden_act", "gelu"), want: "hidden_act"},
		{name: "attention bias", mutate: textConfigMutation("attention_bias", true), want: "attention_bias"},
		{name: "tied embeddings", mutate: textConfigMutation("tie_word_embeddings", true), want: "tie_word_embeddings"},
		{name: "layers", mutate: textConfigMutation("num_hidden_layers", 0), want: "num_hidden_layers"},
		{name: "head divisibility", mutate: textConfigMutation("num_key_value_heads", 3), want: "num_key_value_heads"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var raw map[string]any
			if err := json.Unmarshal([]byte(testConfig), &raw); err != nil {
				t.Fatal(err)
			}
			tc.mutate(raw)
			data, err := json.Marshal(raw)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := newModel(testModelRoot(t, string(data))); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("newModel error = %v, want field %q", err, tc.want)
			}
		})
	}
}

func textConfigMutation(key string, value any) func(map[string]any) {
	return func(raw map[string]any) {
		raw["text_config"].(map[string]any)[key] = value
	}
}

const testConfig = `{
  "architectures": ["Molmo3ForConditionalGeneration"],
  "model_type": "molmo3",
  "text_config": {
    "attention_bias": false,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "max_position_embeddings": 16384,
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "qk_norm_type": "qwen3",
    "rms_norm_eps": 0.000001,
    "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"},
    "tie_word_embeddings": false,
    "use_cache": true,
    "vocab_size": 152064
  }
}`

func testModelRoot(t *testing.T, config string) *model.Root {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	root := &model.Root{Manifest: &manifest.Manifest{}}
	for _, file := range []struct{ name, data string }{
		{"config.json", config},
		{"tokenizer.json", `{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}`},
	} {
		layer, err := manifest.NewLayer(strings.NewReader(file.data), manifest.MediaTypeImageJSON)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = file.name
		root.Manifest.Layers = append(root.Manifest.Layers, layer)
	}
	return root
}
