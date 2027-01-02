package llama

import (
	"encoding/json"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
)

// llama31Config is the relevant part of Llama-3.1-8B's config.json.
func llama31Config() map[string]any {
	return map[string]any{
		"hidden_size":             4096,
		"num_hidden_layers":       32,
		"intermediate_size":       14336,
		"num_attention_heads":     32,
		"num_key_value_heads":     8,
		"vocab_size":              128256,
		"rms_norm_eps":            1e-5,
		"rope_theta":              500000.0,
		"max_position_embeddings": 131072,
		"head_dim":                128,
		"rope_scaling": map[string]any{
			"factor":                           8.0,
			"low_freq_factor":                  1.0,
			"high_freq_factor":                 4.0,
			"original_max_position_embeddings": 8192,
			"rope_type":                        "llama3",
		},
	}
}

func parse(t *testing.T, mutate func(map[string]any)) (*Config, error) {
	t.Helper()
	raw := llama31Config()
	mutate(raw)
	data, err := json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	return parseConfig(data)
}

// ropeParameters returns rope_scaling plus rope_theta, as rope_parameters
// holds them.
func ropeParameters(cfg map[string]any) map[string]any {
	rp := maps.Clone(cfg["rope_scaling"].(map[string]any))
	rp["rope_theta"] = cfg["rope_theta"]
	return rp
}

func setScaling(key string, value any) func(map[string]any) {
	return func(cfg map[string]any) {
		rs := cfg["rope_scaling"].(map[string]any)
		if value == nil {
			delete(rs, key)
		} else {
			rs[key] = value
		}
	}
}

func TestParseConfig(t *testing.T) {
	for _, tc := range []struct {
		name     string
		mutate   func(map[string]any)
		ropeType string
		posScale float32
		headDim  int32
	}{
		{"llama3", func(map[string]any) {}, "llama3", 1, 128},
		{"llama3 legacy type key", func(cfg map[string]any) {
			setScaling("rope_type", nil)(cfg)
			setScaling("type", "llama3")(cfg)
		}, "llama3", 1, 128},
		{"llama3 rope_parameters", func(cfg map[string]any) {
			cfg["rope_parameters"] = ropeParameters(cfg)
			delete(cfg, "rope_scaling")
			delete(cfg, "rope_theta")
		}, "llama3", 1, 128},
		{"llama3 both fields agree", func(cfg map[string]any) {
			cfg["rope_parameters"] = ropeParameters(cfg)
		}, "llama3", 1, 128},
		{"linear", func(cfg map[string]any) {
			cfg["rope_scaling"] = map[string]any{"type": "linear", "factor": 4.0}
		}, "linear", 0.25, 128},
		{"no rope_scaling", func(cfg map[string]any) { delete(cfg, "rope_scaling") }, "", 1, 128},
		{"null rope_scaling", func(cfg map[string]any) { cfg["rope_scaling"] = nil }, "", 1, 128},
		{"default rope_type", func(cfg map[string]any) {
			cfg["rope_scaling"] = map[string]any{"rope_type": "default"}
		}, "", 1, 128},
		{"head_dim derived", func(cfg map[string]any) { delete(cfg, "head_dim") }, "llama3", 1, 128},
		{"head_dim differs from hidden/heads", func(cfg map[string]any) { cfg["head_dim"] = 64 }, "llama3", 1, 64},
		{"head_dim with non-divisible hidden", func(cfg map[string]any) { cfg["hidden_size"] = 4001 }, "llama3", 1, 128},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := parse(t, tc.mutate)
			if err != nil {
				t.Fatal(err)
			}
			if cfg.RopeType != tc.ropeType || cfg.RopePositionScale != tc.posScale || cfg.HeadDim != tc.headDim {
				t.Errorf("got type %q, position scale %g, head_dim %d; want %q, %g, %d",
					cfg.RopeType, cfg.RopePositionScale, cfg.HeadDim, tc.ropeType, tc.posScale, tc.headDim)
			}
			if cfg.RopeTheta != 500000 {
				t.Errorf("RopeTheta = %g, want 500000", cfg.RopeTheta)
			}
			if want := float32(1 / math.Sqrt(float64(tc.headDim))); cfg.Scale != want {
				t.Errorf("Scale = %g, want %g", cfg.Scale, want)
			}
			wantParams := tc.ropeType == "llama3"
			gotParams := cfg.rope != nil && cfg.rope.Factor == 8 && cfg.rope.LowFreqFactor == 1 &&
				cfg.rope.HighFreqFactor == 4 && cfg.rope.OriginalMaxPositionEmbeddings == 8192
			if gotParams != wantParams {
				t.Errorf("llama3 params = %+v", cfg.rope)
			}
		})
	}
}

func TestParseConfigErrors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(map[string]any)
		want   string
	}{
		{"unsupported type", func(cfg map[string]any) {
			cfg["rope_scaling"] = map[string]any{"type": "yarn", "factor": 4.0}
		}, `"yarn" is not supported`},
		{"parameters without type", setScaling("rope_type", nil), "without rope_type"},
		{"zero factor", setScaling("factor", 0.0), "factor must be positive"},
		{"missing low_freq_factor", setScaling("low_freq_factor", nil), "low_freq_factor must be positive"},
		{"high_freq_factor not above low", setScaling("high_freq_factor", 1.0), "must be greater than low_freq_factor"},
		{"missing original max", setScaling("original_max_position_embeddings", nil), "original_max_position_embeddings must be positive"},
		{"partial rotary", setScaling("partial_rotary_factor", 0.5), "partial_rotary_factor"},
		{"odd head_dim", func(cfg map[string]any) { cfg["head_dim"] = 127 }, "must be even"},
		{"non-divisible hidden without head_dim", func(cfg map[string]any) {
			delete(cfg, "head_dim")
			cfg["hidden_size"] = 4001
		}, "must be divisible by num_attention_heads"},
		{"rope_parameters disagrees", func(cfg map[string]any) {
			rp := ropeParameters(cfg)
			rp["low_freq_factor"] = 2.0
			cfg["rope_parameters"] = rp
		}, "rope_scaling and rope_parameters disagree"},
		{"rope_theta disagrees", func(cfg map[string]any) {
			rp := ropeParameters(cfg)
			rp["rope_theta"] = 10000.0
			cfg["rope_parameters"] = rp
			delete(cfg, "rope_scaling")
		}, "rope_theta (500000) disagrees"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := parse(t, tc.mutate)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("error = %v, want it to contain %q", err, tc.want)
			}
		})
	}
}

func TestRopeFreqsCollected(t *testing.T) {
	cfg, err := parse(t, func(map[string]any) {})
	if err != nil {
		t.Fatal(err)
	}
	cfg.RopeFreqs = &mlx.Array{}
	if !slices.Contains(mlx.Collect(&Model{Config: cfg}), cfg.RopeFreqs) {
		t.Fatal("mlx.Collect does not reach Config.RopeFreqs")
	}
}
