package molmo3

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestMultimodalConfigValidation(t *testing.T) {
	cfg := validMediaConfig(t)
	if err := cfg.validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}
	for _, tc := range []struct {
		name   string
		mutate func(*Config)
		want   string
	}{
		{name: "vision activation", mutate: func(c *Config) { c.VisionConfig.HiddenAct = "gelu" }, want: "vision hidden_act"},
		{name: "vision attention bias", mutate: func(c *Config) { c.VisionConfig.AttentionBias = false }, want: "vision attention_bias"},
		{name: "vision kv heads", mutate: func(c *Config) { c.VisionConfig.NumKeyValueHeads = 1 }, want: "vision num_key_value_heads"},
		{name: "vision head width", mutate: func(c *Config) { c.VisionConfig.HeadDim = 5 }, want: "vision head_dim"},
		{name: "vision positions", mutate: func(c *Config) { c.VisionConfig.NumPositionEmbeddings = 5 }, want: "num_position_embeddings"},
		{name: "rectangular vision grid", mutate: func(c *Config) {
			c.VisionConfig.ImageSize = []int32{28, 56}
			c.VisionConfig.NumPositionEmbeddings = 8
		}, want: "vision image_size"},
		{name: "feature order", mutate: func(c *Config) { c.AdapterConfig.VisionFeatureLayer = []int{0, 1} }, want: "vision_feature_layer"},
		{name: "missing deepest tap", mutate: func(c *Config) { c.AdapterConfig.VisionFeatureLayer = []int{0, 0} }, want: "vision_feature_layer"},
		{name: "adapter activation", mutate: func(c *Config) { c.AdapterConfig.HiddenAct = "gelu" }, want: "adapter hidden_act"},
		{name: "adapter attention bias", mutate: func(c *Config) { c.AdapterConfig.AttentionBias = false }, want: "adapter attention_bias"},
		{name: "adapter mlp bias", mutate: func(c *Config) { c.AdapterConfig.MLPBias = true }, want: "mlp_bias"},
		{name: "adapter pooling", mutate: func(c *Config) { c.AdapterConfig.NumPoolingPositions = 4 }, want: "num_pooling_positions"},
		{name: "text width mismatch", mutate: func(c *Config) { c.AdapterConfig.TextHiddenSize = 4 }, want: "text_hidden_size"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := validMediaConfig(t)
			tc.mutate(&cfg)
			if err := cfg.validate(); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want field %q", err, tc.want)
			}
		})
	}
}

func TestProcessorConfigValidation(t *testing.T) {
	valid := []byte(`{"image_processor":{"do_convert_rgb":true,"do_normalize":true,"do_rescale":true,"do_resize":true,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"max_crops":8,"overlap_margins":[4,4],"patch_size":14,"pooling_size":[2,2],"resample":2,"rescale_factor":0.00392156862745098,"size":{"height":378,"width":378}}}`)
	if err := validateProcessorConfig(valid); err != nil {
		t.Fatalf("valid processor config rejected: %v", err)
	}
	for _, tc := range []struct{ name, path, want string }{
		{name: "max crops", path: `"max_crops":8`, want: "max_crops"},
		{name: "pooling", path: `"pooling_size":[2,2]`, want: "pooling_size"},
		{name: "patch", path: `"patch_size":14`, want: "patch_size"},
		{name: "overlap", path: `"overlap_margins":[4,4]`, want: "overlap_margins"},
		{name: "resample", path: `"resample":2`, want: "resample"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var replacement string
			switch tc.name {
			case "max crops":
				replacement = `"max_crops":9`
			case "pooling":
				replacement = `"pooling_size":[3,3]`
			case "patch":
				replacement = `"patch_size":16`
			case "overlap":
				replacement = `"overlap_margins":[2,2]`
			case "resample":
				replacement = `"resample":3`
			}
			data := []byte(strings.Replace(string(valid), tc.path, replacement, 1))
			if err := validateProcessorConfig(data); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}

func validMediaConfig(t *testing.T) Config {
	t.Helper()
	var cfg Config
	if err := json.Unmarshal([]byte(tinyConfig(t)), &cfg); err != nil {
		t.Fatal(err)
	}
	cfg.VisionConfig = VisionConfig{
		HiddenSize: 8, IntermediateSize: 12, NumHiddenLayers: 2,
		NumAttentionHeads: 2, NumKeyValueHeads: 2, HeadDim: 4,
		NumPositionEmbeddings: 4, PatchSize: 14, ImageSize: []int32{28, 28}, NumChannels: 3,
		LayerNormEps: 1e-6, HiddenAct: "gelu_pytorch_tanh", AttentionBias: true,
	}
	cfg.AdapterConfig = AdapterConfig{
		VisionFeatureLayer: []int{1, 0}, NumAttentionHeads: 2, NumKeyValueHeads: 2,
		HeadDim: 4, HiddenSize: 8, IntermediateSize: 12, TextHiddenSize: 8,
		NumPoolingPositions: 9, HiddenAct: "silu", AttentionBias: true,
	}
	return cfg
}
