package create

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestQwen4CompatTokenizerConfigFile(t *testing.T) {
	const (
		qwen4Config = `{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe"}`
		otherConfig = `{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe"}`
	)
	source := func(t *testing.T, config string, rootTokenizer, compatTokenizer bool) string {
		t.Helper()
		dir := t.TempDir()
		writeConfigJSON(t, dir, config)
		if rootTokenizer {
			if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(`{}`), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		if compatTokenizer {
			if err := os.Mkdir(filepath.Join(dir, "tokenizer-compat"), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, filepath.FromSlash(qwen4CompatTokenizer)), []byte(`{}`), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return dir
	}

	for _, tt := range []struct {
		name           string
		config         string
		root, compat   bool
		wantCompat     bool
		wantErrContain string
	}{
		{name: "qwen4 without a root tokenizer", config: qwen4Config, compat: true, wantCompat: true},
		{name: "root tokenizer wins", config: qwen4Config, root: true, compat: true},
		{name: "other architectures ignore the folder", config: otherConfig, compat: true},
		{name: "qwen4 without any tokenizer", config: qwen4Config, wantErrContain: qwen4CompatTokenizer},
	} {
		t.Run(tt.name, func(t *testing.T) {
			files, err := SafetensorsConfigFiles(source(t, tt.config, tt.root, tt.compat))
			if tt.wantErrContain != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErrContain) {
					t.Fatalf("err = %v, want one naming %s", err, tt.wantErrContain)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := slices.Contains(files, qwen4CompatTokenizer); got != tt.wantCompat {
				t.Fatalf("compat tokenizer listed = %v, want %v: %v", got, tt.wantCompat, files)
			}
		})
	}
}

func TestQwen4ExpQuantizationType(t *testing.T) {
	policy := qwen4ExpImportTransform{}

	tests := []struct {
		name     string
		tensor   string
		shape    []int32
		quantize string
		want     string
	}{
		{
			name:     "PLE shard uses requested NVFP4",
			tensor:   "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
			shape:    []int32{156250, 2560},
			quantize: "nvfp4",
			want:     "nvfp4",
		},
		{
			name:     "PLE shard preserves explicit MXFP8 request",
			tensor:   "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
			shape:    []int32{156250, 2560},
			quantize: "mxfp8",
			want:     "mxfp8",
		},
		{
			name:     "token embedding",
			tensor:   "model.language_model.embed_tokens.weight",
			shape:    []int32{248320, 2560},
			quantize: "nvfp4",
			want:     "mxfp8",
		},
		{
			name:     "low rank projection",
			tensor:   "model.language_model.layers.0.linear_attn.in_proj_a.weight",
			shape:    []int32{24, 5120},
			quantize: "nvfp4",
			want:     "",
		},
		{
			name:     "ordinary projection",
			tensor:   "model.language_model.layers.0.linear_attn.out_proj.weight",
			shape:    []int32{5120, 3072},
			quantize: "nvfp4",
			want:     "mxfp8",
		},
		{
			name:     "QSA query projection",
			tensor:   "model.language_model.layers.3.self_attn.q_proj.weight",
			shape:    []int32{12288, 2560},
			quantize: "nvfp4",
			want:     "",
		},
		{
			name:     "MTP routed expert",
			tensor:   "mtp.layers.0.mlp.experts.0.down_proj.weight",
			shape:    []int32{2560, 1024},
			quantize: "nvfp4",
			want:     "nvfp4",
		},
		{
			name:     "MTP control path",
			tensor:   "mtp.layers.0.self_attn.q_proj.weight",
			shape:    []int32{12288, 2560},
			quantize: "nvfp4",
			want:     "",
		},
		{
			name:     "main routed expert",
			tensor:   "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
			shape:    []int32{2560, 1024},
			quantize: "nvfp4",
			want:     "nvfp4",
		},
		{
			name:     "QSA query projection mxfp8",
			tensor:   "model.language_model.layers.3.self_attn.q_proj.weight",
			shape:    []int32{12288, 2560},
			quantize: "mxfp8",
			want:     "mxfp8",
		},
		{
			name:     "hyperconnection projection",
			tensor:   "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
			shape:    []int32{2560, 2560},
			quantize: "nvfp4",
			want:     "mxfp8",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := policy.quantizationType(tt.tensor, tt.shape, tt.quantize); got != tt.want {
				t.Fatalf("quantizationType(%q, %v, %q) = %q, want %q", tt.tensor, tt.shape, tt.quantize, got, tt.want)
			}
		})
	}
}
