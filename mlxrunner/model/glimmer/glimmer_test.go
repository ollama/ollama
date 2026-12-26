package glimmer

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func testConfig() Config {
	return Config{
		HiddenSize:               6656,
		NumHiddenLayers:          4,
		IntermediateSize:         19968,
		NumAttentionHeads:        32,
		NumKeyValueHeads:         2,
		HeadDim:                  128,
		VocabSize:                202048,
		RMSNormEps:               1e-5,
		PostNormEps:              1e-8,
		RopeTheta:                500000,
		MaxPositionEmbeddings:    16384,
		SlidingWindow:            2048,
		LayerTypes:               []string{"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"},
		NoRopeLayers:             []int32{1, 1, 1, 0},
		NormalizeTokenEmbeddings: true,
		UseQKNorm:                true,
		QKScaleFactor:            43.7840518911,
		UseAttentionOutputGate:   true,
		OutputMultiplier:         0.19611613,
		OutputSoftCapTemp:        20,
	}
}

func marshalConfig(t *testing.T, cfg Config) []byte {
	t.Helper()
	data, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestParseConfig(t *testing.T) {
	cfg, err := parseConfig(marshalConfig(t, testConfig()))
	if err != nil {
		t.Fatal(err)
	}

	if got, want := cfg.AttentionScale, float32(1/math.Sqrt(128)); math.Abs(float64(got-want)) > 1e-7 {
		t.Errorf("AttentionScale = %g, want %g", got, want)
	}
	if got, want := cfg.QueryScale, float32(float64(cfg.QKScaleFactor)/math.Sqrt(128)); math.Abs(float64(got-want)) > 1e-7 {
		t.Errorf("QueryScale = %g, want %g", got, want)
	}
}

func TestParseOfficialHFConfig(t *testing.T) {
	data := []byte(`{
		"text_config": {
			"hidden_size": 6656,
			"num_hidden_layers": 4,
			"intermediate_size": 19968,
			"num_attention_heads": 32,
			"num_key_value_heads": 2,
			"head_dim": 128,
			"vocab_size": 202048,
			"rms_norm_eps": 0.00001,
			"post_norm_eps": 1e-8,
			"max_position_embeddings": 131072,
			"sliding_window": 2048,
			"layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
			"layer_rope_theta": [500000, 500000, 500000, 0],
			"qk_scale_factor": 3.87,
			"output_multiplier": 0.19611613513818404,
			"final_logit_softcapping": 20,
			"rope_parameters": {"rope_theta": 500000}
		},
		"vision_config": {
			"hidden_size": 1536,
			"intermediate_size": 8960,
			"num_attention_heads": 16,
			"num_hidden_layers": 4,
			"patch_size": 14,
			"patch_temporal": 2,
			"merge_size": 2,
			"pos_emb_height": 32,
			"pos_emb_width": 32,
			"layer_types": ["window_attention", "window_attention", "window_attention", "full_attention"]
		},
		"image_token_id": 200092,
		"out_hidden_size": 6144,
		"projector_hidden_size": 4096
	}`)

	cfg, err := parseConfig(data)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.QueryScale != 3.87 {
		t.Errorf("QueryScale = %g, want 3.87", cfg.QueryScale)
	}
	if cfg.MaxPositionEmbeddings != 131072 {
		t.Errorf("MaxPositionEmbeddings = %d, want 131072", cfg.MaxPositionEmbeddings)
	}
	if !slices.Equal(cfg.NoRopeLayers, []int32{1, 1, 1, 0}) {
		t.Errorf("NoRopeLayers = %v, want [1 1 1 0]", cfg.NoRopeLayers)
	}
	if !cfg.NormalizeTokenEmbeddings {
		t.Error("HF target embeddings require a weightless RMSNorm")
	}
	if !cfg.NormalizeVisionEmbeddings {
		t.Error("NormalizeVisionEmbeddings = false, want true")
	}
	if cfg.RoPEInterleaved {
		t.Error("RoPEInterleaved = true, want half-rotation layout")
	}
	if cfg.VisionSparseAttentionFactor != 4 || cfg.VisionOutputDim != 6144 || cfg.VisionAdapterDim != 4096 {
		t.Errorf("vision config = factor %d, output %d, adapter %d", cfg.VisionSparseAttentionFactor, cfg.VisionOutputDim, cfg.VisionAdapterDim)
	}
}

func TestHFEmbeddingNormalization(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		cfg := configFromHF(glimmerHFConfig{TextConfig: &glimmerHFTextConfig{RMSNormEps: 1e-5}})
		// HF lookup rows have RMS near 1/16. The target normalizes them,
		// but a drafter that borrows the table must still get raw embeddings.
		row := []float32{0.0625, -0.0625, 0.0625, -0.0625}
		m := Model{Config: &cfg, EmbedTokens: nn.NewEmbedding(mlx.FromValues(row, 1, len(row)))}
		ids := mlx.FromValues([]int32{0}, 1)
		target, raw := m.embed(ids), m.TokenEmbeddings(ids)
		mlx.Eval(target, raw)
		if !slices.Equal(raw.Floats(), row) {
			t.Fatalf("raw embedding = %v, want %v", raw.Floats(), row)
		}
		got := target.Floats()
		for i, x := range row {
			want := float64(x) / math.Sqrt(0.0625*0.0625+1e-5)
			if math.Abs(float64(got[i])-want) > 1e-6 {
				t.Fatalf("target embedding[%d] = %g, want %g", i, got[i], want)
			}
		}
	})
}

func TestValidateTokenizerEOS(t *testing.T) {
	const tokenizerJSON = `{
		"model": {
			"type": "BPE",
			"vocab": {"x": 0},
			"merges": []
		},
		"added_tokens": [
			{"id": 1, "content": "<|start|>", "special": true},
			{"id": 2, "content": "<|message|>", "special": true},
			{"id": 3, "content": "<|eom|>", "special": true},
			{"id": 4, "content": "<|eot|>", "special": true},
			{"id": 5, "content": "<|end_of_text|>", "special": true}
		]
	}`

	tests := []struct {
		name string
		eos  string
		want string
	}{
		{name: "official boundaries", eos: `[5, 4]`},
		{name: "message boundary is terminal", eos: `[5, 3, 4]`, want: "<|eom|> must be a non-terminal"},
		{name: "end of turn is not terminal", eos: `[5]`, want: "<|eot|> must be an EOS token"},
		{name: "end of text is not terminal", eos: `[4]`, want: "<|end_of_text|> must be an EOS token"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tok, err := tokenizer.LoadFromBytesWithConfig([]byte(tokenizerJSON), &tokenizer.TokenizerConfig{
				GenerationConfigJSON: []byte(`{"eos_token_id":` + tt.eos + `}`),
			})
			if err != nil {
				t.Fatal(err)
			}

			err = validateTokenizer(tok)
			if tt.want == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("validateTokenizer() error = %v, want containing %q", err, tt.want)
			}
		})
	}
}

func TestParseConfigRejectsInvalidSchedules(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Config)
		want   string
	}{
		{"layer count", func(cfg *Config) { cfg.LayerTypes = cfg.LayerTypes[:3] }, "layer_types has 3 entries"},
		{"layer type", func(cfg *Config) { cfg.LayerTypes[0] = "linear_attention" }, `unsupported value "linear_attention"`},
		{"RoPE flag", func(cfg *Config) { cfg.NoRopeLayers[0] = 2 }, "no_rope_layers[0] has unsupported value 2"},
		{"sliding window", func(cfg *Config) { cfg.SlidingWindow = 0 }, "invalid sliding_window: 0"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := testConfig()
			tt.mutate(&cfg)
			_, err := parseConfig(marshalConfig(t, cfg))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("parseConfig() error = %v, want containing %q", err, tt.want)
			}
		})
	}
}

func TestNewCachesMatchesAttentionSchedule(t *testing.T) {
	cfg := testConfig()
	m := Model{
		Config: &cfg,
		Layers: []*Layer{
			{IsSliding: true},
			{IsSliding: true},
			{IsSliding: true},
			{IsSliding: false},
		},
	}

	caches := m.NewCaches()
	for i := range 3 {
		if _, ok := caches[i].(*cache.RotatingKVCache); !ok {
			t.Errorf("cache %d = %T, want *cache.RotatingKVCache", i, caches[i])
		}
	}
	if _, ok := caches[3].(*cache.KVCache); !ok {
		t.Errorf("cache 3 = %T, want *cache.KVCache", caches[3])
	}
}

func TestUnembedReturnsFloat32Logits(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		input := mlx.FromValues([]float32{1}, 1, 1, 1).AsType(mlx.DTypeBFloat16)
		weight := mlx.FromValues([]float32{1, 2}, 2, 1).AsType(mlx.DTypeBFloat16)
		m := Model{
			LMHead: nn.NewLinear(weight, nil),
			Config: &Config{
				OutputMultiplier:  0.19611613,
				OutputSoftCapTemp: 20,
			},
		}

		if got := m.Unembed(input).DType(); got != mlx.DTypeFloat32 {
			t.Fatalf("Unembed() dtype = %v, want %v", got, mlx.DTypeFloat32)
		}
	})
}

func TestComputeImageSizeMatchesReference(t *testing.T) {
	tests := []struct {
		width, height             int
		targetWidth, targetHeight int
		tokens                    int
	}{
		{1, 1, 28, 28, 1},
		{100, 100, 112, 112, 16},
		{640, 480, 644, 476, 391},
		{480, 640, 476, 644, 391},
		{1920, 1080, 1932, 1092, 2691},
		{1080, 1920, 1092, 1932, 2691},
		{4000, 4000, 1792, 1792, 4096},
		{8192, 512, 7168, 448, 4096},
		{512, 8192, 448, 7168, 4096},
		{1234, 987, 1260, 1008, 1620},
	}

	for _, tt := range tests {
		t.Run(fmt.Sprintf("%dx%d", tt.width, tt.height), func(t *testing.T) {
			width, height, tokens := computeImageSize(tt.width, tt.height, 28, maxImageTokens)
			if width != tt.targetWidth || height != tt.targetHeight || tokens != tt.tokens {
				t.Fatalf("computeImageSize(%d, %d) = (%d, %d, %d), want (%d, %d, %d)",
					tt.width, tt.height, width, height, tokens,
					tt.targetWidth, tt.targetHeight, tt.tokens)
			}
		})
	}
}

func TestComputeImageSizeDeterministicTieBreak(t *testing.T) {
	width, height, tokens := computeImageSize(128, 128, 28, maxImageTokens)
	if width != 140 || height != 140 || tokens != 25 {
		t.Fatalf("computeImageSize() = %dx%d (%d tokens), want 140x140 (25 tokens)", width, height, tokens)
	}
}

func TestSparseVisionPermutation(t *testing.T) {
	permutation, lengths := sparseVisionPermutation(3, 5, 2, 3)
	wantPermutation := []int32{0, 1, 2, 5, 6, 7, 3, 4, 8, 9, 10, 11, 12, 13, 14}
	wantLengths := []int{6, 4, 3, 2}
	if !slices.Equal(permutation, wantPermutation) {
		t.Fatalf("permutation = %v, want %v", permutation, wantPermutation)
	}
	if !slices.Equal(lengths, wantLengths) {
		t.Fatalf("lengths = %v, want %v", lengths, wantLengths)
	}
}

func TestVisionPositionLayouts(t *testing.T) {
	// A square patch grid would hide a swap of the target dimensions.
	for _, tc := range []struct {
		name, vision string
		want         []float32
	}{
		{"legacy xy", `{}`, []float32{0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5}},
		{"row-major ij", `{"use_ij_pos_encoding":true}`, []float32{2, 3, 4, 5, 10, 11, 12, 13}},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			var v glimmerHFVisionConfig
			if err := json.Unmarshal([]byte(tc.vision), &v); err != nil {
				t.Fatal(err)
			}
			v.PosEmbeddingHeight, v.PosEmbeddingWidth = 4, 4
			cfg := configFromHF(glimmerHFConfig{TextConfig: &glimmerHFTextConfig{}, VisionConfig: &v})
			table := mlx.FromValues([]float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 16, 1)
			got := cfg.interpolateVisionPositions(table, 2, 4)
			mlx.Eval(got)
			if !slices.Equal(got.Floats(), tc.want) {
				t.Fatalf("positions = %v, want %v", got.Floats(), tc.want)
			}
		})
	}
}

func TestTextRoPELayouts(t *testing.T) {
	legacy, err := parseConfig(marshalConfig(t, testConfig()))
	if err != nil {
		t.Fatal(err)
	}
	hf := configFromHF(glimmerHFConfig{TextConfig: &glimmerHFTextConfig{}})
	// The same vector at position 1 using the HF rotate_half convention
	// vs the original adjacent-pair rotations, with frequencies 1 and 0.01.
	for _, tc := range []struct {
		name string
		cfg  Config
		want []float32
	}{
		{"HF", hf, []float32{0.47826743, 2.9898503, 4.4464884, 1.0299495}},
		{"legacy", legacy, []float32{-0.36320353, 4.9867907, 1.9899001, 1.0199497}},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			cfg := tc.cfg
			cfg.HeadDim, cfg.RopeTheta = 4, 10000
			x := mlx.FromValues([]float32{4, 3, 2, 1}, 1, 1, 1, 4)
			out := cfg.applyTextRoPE(x, mlx.FromValues([]int32{1}, 1))
			mlx.Eval(out)
			got := out.Floats()
			for i, want := range tc.want {
				if math.Abs(float64(got[i]-want)) > 1e-5 {
					t.Fatalf("rotated = %v, want %v", got, tc.want)
				}
			}
		})
	}
}

func TestApplyVisionRoPELayouts(t *testing.T) {
	tests := []struct {
		name        string
		interleaved bool
		want        []float32
	}{
		{
			name: "official half rotation",
			want: []float32{
				1*0.5 - 3*0.75,
				2*0.25 - 4*0.125,
				3*0.5 + 1*0.75,
				4*0.25 + 2*0.125,
			},
		},
		{
			name:        "legacy interleaved rotation",
			interleaved: true,
			want: []float32{
				1*0.5 - 2*0.75,
				1*0.75 + 2*0.5,
				3*0.25 - 4*0.125,
				3*0.125 + 4*0.25,
			},
		},
	}

	for _, tt := range tests {
		mlxtest.RunSubtest(t, tt.name, func(t *mlxtest.T) {
			x := mlx.FromValues([]float32{1, 2, 3, 4}, 1, 1, 1, 4)
			cos := mlx.FromValues([]float32{0.5, 0.25}, 1, 2)
			sin := mlx.FromValues([]float32{0.75, 0.125}, 1, 2)
			got := applyVisionRoPE(x, cos, sin, tt.interleaved)
			mlx.Eval(got)
			if !slices.Equal(got.Floats(), tt.want) {
				t.Fatalf("applyVisionRoPE() = %v, want %v", got.Floats(), tt.want)
			}
		})
	}
}
