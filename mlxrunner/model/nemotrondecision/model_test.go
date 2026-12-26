package nemotrondecision

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model/llama"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func TestDecisionAttention(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// Equal Q/K scores make position zero the mean of all real V rows.
		// One row has a future token; the other's second token is padding.
		id := nn.NewLinear(mlx.FromValues([]float32{1, 0, 0, 1}, 2, 2), nil)
		zero := nn.NewLinear(mlx.Zeros(mlx.DTypeFloat32, 2, 2), nil)
		att := &llama.Attention{QProj: zero, KProj: zero, VProj: id, OProj: id}
		b := &batch.Batch{InputIDs: mlx.FromValues([]int32{0, 1, 0, 2}, 2, 2), SeqOffsets: []int32{0, 0}, SeqQueryLens: []int32{2, 1}}
		m := &Model{Model: &llama.Model{
			Config: &llama.Config{HeadDim: 2, NumAttentionHeads: 1, NumKeyValueHeads: 1, Scale: float32(1 / math.Sqrt(2)), RopeTheta: 10000},
		}}
		if m.NewCaches() != nil {
			t.Fatal("decision reads cannot reuse prefixes")
		}
		if err := m.LoadWeights(map[string]*mlx.Array{}); err == nil || !strings.Contains(err.Error(), "lm_head") {
			t.Fatalf("missing untied head: %v", err)
		}
		x := mlx.FromValues([]float32{1, 0, 3, 4, 1, 0, 99, 99}, 2, 2, 2)
		y := m.attention(att, x, b, mlx.FromValues(b.SeqOffsets, 2), nil)
		got := y.Slice(mlx.Slice(), mlx.Slice(0, 1), mlx.Slice()).Floats()
		for i, w := range []float32{2, 2, 1, 0} {
			if !(math.Abs(float64(got[i]-w)) < 1e-5) {
				t.Fatalf("first rows %v", got)
			}
		}
	})
}

func TestMinistralQueryGain(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := &Model{window: 16384, beta: 0.1}
		if g := m.queryGain([]int32{0}, 16384, mlx.DTypeFloat32); g != nil {
			t.Fatal("expected identity for short rows")
		}
		g := m.queryGain([]int32{16383, 32767}, 3, mlx.DTypeFloat32)
		if !slices.Equal(g.Dims(), []int{2, 1, 3, 1}) {
			t.Fatalf("gain dimensions: %v", g.Dims())
		}
		for i, v := range g.Floats() {
			want := 1 + 0.1*math.Log(float64([]int{1, 2, 2, 2, 3, 3}[i]))
			if !(math.Abs(float64(v)-want) < 1e-6) {
				t.Fatalf("gain[%d] = %g, want %g", i, v, want)
			}
		}
	})
}

func TestNemotronConfig(t *testing.T) {
	const backbone = `{
        "model_type":"ministral3",
        "num_hidden_layers":34,"hidden_size":4096,
        "num_attention_heads":32,"num_key_value_heads":8,"intermediate_size":14336,"vocab_size":131072,
        "rms_norm_eps":0.00001,"is_causal":false,"head_dim":128,"max_position_embeddings":262144,
        "mask_token_id":100,"state_end_token_id":101,"hidden_act":"silu",
        "rope_parameters":{"rope_type":"yarn","rope_theta":5000000,
        "original_max_position_embeddings":16384,"factor":16,
        "llama_4_scaling_beta":0.1,"mscale":1,"mscale_all_dim":1}
    }`
	const meta = `{
        "decision_attention_layout":"state_sees_own_question","max_input_tokens":131072,
        "max_questions":512,"max_candidates_per_read":1024,
        "readout_token_id":100,"state_end_token_id":101,
        "noul_options":["false","true"],
        "temperature":{"choice":1,"score":1,"noul":1},
        "labels":{"choice":["A","B"],"score":["A","B"],"noul":["A","B"]}
    }`
	cfg, err := parseConfig([]byte(backbone), []byte(meta))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Config.HeadDim != 128 || cfg.RopeTheta != 5000000 || cfg.limit() != 131072 {
		t.Fatal("wrong decision head or context")
	}
	for _, s := range []string{
		strings.Replace(meta, "own_question", "no_questions", 1),
		strings.Replace(meta, "101", "100", 1),
		strings.Replace(meta, `"score":1`, `"score":0`, 1),
		strings.Replace(meta, `"A","B"`, `"A","A"`, 1),
	} {
		if _, err := parseConfig([]byte(backbone), []byte(s)); err == nil {
			t.Errorf("bad sidecar accepted %s", s)
		}
	}
	if _, err := parseConfig([]byte(strings.Replace(backbone, `"is_causal":false`, `"is_causal":true`, 1)), []byte(meta)); err == nil {
		t.Fatal("accepted causal model")
	}
	wide := strings.NewReplacer(`"head_dim":128`, `"head_dim":1024`, `"hidden_size":4096`, `"hidden_size":32768`).Replace(backbone)
	if _, err := parseConfig([]byte(wide), []byte(meta)); err == nil {
		t.Fatal("accepted unsupported head dimension with matching hidden size")
	}
}

func TestNemotronVocabTables(t *testing.T) {
	tok, err := tokenizer.LoadFromBytes([]byte(`{"model":{"type":"BPE","vocab":{"A":0,"B":1,"X":7}}}`))
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name        string
		vocab       int32
		embed, head []int
		wantErr     string
	}{
		{"packed", 6, []int{8, 8}, []int{6, 8}, ""},
		{"tokenizer ID", 6, []int{7, 8}, []int{6, 8}, "model.embed_tokens.weight"},
		{"short embedding", 9, []int{8, 8}, []int{9, 8}, "model.embed_tokens.weight"},
		{"short head", 9, []int{9, 8}, []int{8, 8}, "lm_head.weight"},
		{"embedding rank", 6, []int{8}, []int{6, 8}, "model.embed_tokens.weight"},
		{"head rank", 6, []int{8, 8}, []int{6, 1, 8}, "lm_head.weight"},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			cfg := &llama.Config{VocabSize: tc.vocab, HiddenSize: 32, RMSNormEps: 1e-5, QuantMode: "mxfp8", QuantGroupSize: 32, QuantBits: 8}
			m := &Model{Model: &llama.Model{Config: cfg}, tok: tok}
			err := m.LoadWeights(map[string]*mlx.Array{
				"model.embed_tokens.weight":       mlx.Zeros(mlx.DTypeUint32, tc.embed...),
				"model.embed_tokens.weight_scale": mlx.Zeros(mlx.DTypeUint8, tc.embed[0], 1),
				"lm_head.weight":                  mlx.Zeros(mlx.DTypeUint32, tc.head...),
				"lm_head.weight_scale":            mlx.Zeros(mlx.DTypeUint8, tc.head[0], 1),
				"model.norm.weight":               mlx.Zeros(mlx.DTypeFloat32, 32),
			})
			if tc.wantErr == "" {
				if err != nil {
					t.Fatal(err)
				}
			} else if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("expected error for %s, got %v", tc.wantErr, err)
			}
		})
	}
}

func TestWholeForwardReadsFuture(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		id := nn.NewLinear(mlx.FromValues([]float32{1, 0, 0, 1}, 2, 2), nil)
		zero := nn.NewLinear(mlx.Zeros(mlx.DTypeFloat32, 2, 2), nil)
		norm := nn.NewRMSNorm(mlx.FromValues([]float32{1, 1}, 2), 1e-5)
		layer := &llama.Layer{
			Attention:     &llama.Attention{QProj: zero, KProj: zero, VProj: id, OProj: id},
			AttentionNorm: norm, MLPNorm: norm,
			MLP: &llama.MLP{GateProj: zero, UpProj: zero, DownProj: zero},
		}
		m := &Model{Model: &llama.Model{
			Config:      &llama.Config{HeadDim: 2, NumAttentionHeads: 1, NumKeyValueHeads: 1, Scale: 1, RopeTheta: 10000, RMSNormEps: 1e-5},
			EmbedTokens: nn.NewEmbedding(id.Weight), Layers: []*llama.Layer{layer}, Norm: norm,
		}}
		b := &batch.Batch{InputIDs: mlx.FromValues([]int32{0, 1}, 1, 2), SeqOffsets: []int32{0}, SeqQueryLens: []int32{2}}
		h, _ := m.Forward(b, nil)
		values := h.Floats()
		if !(values[1] > 0.1 && values[2] > 0.1) {
			t.Fatalf("missing bidirectional influence: %v", values)
		}
	})
}

func TestLongForwardReleasesResiduals(t *testing.T) {
	mlxtest.SkipHeavy(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		const length, width = 4096, 64
		zero := nn.NewLinear(mlx.Zeros(mlx.DTypeBFloat16, width, width), nil)
		norm := nn.NewRMSNorm(mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, width), 1), 1e-5)
		layer := &llama.Layer{
			Attention:     &llama.Attention{QProj: zero, KProj: zero, VProj: zero, OProj: zero},
			AttentionNorm: norm, MLPNorm: norm,
			MLP: &llama.MLP{GateProj: zero, UpProj: zero, DownProj: zero},
		}
		m := &Model{Model: &llama.Model{
			Config:      &llama.Config{HeadDim: width, NumAttentionHeads: 1, NumKeyValueHeads: 1, Scale: 1, RopeTheta: 10000, RMSNormEps: 1e-5},
			EmbedTokens: nn.NewEmbedding(zero.Weight), Norm: norm,
		}}
		b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, length), SeqOffsets: []int32{0}, SeqQueryLens: []int32{length}}
		// Measure before the caller's scope releases the forward's handles.
		active := func(depth int) (bytes int) {
			m.Layers = slices.Repeat([]*llama.Layer{layer}, depth)
			mlx.Scoped(func() {
				h, _ := m.Forward(b, nil)
				mlx.Eval(h)
				mlx.DefaultStream().Synchronize()
				bytes = mlx.ActiveMemory()
			})
			return bytes
		}
		shallow := active(2)
		const residualBytes = length * width * 2 // BF16
		if growth := active(8) - shallow; growth > 2*residualBytes {
			t.Fatalf("six extra layers retained %d bytes; one residual is %d", growth, residualBytes)
		}
	})
}
