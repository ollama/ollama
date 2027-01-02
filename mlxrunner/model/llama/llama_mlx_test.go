package llama

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

const (
	testHeadDim = 128
	testTokens  = 16
)

func testModelRoot(t *testing.T, config map[string]any) *model.Root {
	t.Helper()
	configData, err := json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	root := &model.Root{Manifest: &manifest.Manifest{}}
	for _, file := range []struct{ name, data string }{
		{"config.json", string(configData)},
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

// With one head and identity projections, the cached keys are RoPE(x).
func singleHeadConfig(ropeScaling map[string]any) map[string]any {
	cfg := map[string]any{
		"hidden_size": testHeadDim, "num_hidden_layers": 1, "intermediate_size": 256,
		"num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": testHeadDim,
		"vocab_size": 1, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
		"max_position_embeddings": 131072,
	}
	if ropeScaling != nil {
		cfg["rope_scaling"] = ropeScaling
	}
	return cfg
}

func testInput() []float32 {
	data := make([]float32, testTokens*testHeadDim)
	for i := range data {
		data[i] = float32(i%37-18) / 16
	}
	return data
}

func identityAttention() *Attention {
	weights := make([]float32, testHeadDim*testHeadDim)
	for i := range testHeadDim {
		weights[i*testHeadDim+i] = 1
	}
	linear := nn.NewLinear(mlx.FromValues(weights, testHeadDim, testHeadDim), nil)
	return &Attention{QProj: linear, KProj: linear, VProj: linear, OProj: linear}
}

func testBatch(offset int32) *batch.Batch {
	return &batch.Batch{
		InputIDs:     mlx.FromValues(make([]int32, testTokens), 1, testTokens),
		SeqOffsets:   []int32{offset},
		SeqQueryLens: []int32{testTokens},
	}
}

// baseInvFreqs are the unscaled inverse frequencies for rope_theta 500000.
func baseInvFreqs(scale float64) []float64 {
	inv := make([]float64, testHeadDim/2)
	for i := range inv {
		inv[i] = scale / math.Pow(500000, float64(2*i)/testHeadDim)
	}
	return inv
}

// hfRotate applies HF's rotate_half RoPE to row t at position offset+t.
func hfRotate(x []float32, invFreqs []float64, offset int) []float64 {
	half := testHeadDim / 2
	out := make([]float64, len(x))
	for tok := range testTokens {
		pos := float64(offset + tok)
		row := x[tok*testHeadDim : (tok+1)*testHeadDim]
		for d := range half {
			sin, cos := math.Sincos(pos * invFreqs[d])
			x1, x2 := float64(row[d]), float64(row[d+half])
			out[tok*testHeadDim+d] = x1*cos - x2*sin
			out[tok*testHeadDim+d+half] = x2*cos + x1*sin
		}
	}
	return out
}

// TestAttentionRopeMatchesHF compares cached keys with HF's RoPE, on both
// sides of the original 8192-token context. The llama3 frequencies are
// checked against HF in nn.TestLlama3InvFreqsReference.
func TestAttentionRopeMatchesHF(t *testing.T) {
	llama3 := map[string]any{
		"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
		"high_freq_factor": 4.0, "original_max_position_embeddings": 8192,
	}
	linear := map[string]any{"type": "linear", "factor": 4.0}
	x := testInput()

	for _, tc := range []struct {
		name    string
		scaling map[string]any
		want    []float64
	}{
		{"llama3", llama3, nn.Llama3InvFreqs(testHeadDim, 500000, &nn.RopeParameters{
			Factor: 8, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8192,
		})},
		{"linear", linear, baseInvFreqs(1.0 / 4)},
		{"none", nil, baseInvFreqs(1)},
	} {
		root := testModelRoot(t, singleHeadConfig(tc.scaling))
		for _, offset := range []int{0, 8184, 100000} {
			t.Run(fmt.Sprintf("%s/pos%d", tc.name, offset), func(t *testing.T) {
				mlxtest.Run(t, func(t *mlxtest.T) {
					loaded, err := newModel(root)
					if err != nil {
						t.Fatal(err)
					}
					m := loaded.(*Model)
					c := cache.NewKVCache()
					identityAttention().Forward(mlx.FromValues(x, 1, testTokens, testHeadDim), testBatch(int32(offset)), c,
						mlx.FromValues([]int32{int32(offset)}, 1), 1, testTokens, m.Config)
					keys := c.State()[0].AsType(mlx.DTypeFloat32)
					mlx.Eval(keys)
					got := keys.Floats()

					want := hfRotate(x, tc.want, offset)
					baseInv := baseInvFreqs(1)
					unscaled := hfRotate(x, baseInv, offset)
					// MLX computes the angle in float32 (~1e-6 relative error).
					tolerance := func(i int) float64 {
						d := i % testHeadDim % (testHeadDim / 2)
						return 2e-6 + 1e-6*float64(offset+testTokens)*baseInv[d]
					}
					discriminates := false
					for i := range want {
						err := math.Abs(float64(got[i]) - want[i])
						if !(err <= tolerance(i)) {
							t.Fatalf("key[%d] = %g, hf %g (err %g > tol %g)", i, got[i], want[i], err, tolerance(i))
						}
						if math.Abs(want[i]-unscaled[i]) > 100*tolerance(i) {
							discriminates = true
						}
					}
					if tc.scaling != nil && offset > 0 && !discriminates {
						t.Fatal("scaled and unscaled references are indistinguishable at this tolerance")
					}
				})
			})
		}
	}
}

// oldAttentionForward is a copy of Attention.Forward from before
// rope_scaling support.
func oldAttentionForward(a *Attention, x *mlx.Array, b *batch.Batch, c cache.Layer, positions *mlx.Array, B, L int32, cfg *Config) *mlx.Array {
	q := a.QProj.Forward(x)
	k := a.KProj.Forward(x)
	v := a.VProj.Forward(x)

	q = mlx.Reshape(q, B, L, cfg.NumAttentionHeads, cfg.HeadDim)
	q = mlx.Transpose(q, 0, 2, 1, 3)

	k = mlx.Reshape(k, B, L, cfg.NumKeyValueHeads, cfg.HeadDim)
	k = mlx.Transpose(k, 0, 2, 1, 3)

	v = mlx.Reshape(v, B, L, cfg.NumKeyValueHeads, cfg.HeadDim)
	v = mlx.Transpose(v, 0, 2, 1, 3)

	q = mlx.RoPEWithBase(q, int(cfg.HeadDim), false, cfg.RopeTheta, 1.0, positions)
	k = mlx.RoPEWithBase(k, int(cfg.HeadDim), false, cfg.RopeTheta, 1.0, positions)

	var kv nn.SDPAOption
	if c != nil {
		history := c.(cache.Attention).Update(b, k, v)
		kv = nn.WithKVHistory(history)
	} else {
		kv = nn.WithKV(k, v, b.SeqQueryLens)
	}
	out := nn.ScaledDotProductAttention(b, q, cfg.Scale, kv, nn.WithMask(nn.CausalMask()))
	out = mlx.Reshape(mlx.Transpose(out, 0, 2, 1, 3), B, L, cfg.NumAttentionHeads*cfg.HeadDim)
	return a.OProj.Forward(out)
}

// TestAttentionNoScalingUnchanged checks that configs without rope_scaling
// are bit-identical to oldAttentionForward.
func TestAttentionNoScalingUnchanged(t *testing.T) {
	x := testInput()
	for _, tc := range []struct {
		name   string
		config map[string]any
	}{
		{"no rope_scaling", singleHeadConfig(nil)},
		// Older Llama configs have no head_dim.
		{"derived head_dim", func() map[string]any {
			cfg := singleHeadConfig(nil)
			delete(cfg, "head_dim")
			return cfg
		}()},
	} {
		root := testModelRoot(t, tc.config)
		for _, offset := range []int{0, 9000} {
			t.Run(fmt.Sprintf("%s/pos%d", tc.name, offset), func(t *testing.T) {
				mlxtest.Run(t, func(t *mlxtest.T) {
					loaded, err := newModel(root)
					if err != nil {
						t.Fatal(err)
					}
					cfg := loaded.(*Model).Config
					if cfg.RopeFreqs != nil || cfg.RopePositionScale != 1 {
						t.Fatalf("unexpected rope state: freqs %v scale %g", cfg.RopeFreqs, cfg.RopePositionScale)
					}
					a := identityAttention()
					run := func(forward func(*Attention, *mlx.Array, *batch.Batch, cache.Layer, *mlx.Array, int32, int32, *Config) *mlx.Array) ([]float32, []float32) {
						c := cache.NewKVCache()
						out := forward(a, mlx.FromValues(x, 1, testTokens, testHeadDim), testBatch(int32(offset)), c,
							mlx.FromValues([]int32{int32(offset)}, 1), 1, testTokens, cfg)
						out = out.AsType(mlx.DTypeFloat32)
						keys := c.State()[0].AsType(mlx.DTypeFloat32)
						mlx.Eval(out, keys)
						return out.Floats(), keys.Floats()
					}
					newOut, newKeys := run((*Attention).Forward)
					oldOut, oldKeys := run(oldAttentionForward)
					for i := range oldOut {
						if math.Float32bits(newOut[i]) != math.Float32bits(oldOut[i]) {
							t.Fatalf("output[%d] = %g, old %g", i, newOut[i], oldOut[i])
						}
					}
					for i := range oldKeys {
						if math.Float32bits(newKeys[i]) != math.Float32bits(oldKeys[i]) {
							t.Fatalf("key[%d] = %g, old %g", i, newKeys[i], oldKeys[i])
						}
					}
				})
			})
		}
	}
}
