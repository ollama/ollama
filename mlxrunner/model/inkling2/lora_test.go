package inkling2

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model/lora"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestLoRALayoutRejectsMissingLoop(t *testing.T) {
	config := fmt.Sprintf(`{"architectures":[%q],"text_config":%s}`, loopArchitecture, smallTextConfig)
	if _, err := ParseAdapterLayout([]byte(config)); err == nil {
		t.Fatal("accepted a looped architecture without loop_config")
	}
}

func TestLoRAVerificationMatchesDecode(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const width, rank, output = 2304, 16, 128
			rng := rand.New(rand.NewPCG(23, 42))
			weights := func(rows, columns int) *mlx.Array {
				values := make([]float32, rows*columns)
				for i := range values {
					values[i] = rng.Float32() - 0.5
				}
				return mlx.FromValues(values, rows, columns)
			}
			input := weights(shortTargetRows, width).AsType(mlx.DTypeBFloat16)
			a := weights(rank, width).Transpose(1, 0)
			b := weights(output, rank).Transpose(1, 0)
			m := targetModel{
				Output:   nn.NewLinear(mlx.Zeros(mlx.DTypeFloat32, output, width), nil),
				headLoRA: &lora.Factors{AT: a, BT: b, Scale: 2},
			}
			expert := &lora.Factors{AT: a, BT: b.ExpandDims(0), Scale: 2}
			// The same token must get the same logits and routed update
			// whether decoded alone or followed by draft proposals.
			var logits, routed []float32
			for n := 1; n <= shortTargetRows; n++ {
				x := input.Slice(mlx.Slice(0, n), mlx.Slice())
				head := m.Unembed(x.Reshape(1, n, width)).Floats()[:output]
				delta := addExpert(mlx.FromValue(float32(0)), x.Reshape(n, 1, 1, width), mlx.Zeros(mlx.DTypeInt32, n, 1), expert).Floats()[:output]
				if n == 1 {
					logits, routed = head, delta
					continue
				}
				if !slices.Equal(logits, head) || !slices.Equal(routed, delta) {
					t.Errorf("verification width %d changed LoRA results (head=%t expert=%t)", n, !slices.Equal(logits, head), !slices.Equal(routed, delta))
				}
			}
		})
	})
}

func TestLoRAExpertRoutes(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			// Two tokens select opposite experts. Gate/up share A, down shares B.
			input := mlx.FromValues([]float32{1, 2, 4, 1}, 2, 1, 1, 2)
			idx := mlx.FromValues([]int32{1, 0, 0, 1}, 2, 2)
			up := &lora.Factors{AT: mlx.FromValues([]float32{1, 2}, 2, 1), BT: mlx.FromValues([]float32{3, 5}, 2, 1, 1), Scale: 2}
			out := addExpert(mlx.FromValue(float32(0)), input, idx, up)
			if got := out.Floats(); !slices.Equal(got, []float32{50, 30, 36, 60}) {
				t.Fatalf("gate/up routes: %v", got)
			}
			down := &lora.Factors{AT: mlx.FromValues([]float32{7, 11}, 2, 1, 1), BT: mlx.FromValues([]float32{1, 2}, 1, 2), Scale: 2}
			if got := addExpert(mlx.FromValue(float32(0)), out, idx, down).Floats(); !slices.Equal(got, []float32{1100, 2200, 420, 840, 504, 1008, 1320, 2640}) {
				t.Fatalf("down routes: %v", got)
			}
		})
	})
}

func TestLoRAAttentionSlices(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			linear := func(rows ...float32) *nn.Linear {
				return nn.NewLinear(mlx.FromValues(rows, len(rows), 1), nil)
			}
			delta := func(b float32) *lora.Factors {
				return &lora.Factors{AT: mlx.FromValues([]float32{1}, 1, 1), BT: mlx.FromValues([]float32{b}, 1, 1), Scale: 2}
			}
			// Q, relative, gate, sink, K, K-convolution, V, V-convolution.
			a := selfAttention{
				heads: 1, headDim: 1, kvHeads: 1, PositionProjection: mlx.FromValues([]float32{1}, 1, 1),
				Projection: linear(1, 2, 3, 4, 5, 6, 7, 8), QueryRows: linear(1, 2, 3, 4), KeyRows: linear(5, 6), ValueRows: linear(7, 8), Output: linear(9),
				lora: &attentionLoRA{query: delta(10), relative: delta(20), gate: delta(30), key: delta(40), value: delta(50)}, outputLoRA: delta(60),
			}
			input := func(v float32) *mlx.Array { return mlx.FromValues([]float32{v}, 1, 1, 1) }
			check := func(x *mlx.Array, want ...float32) {
				if got := x.Floats(); !slices.Equal(got, want) {
					t.Fatalf("got %v want %v", got, want)
				}
			}
			x := input(2)
			q, k, v := a.project(x, x, x)
			check(q, 42, 84, 126, 8)
			check(k, 170, 12)
			check(v, 214, 16)
			q, k, v = a.project(x, input(3), input(4))
			check(q, 42, 84, 126, 8)
			check(k, 255, 18)
			check(v, 428, 32)
			check(a.output(x, false), 258)
			// A K/V-only adapter with a shared input must drop the stale K/V
			// copy in the query stack: the fused convolution would read it.
			a.lora = &attentionLoRA{key: delta(40), value: delta(50)}
			q, k, v = a.project(x, x, x)
			check(q, 2, 4, 6, 8)
			check(k, 170, 12)
			check(v, 214, 16)
		})
	})
}

func TestLoRAHeadBeforeSoftcap(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			head := &lora.Factors{AT: mlx.FromValues([]float32{1}, 1, 1), BT: mlx.FromValues([]float32{2, 3}, 1, 2), Scale: 2}
			m := targetModel{Output: nn.NewLinear(mlx.FromValues([]float32{2, 4}, 2, 1), nil), headLoRA: head, config: textConfig{LogitCap: 10}}
			got := m.Unembed(mlx.FromValues([]float32{1}, 1, 1, 1)).Floats()
			if len(got) != 2 {
				t.Fatalf("unexpected vocabulary dimension: %v", got)
			}
			for i, raw := range []float64{6, 10} {
				if math.Abs(float64(got[i])-10*math.Tanh(raw/10)) > 1e-5 {
					t.Fatalf("incorrect softcapped logit %d: %f", i, got[i])
				}
			}
		})
	})
}

func TestLoRAHeadChangesTopToken(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		const vocab, width = 2048, 256
		// Token 0 wins on the base head. The adapter lifts token 1 above it.
		weight := mlx.Concatenate([]*mlx.Array{
			mlx.BroadcastTo(mlx.FromValue(float32(1)).AsType(mlx.DTypeBFloat16), 1, width),
			mlx.Zeros(mlx.DTypeBFloat16, vocab-1, width),
		}, 0)
		base := newTwoStageTestModel(weight, 0)
		hidden := weight.Slice(mlx.Slice(0, 1), mlx.Slice()).Reshape(1, 1, width)
		head := &lora.Factors{
			AT: hidden.AsType(mlx.DTypeFloat32).Reshape(width, 1),
			BT: mlx.Concatenate([]*mlx.Array{
				mlx.Zeros(mlx.DTypeFloat32, 1, 1),
				mlx.FromValue(float32(1)).Reshape(1, 1), mlx.Zeros(mlx.DTypeFloat32, 1, vocab-2),
			}, 1),
			Scale: 2,
		}
		view := base.WithAdapter(map[string]*lora.Factors{"language_model.lm_head": head}).(*targetModel)
		for _, step := range []struct {
			model *targetModel
			want  int
		}{{base, 0}, {view, 1}, {base, 0}} {
			logits := step.model.UnembedTopK(hidden, 1)
			if logits == nil {
				logits = step.model.Unembed(hidden)
			}
			if got := topKIDs(logits.Floats(), 1)[0]; got != step.want {
				t.Fatalf("top token = %d, want %d", got, step.want)
			}
		}
	})
}
