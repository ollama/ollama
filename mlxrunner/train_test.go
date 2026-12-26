package mlxrunner

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type trainingTestModel struct{ model.Model }

func (trainingTestModel) Forward(b *batch.Batch, _ []cache.Layer) (*mlx.Array, *mlx.Array) {
	// The first two positions predict prompt tokens. The third predicts
	// answer token 1, and the fourth predicts end-of-turn token 0.
	return mlx.FromValues([]float32{90, 0, 0, 90, 0, 4, 4, 0}, 1, 4, 2), nil
}

func (trainingTestModel) Unembed(h *mlx.Array) *mlx.Array { return h }

func TestTrainingRow(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		row := trainingRow{input: []int32{0, 0, 0, 1}, target: []int32{1, 0}}
		logits := row.logits(trainingTestModel{})
		loss := row.loss(logits)
		mlx.Eval(logits, loss)
		if !slices.Equal(logits.Floats(), []float32{0, 4, 4, 0}) {
			t.Fatalf("wrong answer positions: %v", logits.Floats())
		}
		if math.Abs(float64(loss.Float())-math.Log1p(math.Exp(-4))) > 1e-5 {
			t.Fatalf("unexpected loss %g", loss.Float())
		}
	})
}

func TestTrainingOutputRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		p := trainingProjection{model: &outputStudent{}, in: 3, out: 4}
		row := trainingRow{target: []int32{3, 1, 3}}
		opt := p.optimizer(rand.New(rand.NewPCG(1, 2)), []trainingRow{row})
		defer opt.scope.Close()
		if !slices.Equal(opt.rows.Ints(), []int32{1, 3}) {
			t.Fatal(opt.rows.Ints())
		}
		linear := nn.NewLinear(mlx.Zeros(mlx.DTypeBFloat16, 4, 3), nil)
		x := mlx.FromValues([]float32{1, 0, 2, 0, 2, 1, 1, 2, 0}, 3, 3)
		for range 4 {
			opt.step(func(params ...*mlx.Array) *mlx.Array {
				l := loraLinear{linear, params[0], params[1], opt.rows}
				return row.loss(l.Forward(x))
			})
		}
		merged, err := opt.merge(linear)
		if err != nil {
			t.Fatal(err)
		}
		l := loraLinear{linear, opt.params[0], opt.params[1], opt.rows}
		want := l.Forward(x).Floats()
		got := merged.Forward(x).AsType(mlx.DTypeFloat32).Floats()
		for i, v := range got {
			if i%2 == 0 && v != 0 || i%2 == 1 && v == 0 || !(math.Abs(float64(v-want[i])) < 0.001) {
				t.Fatalf("sparse merge %v, adapter %v", got, want)
			}
		}
	})
}

func TestLoRAFitAndMerge(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		initial := mlx.LiveArrays()
		mlx.Scoped(func() {
			opt := newLoRA(rand.New(rand.NewPCG(1, 2)), 3, 2)
			defer opt.scope.Close()
			weight := mlx.FromValues([]float32{1, 0, 0, 0, 1, 0}, 2, 3)
			x := mlx.FromValues([]float32{1, 2, -1}, 1, 3)
			linear := nn.NewLinear(weight, nil)
			apply := func(params ...*mlx.Array) *mlx.Array {
				l := loraLinear{linear, params[0], params[1], nil}
				return l.Forward(x)
			}
			row := trainingRow{target: []int32{0}}
			objective := func(params ...*mlx.Array) *mlx.Array {
				return row.loss(apply(params...))
			}
			if got := apply(opt.params...).Floats(); !slices.Equal(got, []float32{1, 2}) {
				t.Fatalf("LoRA changed initial output: %v", got)
			}
			before := opt.step(objective)
			live := mlx.LiveArrays()
			for range 30 {
				opt.step(objective)
			}
			after := opt.step(objective)
			if !(after < before) || mlx.LiveArrays() != live {
				t.Fatalf("loss %g -> %g, live arrays %d -> %d", before, after, live, mlx.LiveArrays())
			}
			merged, err := opt.merge(linear)
			if err != nil {
				t.Fatal(err)
			}
			if merged.Weight.DType() != mlx.DTypeBFloat16 {
				t.Fatal("expected BF16 merged weight")
			}
			got := merged.Forward(x).AsType(mlx.DTypeFloat32).Floats()
			want := apply(opt.params...).Floats()
			for i := range want {
				// The fused output uses BF16 weights. Allow one BF16 step at
				// unit scale for each term of the dot product.
				if diff := math.Abs(float64(got[i] - want[i])); math.IsNaN(diff) || diff > 3.0/128 {
					t.Fatalf("merged %v, adapter %v", got, want)
				}
			}
			if !slices.Equal(weight.Floats(), []float32{1, 0, 0, 0, 1, 0}) {
				t.Fatal("base weights changed")
			}
		})
		if mlx.LiveArrays() != initial {
			t.Fatalf("leaked %d arrays", mlx.LiveArrays()-initial)
		}
	})
}
