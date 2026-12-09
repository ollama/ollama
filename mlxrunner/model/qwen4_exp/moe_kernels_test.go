package qwen4_exp

import (
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
)

// The fused gate/up product with its SwiGLU matches the graph's GatherQMM,
// split and SwiGLU within bf16 rounding, at the model's expert shapes.
func TestMoEGateUpSwiGLUMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(7, 11))
		gateUp := randomExpertBank(random, testKernelExperts, 2*testWidth, testHidden)
		for _, rows := range []int{1, 12} {
			x, ids, _ := expertInputs(random, rows, testKernelExperts)
			got := qwen3_5.MoEGateUpSwiGLU(x, gateUp.Weight, gateUp.Scales, gateUp.GlobalScale, ids, testTopK)
			if got == nil {
				t.Fatalf("rows %d: kernel declined a supported shape", rows)
			}
			gateUpOut := gateUp.Forward(x, ids, false)
			mid := gateUpOut.Dim(-1) / 2
			want := mlx.SwiGLU(gateUpOut.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, mid)),
				gateUpOut.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(mid, mlx.End)))
			requireBF16Close(t, "gate/up", got, want)
		}
	})
}

// The fused down product with its weighted route sum and gated shared expert
// matches the graph's GatherQMM and fp32 combine within bf16 rounding.
func TestMoEDownCombineMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(13, 17))
		gateUp := randomExpertBank(random, testKernelExperts, 2*testWidth, testHidden)
		down := randomExpertBank(random, testKernelExperts, testHidden, testWidth)
		for _, rows := range []int{1, 12} {
			x, ids, weights := expertInputs(random, rows, testKernelExperts)
			hidden := qwen3_5.MoEGateUpSwiGLU(x, gateUp.Weight, gateUp.Scales, gateUp.GlobalScale, ids, testTopK)
			// The bank's GatherQMM pairs x's rows with the indices' rows, so
			// the graph reference needs the [rows, topK, 1, mid] view.
			hidden = hidden.Reshape(rows, testTopK, 1, testWidth)
			// The activation row stands in for the shared expert's output.
			shared, gate := x.Reshape(rows, testHidden), weights.Slice(mlx.Slice(), mlx.Slice(0, 1)).Reshape(rows, 1)
			got := qwen3_5.MoEDownCombine(hidden.Reshape(rows*testTopK, testWidth), down.Weight, down.Scales, down.GlobalScale,
				ids, weights, shared, gate, testTopK)
			if got == nil {
				t.Fatalf("rows %d: kernel declined a supported shape", rows)
			}
			// The graph's down product in FP32, so the reference rounds only
			// once, as the kernel does.
			f32 := func(a *mlx.Array) *mlx.Array { return a.AsType(mlx.DTypeFloat32) }
			perRoute := down.Forward(f32(hidden), ids, false).Reshape(rows, testTopK, testHidden)
			want := mlx.Add(
				mlx.Sum(mlx.Mul(perRoute, mlx.ExpandDims(f32(weights), -1)), 1, false),
				mlx.Mul(f32(shared), mlx.Sigmoid(f32(gate))))
			requireBF16Close(t, "down/combine", got, want)
		}
	})
}

// TestMoEFusedExpertsDecline checks the fused pair's input predicates and the
// caller's switch: ids in a dtype the launches do not take, and the fp32
// route scores the stock router leaves when the gate weight is not BF16, must
// make the pair decline, while the router's own uint32 ids and BF16 scores
// keep the fused path.
func TestMoEFusedExpertsDecline(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(53, 11))
		m := &sparseMoE{
			GateUp: randomExpertBank(random, 2, 2*testWidth, testHidden),
			Down:   randomExpertBank(random, 2, testHidden, testWidth),
		}
		x, ids, scores := expertInputs(random, 1, 2)
		shared := x.Reshape(1, testHidden)
		gate := scores.Slice(mlx.Slice(), mlx.Slice(0, 1)).Reshape(1, 1)
		midValues := make([]float32, testTopK*testWidth)
		for i := range midValues {
			midValues[i] = float32(random.NormFloat64())
		}
		mid := mlx.FromValues(midValues, testTopK, testWidth).AsType(mlx.DTypeBFloat16)

		if out := m.fusedExperts(x, ids, scores, shared, gate, testTopK); out == nil {
			t.Fatal("fused pair declined the router's uint32 ids and BF16 scores")
		}
		narrow := ids.AsType(mlx.DTypeInt32)
		if got := qwen3_5.MoEGateUpSwiGLU(x, m.GateUp.Weight, m.GateUp.Scales, m.GateUp.GlobalScale, narrow, testTopK); got != nil {
			t.Fatal("gate/up kernel took int32 ids")
		}
		if got := qwen3_5.MoEDownCombine(mid, m.Down.Weight, m.Down.Scales, m.Down.GlobalScale, narrow, scores, shared, gate, testTopK); got != nil {
			t.Fatal("down kernel took int32 ids")
		}
		wide := scores.AsType(mlx.DTypeFloat32)
		if got := qwen3_5.MoEDownCombine(mid, m.Down.Weight, m.Down.Scales, m.Down.GlobalScale, ids, wide, shared, gate, testTopK); got != nil {
			t.Fatal("down kernel took the stock router's fp32 scores")
		}
		if out := m.fusedExperts(x, ids, wide, shared, gate, testTopK); out != nil {
			t.Fatal("fused pair took the stock router's fp32 scores")
		}
		odd := randomExpertBank(random, 2, 2*640, testHidden)
		if got := qwen3_5.MoEGateUpSwiGLU(x, odd.Weight, odd.Scales, odd.GlobalScale, ids, testTopK); got != nil {
			t.Fatal("gate/up kernel took an expert width the down kernel declines")
		}
	})
}
