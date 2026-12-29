package qwen4_exp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
)

// testExpertWidths are the expert widths the fused kernels serve: the
// 35b-a3b models' and the larger Qwen 3.5 models'.
var testExpertWidths = []int{testWidth, 1024}

// The fused gate/up product with its SwiGLU matches the graph's GatherQMM,
// split and SwiGLU within bf16 rounding, at the models' expert shapes.
func TestMoEGateUpSwiGLUMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(7, 11))
		for _, width := range testExpertWidths {
			gateUp := randomExpertBank(random, testKernelExperts, 2*width, testHidden)
			for _, rows := range []int{1, 12} {
				x, ids, _ := expertInputs(random, rows, testKernelExperts)
				got := qwen3_5.MoEGateUpSwiGLU(x, gateUp.Weight, gateUp.Scales, gateUp.GlobalScale, ids, testTopK)
				if got == nil {
					t.Fatalf("width %d rows %d: kernel declined a supported shape", width, rows)
				}
				gateUpOut := gateUp.Forward(x, ids, false)
				mid := gateUpOut.Dim(-1) / 2
				want := mlx.SwiGLU(gateUpOut.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, mid)),
					gateUpOut.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(mid, mlx.End)))
				requireBF16Close(t, fmt.Sprintf("gate/up width %d", width), got, want)
			}
		}
	})
}

// The fused down product with its weighted route sum and gated shared expert
// matches the graph's GatherQMM and fp32 combine within bf16 rounding, with
// and without a shared expert, so a routed error cannot hide behind it.
func TestMoEDownCombineMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(13, 17))
		for _, width := range testExpertWidths {
			gateUp := randomExpertBank(random, testKernelExperts, 2*width, testHidden)
			down := randomExpertBank(random, testKernelExperts, testHidden, width)
			for _, routedOnly := range []bool{false, true} {
				for _, rows := range []int{1, 12} {
					x, ids, weights := expertInputs(random, rows, testKernelExperts)
					hidden := qwen3_5.MoEGateUpSwiGLU(x, gateUp.Weight, gateUp.Scales, gateUp.GlobalScale, ids, testTopK)
					// The bank's GatherQMM pairs x's rows with the indices' rows, so
					// the graph reference needs the [rows, topK, 1, mid] view.
					hidden = hidden.Reshape(rows, testTopK, 1, width)
					// The activation row stands in for the shared expert's output.
					shared, gate := x.Reshape(rows, testHidden), weights.Slice(mlx.Slice(), mlx.Slice(0, 1)).Reshape(rows, 1)
					if routedOnly {
						shared = mlx.Zeros(mlx.DTypeBFloat16, rows, testHidden)
					}
					got := qwen3_5.MoEDownCombine(hidden.Reshape(rows*testTopK, width), down.Weight, down.Scales, down.GlobalScale,
						ids, weights, shared, gate, testTopK)
					if got == nil {
						t.Fatalf("width %d rows %d: kernel declined a supported shape", width, rows)
					}
					// The graph's down product in FP32, so the reference rounds only
					// once, as the kernel does.
					f32 := func(a *mlx.Array) *mlx.Array { return a.AsType(mlx.DTypeFloat32) }
					perRoute := down.Forward(f32(hidden), ids, false).Reshape(rows, testTopK, testHidden)
					want := mlx.Add(
						mlx.Sum(mlx.Mul(perRoute, mlx.ExpandDims(f32(weights), -1)), 1, false),
						mlx.Mul(f32(shared), mlx.Sigmoid(f32(gate))))
					requireBF16Close(t, fmt.Sprintf("down/combine width %d routed-only %v", width, routedOnly), got, want)
				}
			}
		}
	})
}

// The fused kernels decode E4M3 block scales as the graph's GatherQMM does at
// every special code, each with its negative twin: zero, the subnormal and
// normal edges and the largest finite scale match, and NaN gives NaN.
func TestMoEKernelsEdgeScaleCodes(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(19, 23))
		// withScale gives every block the code or its negative twin, and divides
		// the global scales by the code's magnitude so outputs stay O(1): mixing
		// magnitudes in one row would make the sums cancel past bf16 rounding.
		withScale := func(bank *expertProjection, code uint8) *expertProjection {
			blocks := make([]uint8, bank.Scales.Size())
			for i := range blocks {
				blocks[i] = code | uint8(random.IntN(2))<<7
			}
			magnitude := 1.0
			if exponent, mantissa := int(code>>3&15), float64(code&7); exponent == 0 && mantissa != 0 {
				magnitude = mantissa / 512
			} else if exponent != 0 && code&0x7f != 0x7f {
				magnitude = (1 + mantissa/8) * math.Exp2(float64(exponent-7))
			}
			mlx.Eval(bank.GlobalScale)
			globals := bank.GlobalScale.Floats()
			for i := range globals {
				globals[i] /= float32(magnitude)
			}
			edge := *bank
			edge.Scales = mlx.FromValues(blocks, bank.Scales.Dims()...)
			edge.GlobalScale = mlx.FromValues(globals, len(globals))
			return &edge
		}
		requireAllNaN := func(label string, a *mlx.Array) {
			a = a.AsType(mlx.DTypeFloat32)
			mlx.Eval(a)
			for i, v := range a.Floats() {
				if !math.IsNaN(float64(v)) {
					t.Fatalf("%s: value %d = %v, want NaN", label, i, v)
				}
			}
		}
		const rows = 4
		clean := randomExpertBank(random, testKernelExperts, 2*testWidth, testHidden)
		for _, c := range []struct {
			name string
			code uint8
			nan  bool
		}{
			{"zero", 0x00, false},
			{"smallest subnormal", 0x01, false},
			{"largest subnormal", 0x07, false},
			{"smallest normal", 0x08, false},
			{"largest finite", 0x7e, false},
			{"nan", 0x7f, true},
		} {
			x, ids, weights := expertInputs(random, rows, testKernelExperts)

			gateUp := withScale(randomExpertBank(random, testKernelExperts, 2*testWidth, testHidden), c.code)
			got := qwen3_5.MoEGateUpSwiGLU(x, gateUp.Weight, gateUp.Scales, gateUp.GlobalScale, ids, testTopK)
			if got == nil {
				t.Fatalf("%s: gate/up kernel declined", c.name)
			}
			gateUpOut := gateUp.Forward(x, ids, false)
			mid := gateUpOut.Dim(-1) / 2
			want := mlx.SwiGLU(gateUpOut.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, mid)),
				gateUpOut.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(mid, mlx.End)))
			if c.nan {
				requireAllNaN(c.name+" gate/up graph", want)
				requireAllNaN(c.name+" gate/up kernel", got)
			} else {
				requireBF16Close(t, c.name+" gate/up", got, want)
			}

			// The down kernel reads finite activations from the clean bank.
			hidden := qwen3_5.MoEGateUpSwiGLU(x, clean.Weight, clean.Scales, clean.GlobalScale, ids, testTopK).Reshape(rows, testTopK, 1, testWidth)
			down := withScale(randomExpertBank(random, testKernelExperts, testHidden, testWidth), c.code)
			shared, gate := mlx.Zeros(mlx.DTypeBFloat16, rows, testHidden), weights.Slice(mlx.Slice(), mlx.Slice(0, 1)).Reshape(rows, 1)
			gotDown := qwen3_5.MoEDownCombine(hidden.Reshape(rows*testTopK, testWidth), down.Weight, down.Scales, down.GlobalScale,
				ids, weights, shared, gate, testTopK)
			if gotDown == nil {
				t.Fatalf("%s: down kernel declined", c.name)
			}
			f32 := func(a *mlx.Array) *mlx.Array { return a.AsType(mlx.DTypeFloat32) }
			perRoute := down.Forward(f32(hidden), ids, false).Reshape(rows, testTopK, testHidden)
			wantDown := mlx.Sum(mlx.Mul(perRoute, mlx.ExpandDims(f32(weights), -1)), 1, false)
			if c.nan {
				requireAllNaN(c.name+" down graph", wantDown)
				requireAllNaN(c.name+" down kernel", gotDown)
			} else {
				requireBF16Close(t, c.name+" down", gotDown, wantDown)
			}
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
