package qwen4_exp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// sortedRoutes returns random activations [routes, 1, 1, width] and ascending
// int32 expert ids [routes, 1] that end on expert limit-1.
func sortedRoutes(random *rand.Rand, routes, width, limit int, dtype mlx.DType) (x, indices *mlx.Array) {
	values := make([]float32, routes*width)
	for i := range values {
		values[i] = float32(random.NormFloat64())
	}
	ids := make([]int32, routes)
	for i := range ids {
		ids[i] = int32(random.IntN(limit))
	}
	ids[0] = int32(limit - 1)
	slices.Sort(ids)
	return mlx.FromValues(values, routes, width).AsType(dtype).Reshape(routes, 1, 1, width), mlx.FromValues(ids, routes, 1)
}

// TestExpertProjectionSortedMatchesPerRoute checks sorted products against
// the per-route kernel's below, across and above the padded range.
func TestExpertProjectionSortedMatchesPerRoute(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Skip("NVFP4 fixture requires GPU")
		}
		const experts, outputs = 64, 128
		random := rand.New(rand.NewPCG(19, 23))
		bank := randomExpertBank(random, experts, outputs, testHidden)
		threshold := sortedKernelThreshold(experts)
		for _, routes := range []int{1, 40, threshold / 2, threshold - 1, threshold, threshold + 44} {
			for _, limit := range []int{experts - 8, experts} {
				for _, unsigned := range []bool{false, true} {
					x, indices := sortedRoutes(random, routes, testHidden, limit, mlx.DTypeBFloat16)
					if unsigned {
						indices = indices.AsType(mlx.DTypeUint32)
					}
					label := fmt.Sprintf("routes %d of %d experts, uint32 %v", routes, limit, unsigned)
					got := bank.Forward(x, indices, true)
					want := bank.Forward(x, indices, false)
					if !slices.Equal(got.Dims(), []int{routes, 1, 1, outputs}) {
						t.Fatalf("%s: sorted output shape %v, want [%d 1 1 %d]", label, got.Dims(), routes, outputs)
					}
					requireBF16Close(t, label, got, want)
				}
			}
		}
	})
}

// TestExpertProjectionSortedPaddingKeepsNaN checks that an expert with E4M3
// NaN scales yields NaN only on its own routes when the padding repeats it.
func TestExpertProjectionSortedPaddingKeepsNaN(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() || !mlx.GPUIsAvailable() {
			t.Skip("Metal GPU unavailable")
		}
		const experts, outputs, routes = 64, 128, 200
		random := rand.New(rand.NewPCG(43, 47))
		for _, last := range []int{40, experts - 1} {
			bank := randomExpertBank(random, experts, outputs, testHidden)
			mlx.Eval(bank.Scales)
			dims := bank.Scales.Dims()
			blocks, perExpert := make([]uint8, bank.Scales.Size()), dims[1]*dims[2]
			for i := range blocks {
				blocks[i] = uint8(56 + random.IntN(16))
				if i/perExpert == last {
					blocks[i] = 0x7f | uint8(random.IntN(2))<<7
				}
			}
			bank.Scales = mlx.FromValues(blocks, dims...)

			x, indices := sortedRoutes(random, routes, testHidden, last+1, mlx.DTypeBFloat16)
			got, want := bf16Floats(t, "nan expert", mlx.Contiguous(bank.Forward(x, indices, true), false),
				mlx.Contiguous(bank.Forward(x, indices, false), false))
			mlx.Eval(indices)
			nans := 0
			for i, id := range indices.Ints() {
				for j := i * outputs; j < (i+1)*outputs; j++ {
					g, w := float64(got[j]), float64(want[j])
					switch {
					case int(id) == last:
						if !math.IsNaN(g) || !math.IsNaN(w) {
							t.Fatalf("NaN expert %d route %d: value %d = %v, per-route %v, want NaN", last, i, j-i*outputs, g, w)
						}
						nans++
					case !(math.Abs(g-w) <= math.Abs(w)/64+2e-3):
						t.Fatalf("NaN expert %d: route %d of expert %d value %d = %v, want %v", last, i, id, j-i*outputs, g, w)
					}
				}
			}
			if nans == 0 || nans == len(got) {
				t.Fatalf("NaN expert %d: %d of %d values are its own, want some but not all", last, nans, len(got))
			}
		}
	})
}

// TestSortedKernelThreshold checks that MLX switches kernels where
// sortedKernelThreshold says and that padded batches reach the sorted kernel.
// FP32 products tell the kernels apart: they differ between kernels and
// repeat within one.
func TestSortedKernelThreshold(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() || !mlx.GPUIsAvailable() {
			t.Skip("Metal GPU unavailable")
		}
		const outputs, width = 64, 256
		random := rand.New(rand.NewPCG(29, 31))
		differing := func(a, b *mlx.Array) (n int) {
			mlx.Eval(a, b)
			av, bv := a.Floats(), b.Floats()
			if len(av) != len(bv) {
				t.Fatalf("product sizes %d and %d differ", len(av), len(bv))
			}
			for i := range av {
				if av[i] != bv[i] {
					n++
				}
			}
			return n
		}
		for _, experts := range []int{2, 64} {
			bank := randomExpertBank(random, experts, outputs, width)
			threshold := sortedKernelThreshold(experts)
			gather := func(x, indices *mlx.Array, sorted bool) *mlx.Array {
				return mlx.Contiguous(mlx.GatherQMM(x, bank.Weight, bank.Scales, nil, nil, indices, true,
					bank.GroupSize, bank.Bits, bank.Mode, bank.GlobalScale, sorted), false)
			}

			x, indices := sortedRoutes(random, threshold-1, width, experts, mlx.DTypeFloat32)
			perRoute := gather(x, indices, false)
			if n := differing(gather(x, indices, true), perRoute); n != 0 {
				t.Errorf("experts %d: MLX ran its sorted kernel on %d routes, under the %d expected; lower sortedKernelMinRoutes or sortedKernelRoutes to MLX's bounds",
					experts, threshold-1, threshold)
			}
			if n := differing(mlx.Contiguous(bank.Forward(x, indices, true), false), perRoute); n == 0 {
				t.Errorf("experts %d: padding %d routes did not reach MLX's sorted kernel", experts, threshold-1)
			}

			// Padding starts at half the threshold.
			x, indices = sortedRoutes(random, threshold/2, width, experts, mlx.DTypeFloat32)
			if n := differing(mlx.Contiguous(bank.Forward(x, indices, true), false), gather(x, indices, false)); n == 0 {
				t.Errorf("experts %d: padding %d routes did not reach MLX's sorted kernel", experts, threshold/2)
			}
			x, indices = sortedRoutes(random, threshold/2-1, width, experts, mlx.DTypeFloat32)
			if n := differing(mlx.Contiguous(bank.Forward(x, indices, true), false), gather(x, indices, false)); n != 0 {
				t.Errorf("experts %d: %d routes, under half the threshold, left the per-route kernel", experts, threshold/2-1)
			}

			x, indices = sortedRoutes(random, threshold, width, experts, mlx.DTypeFloat32)
			if n := differing(gather(x, indices, true), gather(x, indices, false)); n == 0 {
				t.Errorf("experts %d: MLX kept %d routes on its per-route kernel; raise sortedKernelMinRoutes or sortedKernelRoutes to MLX's bounds",
					experts, threshold)
			}
		}
	})
}

// TestSparseMoEMatchesPerRoute compares the short fallback and sorted
// forwards in and past the padded band with the per-route graph.
func TestSparseMoEMatchesPerRoute(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() || !mlx.GPUIsAvailable() {
			t.Skip("Metal GPU unavailable")
		}
		const experts, hidden, width = 256, 512, 128
		random := rand.New(rand.NewPCG(37, 41))
		normal := func(scale float64, dims ...int) *mlx.Array {
			size := 1
			for _, d := range dims {
				size *= d
			}
			values := make([]float32, size)
			for i := range values {
				values[i] = float32(scale * random.NormFloat64())
			}
			return mlx.FromValues(values, dims...).AsType(mlx.DTypeBFloat16)
		}
		linear := func(out, in int) nn.LinearLayer {
			return nn.NewLinear(normal(1/math.Sqrt(float64(in)), out, in), nil)
		}
		m := &sparseMoE{
			Gate:       linear(experts, hidden),
			GateUp:     randomExpertBank(random, experts, 2*width, hidden),
			Down:       randomExpertBank(random, experts, hidden, width),
			SharedGate: linear(1, hidden),
			Shared:     &denseMLP{GateProj: linear(width, hidden), UpProj: linear(width, hidden), DownProj: linear(hidden, width)},
		}
		sharedGate := &countingLinear{LinearLayer: m.SharedGate}
		m.SharedGate = sharedGate
		// Routed outputs as large as the shared expert's, so a routed error
		// cannot hide behind it.
		m.Down.GlobalScale = mlx.MulScalar(m.Down.GlobalScale, 16)
		cfg := &Config{HiddenSize: hidden, NumExperts: experts, NumExpertsPerTok: testTopK}
		f32 := func(a *mlx.Array) *mlx.Array { return a.AsType(mlx.DTypeFloat32) }
		threshold := sortedKernelThreshold(experts) / testTopK
		for _, rows := range []int{64, 100, threshold - 1, threshold, threshold + 5, 1, 63} {
			x := normal(1, 1, rows, hidden)
			// The 128-wide bank forces a short forward to fall back after
			// constructing the shared expert for the fused combine.
			sharedGate.calls = 0
			got := m.Forward(x, cfg).Reshape(rows, hidden)
			if sharedGate.calls != 1 {
				t.Errorf("rows %d built %d shared gates, want 1", rows, sharedGate.calls)
			}

			indices, scores := qwen3_5.RouteSoftmaxTopK(m.Gate.Forward(x), testTopK)
			if indices == nil {
				t.Fatalf("rows %d: router declined", rows)
			}
			gateUp := m.GateUp.Forward(x.Reshape(rows, 1, 1, hidden), indices, false)
			routed := mlx.SwiGLU(gateUp.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, width)),
				gateUp.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(width, mlx.End)))
			down := m.Down.Forward(routed, indices, false).Reshape(rows, testTopK, hidden)
			want := mlx.Add(
				mlx.Sum(mlx.Mul(f32(down), mlx.ExpandDims(f32(scores), -1)), 1, false),
				mlx.Mul(f32(m.Shared.Forward(x)).Reshape(rows, hidden), mlx.Sigmoid(f32(m.SharedGate.Forward(x)).Reshape(rows, 1))))
			requireBF16Close(t, fmt.Sprintf("rows %d", rows), got, want)
		}
	})
}
