package mlx

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

const (
	srnStreams = 4
	srnWidth   = 2048
)

func srnInputs(t testing.TB, rows int, dtype DType) (x, weight *Array) {
	return srnInputsBatch(t, 1, rows, dtype)
}

// srnInputsBatch builds the serving shape: batch rows of length tokens, each
// token holding the four streams of the model's width.
func srnInputsBatch(t testing.TB, batch, length int, dtype DType) (x, weight *Array) {
	if t != nil {
		t.Helper()
	}
	wvals := make([]float32, srnStreams*srnWidth)
	for i := range wvals {
		wvals[i] = 0.5 + float32(i%13)*0.05
	}
	xvals := make([]float32, batch*length*srnStreams*srnWidth)
	for i := range xvals {
		xvals[i] = float32(math.Sin(float64(i)*0.37)) * 2
	}
	weight = FromValues(wvals, srnStreams, srnWidth)
	x = FromValues(xvals, batch, length, srnStreams, srnWidth).AsType(dtype)
	return x, weight
}

// srnGraph is the chain StreamRMSNorm fuses.
func srnGraph(x, weight *Array, eps float32) *Array {
	dtype := x.DType()
	values := x.AsType(DTypeFloat32)
	mean := Mean(Mul(values, values), -1, true)
	inv := Div(NewScalarArray(float32(1)), Add(mean, NewScalarArray(eps)).Sqrt())
	return Mul(Mul(values, inv), weight).AsType(dtype)
}

// srnOnGPU runs fn on the MLX thread, where a stream and a device exist, and
// skips the test on a host the fused kernel does not target.
func srnOnGPU(t *testing.T, fn func(*mlxthreadtest.T)) {
	t.Helper()
	withMLXThread(t, func(mt *mlxthreadtest.T) {
		if !streamRMSNormSupported() {
			mt.Skip("the fused kernel does not target this host")
		}
		fn(mt)
	})
}

// srnTolerance is one step of the output dtype relative to the tensor peak.
// Metal reproduces the graph chain bit for bit; CUDA sums in a different order,
// so its result may land one step away.
func srnTolerance(dtype DType) float64 {
	switch dtype {
	case DTypeBFloat16:
		return math.Ldexp(1, -7)
	case DTypeFloat16:
		return math.Ldexp(1, -10)
	default:
		return 1e-6
	}
}

// TestStreamRMSNormMatchesGraph requires the fused kernel to reproduce the
// graph chain, for the decode shape and multi-token forwards up to a batched
// prefill row.
func TestStreamRMSNormMatchesGraph(t *testing.T) {
	srnOnGPU(t, func(mt *mlxthreadtest.T) {
		for _, dtype := range []DType{DTypeBFloat16, DTypeFloat32} {
			for _, shape := range [][2]int{{1, 1}, {1, 5}, {1, 3}, {2, 1}, {2, 7}, {1, 64}, {2, 322}} {
				batch, length := shape[0], shape[1]
				x, weight := srnInputsBatch(t, batch, length, dtype)
				got := StreamRMSNorm(x, weight, 1e-6)
				if got == nil {
					mt.Fatalf("dtype=%v shape=%v: kernel returned nil", dtype, shape)
				}
				want := srnGraph(x, weight, 1e-6)
				if CUDAIsAvailable() {
					if err := requireRelative("stream rms norm", got, want, srnTolerance(dtype)); err != nil {
						mt.Fatalf("dtype=%v shape=%v: %v", dtype, shape, err)
					}
					continue
				}
				Eval(got, want)
				g := got.AsType(DTypeFloat32).Floats()
				w := want.AsType(DTypeFloat32).Floats()
				for i := range g {
					if g[i] != w[i] {
						mt.Fatalf("dtype=%v shape=%v: element %d = %v, graph %v", dtype, shape, i, g[i], w[i])
					}
				}
			}
		}
	})
}

// TestStreamRMSNormTakesFusedPath is the reachability gate: it fails if the
// selector stops accepting the shapes the model actually runs, which would
// silently leave decode on the graph chain.
func TestStreamRMSNormTakesFusedPath(t *testing.T) {
	srnOnGPU(t, func(mt *mlxthreadtest.T) {
		x, weight := srnInputs(t, 1, DTypeBFloat16)
		if StreamRMSNorm(x, weight, 1e-6) == nil {
			mt.Fatal("StreamRMSNorm = nil for the decode shape [1,1,4,2048]; the fused path is skipped")
		}
		// The model's norm weight comes from the checkpoint as bf16.
		if StreamRMSNorm(x, weight.AsType(DTypeBFloat16), 1e-6) == nil {
			mt.Fatal("StreamRMSNorm = nil for a bf16 weight; the fused path is skipped")
		}
		x, weight = srnInputs(t, 3, DTypeBFloat16)
		if StreamRMSNorm(x, weight, 1e-6) == nil {
			mt.Fatal("StreamRMSNorm = nil for a [1,3,4,2048] forward; the fused path is skipped")
		}
	})
}

// TestStreamRMSNormFallback covers the contract checks: anything unsupported
// must return nil so the caller keeps the graph, and the graph must still
// produce the same values for those cases.
func TestStreamRMSNormFallback(t *testing.T) {
	srnOnGPU(t, func(mt *mlxthreadtest.T) {
		_, weight := srnInputs(t, 1, DTypeBFloat16)
		x, _ := srnInputs(t, 1, DTypeBFloat16)
		cases := []struct {
			name string
			x    *Array
			w    *Array
			eps  float32
		}{
			{"nil_x", nil, weight, 1e-6},
			{"nil_weight", x, nil, 1e-6},
			{"fp16_input", x.AsType(DTypeFloat16), weight, 1e-6},
			{"weight_dtype", x, weight.AsType(DTypeFloat16), 1e-6},
			{"weight_rank", x, Zeros(DTypeFloat32, srnStreams*srnWidth), 1e-6},
			{"weight_shape", x, Zeros(DTypeFloat32, srnStreams, srnWidth/2), 1e-6},
			{"input_rank", x.Reshape(1, srnStreams*srnWidth), weight, 1e-6},
			{"stream_mismatch", x.Reshape(1, 1, srnStreams*2, srnWidth/2), weight, 1e-6},
		}
		for _, tc := range cases {
			if got := StreamRMSNorm(tc.x, tc.w, tc.eps); got != nil {
				mt.Errorf("%s selected the fused kernel", tc.name)
			}
		}
		// The graph still works on the same values.
		want := srnGraph(x, weight, 1e-6)
		Eval(want)
		for _, v := range want.AsType(DTypeFloat32).Floats() {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				mt.Fatal("graph fallback produced a non-finite value")
			}
		}
	})
}

func benchmarkStreamRMSNorm(b *testing.B, fn func(x, weight *Array) *Array) {
	thread := mlxTestThread(b)
	if err := thread.Do(b.Context(), func() error {
		x, weight := srnInputs(b, 1, DTypeBFloat16)
		// One Eval per batch amortises the stream sync, which otherwise
		// dominates a single 8 KB row.
		const batch = 100
		Scoped(func() { Eval(fn(x, weight)) })
		b.ResetTimer()
		for range b.N {
			Scoped(func() {
				outs := make([]*Array, batch)
				for i := range outs {
					outs[i] = fn(x, weight)
				}
				Eval(outs...)
			})
		}
		b.StopTimer()
		b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batch), "ns/op-amortised")
		return nil
	}); err != nil {
		b.Fatal(err)
	}
}

func BenchmarkStreamRMSNormGraph(b *testing.B) {
	benchmarkStreamRMSNorm(b, func(x, weight *Array) *Array { return srnGraph(x, weight, 1e-6) })
}

func BenchmarkStreamRMSNormKernel(b *testing.B) {
	benchmarkStreamRMSNorm(b, func(x, weight *Array) *Array { return StreamRMSNorm(x, weight, 1e-6) })
}
