package qwen4_exp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// requireBF16Match checks got against want within bf16 rounding, logging the
// fraction of outputs equal bit for bit: both arrive in BF16, where equal
// fp32 values are equal bits. It returns that fraction.
// requireBF16Identical requires got to equal want bit for bit.
func requireBF16Identical(t *mlxtest.T, label string, got, want *mlx.Array) {
	t.Helper()
	if same := logBF16Identical(t, label, got, want); same != 1 {
		t.Fatalf("%s: %.4f of outputs equal the graph's bit for bit, want all", label, same)
	}
}

func requireBF16Match(t *mlxtest.T, label string, got, want *mlx.Array) float64 {
	t.Helper()
	requireBF16Close(t, label, got, want)
	return logBF16Identical(t, label, got, want)
}

func TestHyperConnectionKernelsMatchGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const streams, hidden = 4, 2048
		cfg := &Config{HCCount: streams, HiddenSize: hidden, RMSNormEps: 1e-6}
		bf := func(v []float32, shape ...int) *mlx.Array {
			return mlx.FromValues(v, shape...).AsType(mlx.DTypeBFloat16)
		}
		f32 := func(a *mlx.Array) *mlx.Array { return a.AsType(mlx.DTypeFloat32) }
		count := mlx.NewScalarArray(float32(streams))
		// 33 rows is past the fused up+mix, where hcMix runs.
		for _, rows := range []int{1, 8, 33} {
			normed := bf(combinePattern(rows*streams*hidden, 37, 0.03), rows, streams*hidden)
			mix := bf(combinePattern(rows*streams*hidden, 53, 0.05), rows, streams*hidden)
			want := hyperConnectionMix(normed.Reshape(1, rows, streams, hidden), mix.Reshape(1, rows, streams, hidden), count.AsType(mlx.DTypeBFloat16))
			mixed := hcMix(normed, mix, streams, hidden)
			if mixed == nil {
				t.Fatal("mix declined a supported shape")
			}
			requireBF16Identical(t, "mix", mixed, want.Reshape(rows, hidden))

			residual := bf(combinePattern(rows*streams*hidden, 29, 0.04), rows, streams*hidden)
			branch := bf(combinePattern(rows*hidden, 19, 0.02), rows, hidden)
			// Packed rows: 6 down columns, then the 4 inject logits.
			const width, offset = 10, 6
			packed := bf(combinePattern(rows*width, 7, 0.3), rows, width)
			logits := packed.Slice(mlx.Slice(), mlx.Slice(offset, width))
			wantInject := hyperConnectionInject(f32(residual).Reshape(rows, streams, hidden), f32(branch).Reshape(rows, hidden), f32(logits), count)[0]
			got := hcInject(residual, branch, packed, streams, hidden, width, offset)
			if got == nil {
				t.Fatal("inject declined a supported shape")
			}
			requireBF16Close(t, "inject", got, wantInject)

			weight := bf(combinePattern(streams*hidden, 13, 0.01), streams, hidden)
			norm := &streamRMSNorm{Weight: mlx.AddScalar(weight, 1), Eps: cfg.RMSNormEps}
			out, normedOut := hcInjectNorm(residual, branch, packed, streams, hidden, width, offset, norm.Weight, cfg.RMSNormEps)
			if out == nil {
				t.Fatal("inject+norm declined a supported shape")
			}
			requireBF16Close(t, "inject+norm residual", out, wantInject)
			wantNorm := streamRMSNormFn(f32(out).Reshape(rows, streams, hidden), f32(norm.Weight), mlx.NewScalarArray(cfg.RMSNormEps))[0]
			requireBF16Close(t, "inject+norm normed", normedOut, wantNorm)
		}
	})
}

// logBF16Identical reports how many elements of got match want bit for bit in
// bf16. The fused kernels match the graph's roundings step by step, so a high
// fraction is expected; the assertion is the rounding tolerance in
// requireBF16Close. It returns the matching fraction.
func logBF16Identical(t *mlxtest.T, label string, got, want *mlx.Array) float64 {
	t.Helper()
	gv, wv := bf16Floats(t, label, got, want)
	same := 0
	for i := range wv {
		if gv[i] == wv[i] {
			same++
		}
	}
	fraction := float64(same) / float64(len(wv))
	t.Logf("%s: %d/%d bit-identical (%.1f%%)", label, same, len(wv), 100*fraction)
	return fraction
}

// requireMixClose checks a fused stream mix against the graph path. Both sum
// the same bit-identical bf16 products, but in different orders, so the bound
// is a few roundings of the largest partial sum — bounded by the normed
// magnitude — rather than of the often heavily cancelled result. normed holds
// the streams the mix gated, [rows, streams, hidden].
func requireMixClose(t *mlxtest.T, label string, got, want, normed *mlx.Array) {
	t.Helper()
	gv, wv := bf16Floats(t, label, got, want)
	n := normed.AsType(mlx.DTypeFloat32)
	mlx.Eval(n)
	nv := n.Floats()
	if len(nv)%len(wv) != 0 {
		t.Fatalf("%s lengths %d, %d, %d", label, len(gv), len(wv), len(nv))
	}
	streams := len(nv) / len(wv)
	hidden := normed.Dim(2)
	for i := range wv {
		maxTerm := float32(0)
		for s := range streams {
			maxTerm = max(maxTerm, abs32(nv[(i/hidden*streams+s)*hidden+i%hidden]))
		}
		if d := math.Abs(float64(gv[i] - wv[i])); !(d <= float64(maxTerm)/64+2e-3) {
			t.Fatalf("%s[%d] = %v, want %v", label, i, gv[i], wv[i])
		}
	}
}

func abs32(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}

// requireInjectClose checks hcInject's output against the graph inject. The
// kernel rounds the residual plus weighted branch once, the graph after every
// step, so the bound scales with the summed terms rather than the result.
// residual is [rows, streams, hidden] flat, branch [rows, hidden] flat.
func requireInjectClose(t *mlxtest.T, label string, got, want, residual, branch *mlx.Array, hidden int) {
	t.Helper()
	gv, wv := bf16Floats(t, label, got, want)
	r := residual.AsType(mlx.DTypeFloat32)
	b := branch.AsType(mlx.DTypeFloat32)
	mlx.Eval(r, b)
	rv, bv := r.Floats(), b.Floats()
	if len(rv) != len(gv) || len(rv)%len(bv) != 0 {
		t.Fatalf("%s lengths %d, %d, %d, %d", label, len(gv), len(wv), len(rv), len(bv))
	}
	streams := len(rv) / len(bv)
	for i := range wv {
		row, j := i/(streams*hidden), i%hidden
		terms := abs32(rv[i]) + 2*abs32(bv[row*hidden+j])
		if d := math.Abs(float64(gv[i] - wv[i])); !(d <= float64(terms)/64+2e-3) {
			t.Fatalf("%s[%d] = %v, want %v", label, i, gv[i], wv[i])
		}
	}
}

// The up projection with the stream mix folded into its epilogue matches the
// graph path bit for bit — the same projection through mxfp8Project, then the
// compiled sigmoid, product, sum and divide — at the model's real dimensions
// across verify row counts.
func TestHCUpMixMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const streams, hidden, inputs = 4, 2048, 256
		random := rand.New(rand.NewPCG(17, 23))
		w := randomMXFP8(random, streams*hidden, inputs)
		count := mlx.NewScalarArray(float32(streams)).AsType(mlx.DTypeBFloat16)
		for _, rows := range []int{1, 4, 8, 16, 24, 32} {
			xv := make([]float32, rows*inputs)
			nv := make([]float32, rows*streams*hidden)
			for i := range xv {
				xv[i] = float32(random.NormFloat64())
			}
			for i := range nv {
				nv[i] = float32(random.NormFloat64())
			}
			x := mlx.FromValues(xv, rows, inputs).AsType(mlx.DTypeBFloat16)
			normed := mlx.FromValues(nv, rows, streams, hidden).AsType(mlx.DTypeBFloat16)
			mix := mxfp8Project(w.linear(), x)
			want := hyperConnectionMix(normed.Reshape(1, rows, streams, hidden), mix.Reshape(1, rows, streams, hidden), count)
			got := hcUpMix(w.linear(), x, normed.Reshape(rows, streams*hidden), streams, hidden, float32(streams))
			if got == nil {
				t.Fatalf("rows %d: fused up+mix declined a supported shape", rows)
			}
			label := fmt.Sprintf("up mix rows %d", rows)
			requireBF16Identical(t, label, got, want)
		}
	})
}

// PrepareNormed's fused path matches the graph path at the model's real
// dimensions, including the packed inject logits Inject reads from the fused
// down projection's raw output. The row count past the kernels' reach exercises
// the graph path itself.
func TestHyperConnectionPrepareFusedMatchesGraph(t *testing.T) {
	mlxtest.SkipHeavy(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		mlx.EnableCompile()
		defer mlx.DisableCompile()
		const streams, hidden, lowRank = 4, 2048, 256
		cfg := &Config{HCCount: streams, HiddenSize: hidden, RMSNormEps: 1e-6}
		random := rand.New(rand.NewPCG(29, 31))
		down := randomMXFP8(random, lowRank, streams*hidden)
		inject := randomMXFP8(random, streams, streams*hidden)
		up := randomMXFP8(random, streams*hidden, lowRank)
		weight := make([]float32, streams*hidden)
		for i := range weight {
			weight[i] = float32(random.NormFloat64()) * 0.1
		}
		h := &hyperConnection{
			Norm:        &streamRMSNorm{Weight: mlx.AddScalar(mlx.FromValues(weight, streams, hidden), 1), Eps: cfg.RMSNormEps},
			InputMixUp:  up.linear(),
			PackedInput: packHyperConnectionInput(down.linear(), inject.linear()),
			MixDownDim:  lowRank,
			Count:       mlx.NewScalarArray(float32(streams)).AsType(mlx.DTypeBFloat16),
		}
		if h.PackedInput == nil {
			t.Fatal("packing declined mxfp8 linears")
		}
		for _, rows := range []int{1, 4, 8, 16, 20, 24, 32} {
			values := make([]float32, rows*streams*hidden)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			residual := mlx.FromValues(values, 1, rows, streams*hidden).AsType(mlx.DTypeBFloat16)
			branch, state := h.Prepare(residual, cfg)
			injected := h.Inject(state, branch, cfg)

			// The graph path the fused epilogues fold: the projections through
			// mxfp8Project and the compiled silu, mix and inject.
			normed := h.Norm.Forward(residual, cfg.RMSNormEps)
			packed := mxfp8Project(h.PackedInput, normed)
			silu := hyperConnectionSiLU(packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, lowRank)), h.Count)
			mix := mxfp8Project(h.InputMixUp, silu)
			wantBranch := hyperConnectionMix(
				normed.Reshape(1, rows, streams, hidden),
				mix.Reshape(1, rows, streams, hidden),
				h.Count)
			wantInject := hyperConnectionInject(
				residual.Reshape(1, rows, streams, hidden),
				branch.Reshape(1, rows, hidden),
				packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(lowRank, mlx.End)).Reshape(1, rows, streams),
				h.Count)[0]
			label := fmt.Sprintf("rows %d", rows)
			requireMixClose(t, "prepare branch "+label, branch, wantBranch, normed.Reshape(rows, streams, hidden))
			logBF16Identical(t, "prepare branch "+label, branch, wantBranch)
			requireInjectClose(t, "inject "+label, injected, wantInject, residual, branch, hidden)
			logBF16Identical(t, "inject "+label, injected, wantInject)
		}
	})
}

// TestHCKernelsDecline checks each connection kernel's shape predicate: the
// layout a launch cannot read must decline rather than read garbage.
func TestHCKernelsDecline(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(59, 13))
		const streams, hidden, lowRank = 4, 64, 32
		up := randomMXFP8(random, streams*hidden, lowRank)
		rows := func(n, width int) *mlx.Array {
			values := make([]float32, n*width)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			return mlx.FromValues(values, n, width).AsType(mlx.DTypeBFloat16)
		}
		for _, c := range []struct {
			name     string
			declined func() bool
		}{
			{"up mix past 32 rows", func() bool {
				return hcUpMix(up.linear(), rows(33, lowRank), rows(33, streams*hidden),
					streams, hidden, float32(streams)) == nil
			}},
			{"up mix past the SIMD group cap", func() bool {
				const wide = mxfp8MMAMaxSimdgroups + 1
				w := randomMXFP8(random, wide*hidden, lowRank)
				return hcUpMix(w.linear(), rows(1, lowRank), rows(1, wide*hidden), wide, hidden, wide) == nil
			}},
			{"mix size mismatch", func() bool {
				return hcMix(rows(1, streams*hidden), rows(2, streams*hidden), streams, hidden) == nil
			}},
			{"inject branch width", func() bool {
				return hcInject(rows(1, hidden), rows(1, 2*hidden), rows(1, 10),
					1, hidden, 10, 0) == nil
			}},
			{"inject norm width", func() bool {
				// 72 divides the inject layout but not the norm's 256 threads.
				const odd = 72
				out, _ := hcInjectNorm(rows(1, odd), rows(1, odd), rows(1, 10),
					1, odd, 10, 0, rows(1, odd), 1e-6)
				return out == nil
			}},
		} {
			if !c.declined() {
				t.Fatalf("%s: kernel took a shape it must decline", c.name)
			}
		}
	})
}
