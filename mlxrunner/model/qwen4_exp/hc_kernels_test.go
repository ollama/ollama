package qwen4_exp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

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

		count := mlx.NewScalarArray(float32(streams))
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
			wantInject := hyperConnectionInject(residual.Reshape(rows, streams, hidden), branch.Reshape(rows, hidden), logits, count.AsType(mlx.DTypeBFloat16))[0]
			got := hcInject(residual, branch, packed, streams, hidden, width, offset)
			if got == nil {
				t.Fatal("inject declined a supported shape")
			}
			requireBF16Identical(t, "inject", got, wantInject)

			weight := bf(combinePattern(streams*hidden, 13, 0.01), streams, hidden)
			norm := &streamRMSNorm{Weight: mlx.AddScalar(weight, 1), Eps: cfg.RMSNormEps}
			out, normedOut := hcInjectNorm(residual, branch, packed, streams, hidden, width, offset, norm.Weight, cfg.RMSNormEps)
			if out == nil {
				t.Fatal("inject+norm declined a supported shape")
			}
			requireBF16Identical(t, "inject+norm residual", out, wantInject)
			wantNorm := norm.Forward(wantInject, cfg.RMSNormEps)
			requireBF16Identical(t, "inject+norm normed", normedOut, wantNorm)
		}
	})
}

func TestHCPrepareStreamReduction(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const hidden = 2560
		for _, streams := range []int{1, 4, 8, 9} {
			cfg := &Config{HCCount: int32(streams), HiddenSize: hidden, RMSNormEps: 1e-6}
			width := streams * hidden
			// A sequential BF16 sum loses the unit between the cancelling
			// terms. At nine streams MLX adds streams 0 and 8 together first.
			weights := make([]float32, width)
			if streams == 1 {
				// A single stream bypasses the sum, preserving negative zero.
				weights[0] = math.Float32frombits(1 << 31)
			} else {
				weights[0], weights[hidden], weights[width-hidden] = 256, 1, -256
			}
			h := &hyperConnection{
				Norm:         &streamRMSNorm{Weight: mlx.FromValues(weights, streams, hidden).AsType(mlx.DTypeBFloat16)},
				InputMixDown: nn.NewLinear(mlx.Zeros(mlx.DTypeBFloat16, 1, width), nil),
				InputMixUp:   nn.NewLinear(mlx.Zeros(mlx.DTypeBFloat16, width, 1), nil),
				Count:        mlx.NewScalarArray(float32(streams)).AsType(mlx.DTypeBFloat16),
			}
			residual := mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 1, 1, width), 1)
			got, _ := h.Prepare(residual, cfg)
			normed := h.Norm.Forward(residual, cfg.RMSNormEps)
			mix := mlx.Zeros(mlx.DTypeBFloat16, 1, 1, width)
			want := hyperConnectionMix(normed.Reshape(1, 1, streams, hidden), mix.Reshape(1, 1, streams, hidden), h.Count)
			requireBF16Identical(t, fmt.Sprintf("Prepare with %d streams", streams), got, want)
			if launched := hcMix(normed, mix, streams, hidden) != nil; launched != (streams >= 2 && streams <= 8) {
				t.Errorf("hcMix with %d streams launched = %t", streams, launched)
			}
		}
	})
}

func TestHCInjectPrecision(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const hidden = 256
		for _, tc := range []struct {
			dtype   mlx.DType
			streams int
		}{
			{mlx.DTypeFloat16, 4},
			{mlx.DTypeBFloat16, 257}, // The graph divides by BF16(257) = 256.
		} {
			s := tc.streams
			cfg := &Config{HCCount: int32(s), HiddenSize: hidden, RMSNormEps: 1e-6}
			count := mlx.NewScalarArray(float32(s)).AsType(tc.dtype)
			h := &hyperConnection{Count: count, MixDownDim: 1}
			x := mlx.FromValues(combinePattern(s*hidden, 29, 0.04), 1, 1, s*hidden).AsType(tc.dtype)
			y := mlx.FromValues(combinePattern(hidden, 19, 0.02), 1, 1, hidden).AsType(tc.dtype)
			logits := mlx.FromValues(combinePattern(s, 7, float32(s)*0.05), 1, 1, s).AsType(tc.dtype)
			packed := mlx.Concatenate([]*mlx.Array{mlx.Zeros(tc.dtype, 1, 1, 1), logits}, -1)
			state := hyperConnectionState{residual: x, packed: packed}
			next := &streamRMSNorm{Weight: mlx.AddScalar(mlx.Zeros(tc.dtype, s, hidden), 1)}
			want := hyperConnectionInject(x.Reshape(1, 1, s, hidden), y, logits, count)[0].Reshape(1, 1, s*hidden)
			label := fmt.Sprintf("%v %d streams", tc.dtype, s)
			requireBF16Identical(t, label+" inject", h.Inject(state, y, cfg), want)
			out, norm := h.InjectNorm(state, y, next, cfg)
			requireBF16Identical(t, label+" stored", out, want)
			requireBF16Identical(t, label+" normalized", norm, next.Forward(want, cfg.RMSNormEps))
		}
	})
}

type countingLinear struct {
	nn.LinearLayer
	calls int
}

func (l *countingLinear) Forward(x *mlx.Array) *mlx.Array {
	l.calls++
	return l.LinearLayer.Forward(x)
}

func TestHCInjectFallback(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const streams, hidden = 4, 256
		cfg := &Config{HCCount: streams, HiddenSize: hidden, RMSNormEps: 1e-6}
		proj := &countingLinear{LinearLayer: nn.NewLinear(mlx.Zeros(mlx.DTypeBFloat16, streams, streams*hidden), nil)}
		h := &hyperConnection{BlockInject: proj, Count: mlx.NewScalarArray(streams).AsType(mlx.DTypeBFloat16)}
		residual := mlx.Zeros(mlx.DTypeBFloat16, 1, 1, streams*hidden)
		state := hyperConnectionState{residual: residual, normed: residual}
		// A different branch dtype forces both Metal kernels to decline.
		branch := mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 1, 1, hidden), 1)
		next := &streamRMSNorm{Weight: mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, streams, hidden), 1)}
		want := expandStreams(branch, cfg)
		requireBF16Identical(t, "Inject", h.Inject(state, branch, cfg), want)
		if proj.calls != 1 {
			t.Errorf("Inject built %d projections, want 1", proj.calls)
		}
		proj.calls = 0
		out, norm := h.InjectNorm(state, branch, next, cfg)
		requireBF16Identical(t, "InjectNorm residual", out, want)
		requireBF16Identical(t, "InjectNorm norm", norm, next.Forward(want, cfg.RMSNormEps))
		if proj.calls != 1 {
			t.Errorf("InjectNorm built %d projections, want 1", proj.calls)
		}

		// The prefix is mix-down data, and only the zero logits follow it.
		h.MixDownDim = hidden
		state.packed = mlx.Concatenate([]*mlx.Array{branch.AsType(mlx.DTypeBFloat16), mlx.Zeros(mlx.DTypeBFloat16, 1, 1, streams)}, -1)
		proj.calls = 0
		requireBF16Identical(t, "packed Inject", h.Inject(state, branch, cfg), want)
		if proj.calls != 0 {
			t.Errorf("packed Inject built %d projections, want 0", proj.calls)
		}
	})
}

func TestHCMixSignedZero(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const streams, hidden, inputs = 4, 8, 256
		w := randomMXFP8(rand.New(rand.NewPCG(17, 23)), streams*hidden, inputs)
		x := mlx.Zeros(mlx.DTypeBFloat16, 1, inputs)
		values := make([]float32, streams*hidden)
		for i := range values {
			values[i] = math.Float32frombits(1 << 31)
		}
		normed := mlx.FromValues(values, 1, streams*hidden).AsType(mlx.DTypeBFloat16)
		mix := stockMXFP8(x, w)
		count := mlx.NewScalarArray(streams).AsType(mlx.DTypeBFloat16)
		want := hyperConnectionMix(normed.Reshape(1, 1, streams, hidden), mix.Reshape(1, 1, streams, hidden), count)
		a, b := bf16Floats(t, "signed zeros", normed, mix)
		for i := range a {
			if math.Float32bits(a[i]) != 1<<31 || math.Float32bits(b[i]) != 0 {
				t.Fatalf("fixture[%d] = %v, %v, want -0, +0", i, a[i], b[i])
			}
		}
		plain := hcMix(normed, mix, streams, hidden)
		if plain == nil {
			t.Fatal("mix kernel declined signed-zero fixture")
		}
		requireBF16Identical(t, "mix signed zero", plain, want)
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

			// Rebuild the original BF16 graph from the input residual.
			normed := h.Norm.Forward(residual, cfg.RMSNormEps)
			packed := h.PackedInput.Forward(normed)
			silu := hyperConnectionSiLU(packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, lowRank)), h.Count)
			mix := h.InputMixUp.Forward(silu)
			wantBranch := hyperConnectionMix(
				normed.Reshape(1, rows, streams, hidden),
				mix.Reshape(1, rows, streams, hidden),
				h.Count)
			wantInject := hyperConnectionInject(
				residual.Reshape(1, rows, streams, hidden),
				wantBranch.Reshape(1, rows, hidden),
				packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(lowRank, mlx.End)).Reshape(1, rows, streams),
				h.Count)[0]
			label := fmt.Sprintf("rows %d", rows)
			requireBF16Identical(t, "prepare branch "+label, branch, wantBranch)
			requireBF16Identical(t, "inject "+label, injected, wantInject)
			stored, normalized := h.InjectNorm(state, branch, h.Norm, cfg)
			requireBF16Identical(t, "stored "+label, stored, wantInject)
			requireBF16Identical(t, "next norm "+label, normalized, h.Norm.Forward(wantInject, cfg.RMSNormEps))
		}
	})
}

// The BF16 update is exactly 1.25. Carrying it in float until the add
// leaves a small residual that the next normalization amplifies.
func TestHCInjectNormCancellation(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		mlx.EnableCompile()
		defer mlx.DisableCompile()
		const streams, hidden = 4, 2048
		const eps float32 = 1e-6
		fill := func(v float32, shape ...int) *mlx.Array {
			return mlx.Zeros(mlx.DTypeBFloat16, shape...).Add(mlx.NewScalarArray(v).AsType(mlx.DTypeBFloat16))
		}
		cfg := &Config{HCCount: streams, HiddenSize: hidden, RMSNormEps: eps}
		h := &hyperConnection{Count: mlx.NewScalarArray(float32(streams)).AsType(mlx.DTypeBFloat16)}
		norm := &streamRMSNorm{Weight: fill(1, streams, hidden), Eps: eps}
		branch := fill(1, 1, 1, hidden)
		for _, v := range []float32{-1.25, -1.2421875} {
			logits := fill(2, 1, 1, streams)
			state := hyperConnectionState{residual: fill(v, 1, 1, streams*hidden), packed: logits}
			want := hyperConnectionInject(state.residual.Reshape(1, 1, streams, hidden), branch, logits, h.Count)[0].Reshape(1, 1, streams*hidden)
			wantNorm := norm.Forward(want, eps)
			out, normalized := hcInjectNorm(state.residual, branch, logits, streams, hidden, streams, 0, norm.Weight, eps)
			if out == nil || normalized == nil {
				t.Fatal("inject+norm declined")
			}
			requireBF16Identical(t, "residual", out, want)
			requireBF16Identical(t, "normalized", normalized, wantNorm)
			requireBF16Identical(t, "inject", h.Inject(state, branch, cfg), want)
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
		const streams, hidden = 4, 64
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
			{"float16 mix", func() bool {
				x := rows(1, streams*hidden).AsType(mlx.DTypeFloat16)
				return hcMix(x, x, streams, hidden) == nil
			}},
			{"mix size mismatch", func() bool {
				return hcMix(rows(1, streams*hidden), rows(2, streams*hidden), streams, hidden) == nil
			}},
			{"mix wrong tail", func() bool {
				return hcMix(rows(1, 16), rows(1, 16), streams, 2) == nil
			}},
			{"inject branch width", func() bool {
				return hcInject(rows(1, hidden), rows(1, 2*hidden), rows(1, 10),
					1, hidden, 10, 0) == nil
			}},
			{"float16 norm weight", func() bool {
				const h = 256
				weight := rows(streams, h).AsType(mlx.DTypeFloat16)
				out, norm := hcInjectNorm(rows(1, streams*h), rows(1, h), rows(1, streams), streams, h, streams, 0, weight, 1e-6)
				return out == nil && norm == nil
			}},
			{"inject norm width", func() bool {
				// The inject layout fits, but the norm requires a multiple of 256.
				const odd = 72
				out, _ := hcInjectNorm(rows(1, odd), rows(1, odd), rows(1, 10),
					1, odd, 10, 0, rows(1, odd), 1e-6)
				return out == nil
			}},
		} {
			if !c.declined() {
				t.Errorf("%s: kernel took a shape it must decline", c.name)
			}
		}
		// Keep all flat sizes valid, including a supported norm width.
		const width = 256
		for _, c := range []struct {
			name                       string
			rows, tail, stride, offset int
		}{
			{"short packed logits", 1, streams * width, 2, 1},
			{"past row end", 1, streams * width, 5, 2},
			{"negative offset", 1, streams * width, 5, -1},
			{"overflowing offset", 1, streams * width, 5, math.MaxInt},
			{"wrong residual tail", 2, 2 * streams * width, 5, 1},
		} {
			residual := rows(1, c.tail)
			branch := rows(c.rows, width)
			logits := rows(c.rows, c.stride)
			if hcInject(residual, branch, logits, streams, width, c.stride, c.offset) != nil {
				t.Errorf("inject accepted %s", c.name)
			}
			out, norm := hcInjectNorm(residual, branch, logits, streams, width, c.stride, c.offset, rows(streams, width), 1e-6)
			if out != nil || norm != nil {
				t.Errorf("inject+norm accepted %s", c.name)
			}
		}
	})
}
