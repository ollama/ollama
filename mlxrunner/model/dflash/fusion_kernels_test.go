package dflash

// The fused DFlash2 kernels against the stock op sequences, bit for bit.

import (
	"math/rand"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// dffusionValues builds a bf16 array of the given shape from a deterministic
// source with values in [-2, 2).
func dffusionValues(r *rand.Rand, n int) *mlx.Array {
	v := make([]float32, n)
	for i := range v {
		v[i] = r.Float32()*4 - 2
	}
	return mlx.FromValues(v, 1, n).AsType(mlx.DTypeBFloat16)
}

func dffusionVector(r *rand.Rand, n int) *mlx.Array {
	return dffusionValues(r, n).Squeeze(0)
}

func dffusionFloats(a *mlx.Array) []float32 {
	f := a.AsType(mlx.DTypeFloat32)
	mlx.Eval(f)
	return f.Floats()
}

func dffusionNormRope(t *mlxtest.T, r *rand.Rand, seq, heads, offset int) {
	const headDim, eps = 128, 1e-6
	theta := float32(10000)
	x := mlx.Reshape(dffusionValues(r, seq*heads*headDim), 1, int32(seq), int32(heads), int32(headDim))
	w := dffusionVector(r, headDim)
	positions := mlx.FromValues([]int32{int32(offset)}, 1)
	fused := normRope(x, w, positions, heads, seq, headDim, theta, false, eps)
	ref := mlx.RMSNormFn(x, w, eps)
	ref = mlx.Transpose(ref, 0, 2, 1, 3)
	ref = mlx.RoPEWithBase(ref, headDim, false, theta, 1.0, positions)
	mlx.Eval(fused, ref)
	got, want := dffusionFloats(fused), dffusionFloats(ref)
	if !slices.Equal(got, want) {
		mismatches := 0
		worst, worstAt := float32(0), -1
		for i := range want {
			if got[i] != want[i] {
				mismatches++
				if d := abs32(got[i] - want[i]); d > worst {
					worst, worstAt = d, i
				}
			}
		}
		t.Fatalf("fused norm+rope differs at seq %d heads %d: %d of %d elements, worst |d|=%g at %d (fused %g ref %g)",
			seq, heads, mismatches, len(want), worst, worstAt, got[worstAt], want[worstAt])
	}
}

func abs32(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}

func dffusionConvAddNorm(t *mlxtest.T, r *rand.Rand, seq, width int) {
	const taps, group, eps = 2, 16, 1e-6
	groups := width / group
	h := mlx.Reshape(dffusionValues(r, seq*width), 1, int32(seq), int32(width))
	x := mlx.Reshape(dffusionValues(r, seq*width), 1, int32(seq), int32(width))
	d := mlx.Reshape(dffusionValues(r, seq*2*taps*groups), 1, int32(seq), 2, int32(taps), int32(groups))
	base := mlx.Reshape(dffusionValues(r, 2*taps*width), 2, int32(taps), int32(width))
	w := dffusionVector(r, width)
	sum, normed := convAddNorm(x, h, d, &convolution{Base: base, Group: group, Kernel: taps}, &nn.RMSNorm{Weight: w}, eps)

	// The convolve graph's second half, op for op.
	blocks := mlx.Reshape(h, 1, int32(seq), int32(groups), int32(group))
	out := mlx.Zeros(mlx.DTypeBFloat16, 1, seq, groups, group)
	for offset := range taps {
		values := blocks
		if offset > 0 {
			shift := min(offset, seq)
			values = mlx.PadConstant(blocks.Slice(mlx.Slice(), mlx.Slice(0, seq-shift), mlx.Slice(), mlx.Slice()), []int{1}, []int{shift}, []int{0})
		}
		kernel := base.Slice(mlx.Slice(1, 2), mlx.Slice(offset, offset+1), mlx.Slice()).Reshape(1, 1, groups, group)
		varying := d.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(1, 2), mlx.Slice(offset, offset+1), mlx.Slice()).Reshape(1, seq, groups, 1)
		out = out.Add(kernel.Multiply(values))
		out = out.Add(varying.Multiply(values))
	}
	refSum := x.Add(out.Reshape(1, seq, width))
	refNorm := mlx.RMSNormFn(refSum, w, eps)
	mlx.Eval(sum, normed, refSum, refNorm)
	if !slices.Equal(dffusionFloats(sum), dffusionFloats(refSum)) || !slices.Equal(dffusionFloats(normed), dffusionFloats(refNorm)) {
		t.Fatalf("fused conv+add+norm differs at seq %d", seq)
	}
}

func TestDFlashFusion(t *testing.T) {
	// withMLXThread runs fn on the shared MLX test thread inside an array scope.
	withMLXThread := func(fn func(*mlxtest.T)) {
		t.Helper()
		mlxtest.Run(t, func(t *mlxtest.T) {
			mlx.Scoped(func() {
				fn(t)
			})
		})
	}
	withMLXThread(func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		r := rand.New(rand.NewSource(7))
		dffusionNormRope(t, r, 8, 32, 1971)
		dffusionNormRope(t, r, 8, 8, 1971)
		dffusionNormRope(t, r, 4, 8, 2044)
		dffusionConvAddNorm(t, r, 8, 2304)
		dffusionConvAddNorm(t, r, 1, 2304)
		// 4096 is the widest row the fused kernel and MLX single-row rms_norm
		// take: 1024 threads, 32 SIMD groups.
		dffusionConvAddNorm(t, r, 1, 4096)
		dffusionConvAddNorm(t, r, 8, 4096)
		t.Log("all fused draft kernels match the stock sequences bit for bit")
	})
}

// Drafts wider than 4096 (the 5120-wide qwen3.8 draft, an awkward 6144)
// must decline to the stock sequence: their threadgroup would exceed the
// Metal 1024-thread limit, which panics at launch.
func TestDFlashConvAddNormWideDeclines(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			if !mlx.MetalIsAvailable() {
				t.Skip("requires Metal")
			}
			r := rand.New(rand.NewSource(11))
			const taps, group, eps = 2, 16, 1e-6
			for _, width := range []int{5120, 6144} {
				groups := width / group
				h := mlx.Reshape(dffusionValues(r, width), 1, 1, int32(width))
				x := mlx.Reshape(dffusionValues(r, width), 1, 1, int32(width))
				d := mlx.Reshape(dffusionValues(r, 2*taps*groups), 1, 1, 2, int32(taps), int32(groups))
				base := mlx.Reshape(dffusionValues(r, 2*taps*width), 2, int32(taps), int32(width))
				w := dffusionVector(r, width)
				sum, normed := convAddNorm(x, h, d, &convolution{Base: base, Group: group, Kernel: taps}, &nn.RMSNorm{Weight: w}, eps)
				if sum != nil || normed != nil {
					t.Fatalf("convAddNorm at width %d must decline to the stock sequence", width)
				}
			}
		})
	})
}

// Declined fused launches return nil, and dflashConvAddNorm's stock path
// matches the fused kernel bit for bit.
func TestDFlashFusionDeclinesToStock(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			if !mlx.MetalIsAvailable() {
				t.Skip("requires Metal")
			}
			r := rand.New(rand.NewSource(13))
			const seq, heads, headDim, width, taps, group, eps = 4, 8, 128, 2304, 2, 16, 1e-6
			x := mlx.Reshape(dffusionValues(r, seq*heads*headDim), 1, seq, heads, headDim)
			nw := dffusionVector(r, headDim)
			positions := mlx.FromValues([]int32{17}, 1)
			groups := width / group
			h := mlx.Reshape(dffusionValues(r, seq*width), 1, seq, width)
			res := mlx.Reshape(dffusionValues(r, seq*width), 1, seq, width)
			d := mlx.Reshape(dffusionValues(r, seq*2*taps*groups), 1, seq, 2, taps, int32(groups))
			conv := &convolution{Base: mlx.Reshape(dffusionValues(r, 2*taps*width), 2, taps, width), Group: group, Kernel: taps}
			norm := &nn.RMSNorm{Weight: dffusionVector(r, width)}

			if normRope(x, nw, positions, heads, seq, headDim, 10000, false, eps) == nil {
				t.Fatal("norm+rope did not take the test shape")
			}
			wantSum, wantNormed := convAddNorm(res, h, d, conv, norm, eps)
			if wantSum == nil {
				t.Fatal("conv+add+norm did not take the test shape")
			}
			mlx.Eval(wantSum, wantNormed)

			savedNormRope, savedConvAddNorm := normRopeKernel, convAddNormKernel
			normRopeKernel = mlx.NewKernel(mlx.KernelSpec{Name: "dflash_unavailable"})
			convAddNormKernel = mlx.NewKernel(mlx.KernelSpec{Name: "dflash_unavailable"})
			defer func() { normRopeKernel, convAddNormKernel = savedNormRope, savedConvAddNorm }()

			if normRope(x, nw, positions, heads, seq, headDim, 10000, false, eps) != nil {
				t.Fatal("norm+rope returned output with its kernel unavailable")
			}
			if s, n := convAddNorm(res, h, d, conv, norm, eps); s != nil || n != nil {
				t.Fatal("conv+add+norm returned output with its kernel unavailable")
			}
			sum, normed := dflashConvAddNorm(res, h, d, conv, norm, eps)
			if !slices.Equal(dffusionFloats(sum), dffusionFloats(wantSum)) || !slices.Equal(dffusionFloats(normed), dffusionFloats(wantNormed)) {
				t.Fatal("declined conv+add+norm stock path differs from the fused kernel")
			}
		})
	})
}
