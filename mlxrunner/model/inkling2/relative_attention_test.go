package inkling2

import (
	"fmt"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestRelativeAttentionSplitParts(t *testing.T) {
	for arch, want := range map[string]int{
		"applegpu_g14d":      128,
		"applegpu_g17d":      128,
		"applegpu_g14s":      64,
		"applegpu_g17s":      64,
		"applegpu_g18g":      32,
		"unqualified_arch_s": 0,
		"":                   0,
	} {
		if got := relativeAttentionSplitParts(arch); got != want {
			t.Errorf("%s: split parts %d, want %d", arch, got, want)
		}
	}
}

// The ladder sizes partitions by history and query heads per KV head, and
// stages keys only for blocks of queries over long histories; the per-key
// kernel partitions as MLX's vector SDPA does.
func TestRelativeSplitConfig(t *testing.T) {
	var none *mlx.Kernel
	for _, tc := range []struct {
		arch                      string
		queries, visible, sharing int
		kernel                    *mlx.Kernel
		parts                     int
	}{
		{"applegpu_g17s", 1, 1024, 3, relativeAttentionBlockPart, 32},
		{"applegpu_g17s", 8, 4096, 3, relativeAttentionBlockPart, 32},
		{"applegpu_g17s", 8, 4097, 3, relativeAttentionMMAPart, 32},
		{"applegpu_g17s", 1, 16384, 3, relativeAttentionMMAPart, 32},
		{"applegpu_g17s", 1, 16385, 3, relativeAttentionMMAPart, 128},
		{"applegpu_g17s", 1, 4096, 3, relativeAttentionBlockPart, 32},
		{"applegpu_g17s", 4, 32768, 3, relativeAttentionMMAPart, 128},
		{"applegpu_g17d", 1, 1024, 3, relativeAttentionBlockPart, 64},
		{"applegpu_g17d", 8, 4097, 3, relativeAttentionMMAPart, 128},
		{"applegpu_g17d", 4, 32768, 3, relativeAttentionMMAPart, 128},
		{"applegpu_g16s", 8, 4097, 3, relativeAttentionSharedPart, 64},
		{"applegpu_g16s", 4, 32768, 3, relativeAttentionSharedPart, 128},
		{"applegpu_g15d", 4, 32768, 3, relativeAttentionPart, 128},
		{"applegpu_g14d", 1, 1024, 3, relativeAttentionPart, 128},
		{"applegpu_g18g", 1, 1024, 3, relativeAttentionPart, 32},
		// Inkling 2 Small: six query heads per KV head.
		{"applegpu_g17d", 1, 4096, 6, relativeAttentionPart, 128},
		{"applegpu_g17d", 1, 16383, 6, relativeAttentionPart, 128},
		{"applegpu_g17d", 1, 16384, 6, relativeAttentionPart, 512},
		{"applegpu_g17d", 8, 65535, 6, relativeAttentionPart, 512},
		{"applegpu_g17d", 1, 65536, 6, relativeAttentionPart, 1024},
		{"applegpu_g15d", 1, 1024, 6, relativeAttentionPart, 128},
		{"applegpu_g14s", 1, 1024, 6, relativeAttentionPart, 64},
		{"applegpu_g14s", 1, 1025, 6, relativeAttentionPart, 128},
		{"applegpu_g14s", 1, 8193, 6, relativeAttentionPart, 256},
		{"applegpu_g14s", 1, 65537, 6, relativeAttentionPart, 1024},
		{"applegpu_g18g", 1, 1024, 6, relativeAttentionPart, 64},
		{"applegpu_g17s", 1, 4096, 6, none, 0},
		{"applegpu_g16s", 1, 4096, 6, none, 0},
		// Other groupings MLX partitions differently.
		{"applegpu_g15d", 1, 8193, 2, relativeAttentionPart, 256},
		{"applegpu_g15d", 1, 8192, 2, relativeAttentionPart, 128},
		{"applegpu_g17d", 1, 8193, 2, relativeAttentionMMAPart, 128},
		{"applegpu_g17d", 8, 4097, 4, relativeAttentionMMAPart, 128},
		{"applegpu_g18g", 1, 1024, 4, relativeAttentionPart, 64},
		{"applegpu_g17d", 1, 16384, 5, relativeAttentionPart, 128},
		{"applegpu_g14s", 1, 1025, 5, relativeAttentionPart, 128},
		{"applegpu_g17d", 1, 65536, 8, relativeAttentionPart, 1024},
		{"applegpu_g17s", 1, 4096, 5, none, 0},
		{"applegpu_g17d", 1, 1024, 9, none, 0},
	} {
		base := relativeAttentionSplitParts(tc.arch)
		kernel, parts := relativeSplitConfig(base, tc.queries, tc.visible, tc.sharing, tc.arch)
		if kernel != tc.kernel || parts != tc.parts {
			name := func(k *mlx.Kernel) string {
				if k == nil {
					return "none"
				}
				return k.Spec().Name
			}
			t.Errorf("%s, %d queries over %d keys, %d heads per KV head: %s with %d parts, want %s with %d", tc.arch, tc.queries, tc.visible,
				tc.sharing, name(kernel), parts, name(tc.kernel), tc.parts)
		}
	}
}

// The blocked kernels, and partition counts other than the device's native
// one, sum keys in a different order from native vector SDPA, so the two agree
// to rounding: within two BF16 ULPs of values below one, and FP32 accumulation
// error for FP32 queries.
const (
	relativeAttentionBF16Tol = 1.0 / 128
	relativeAttentionFP32Tol = 2e-5
)

// requireStockAttention compares a split result with stockRelativeAttention,
// which runs MLX's single-query vector SDPA per query. From 1024 visible keys,
// Ultra and Pro/Max GPUs split that SDPA into relativeVectorParts partitions,
// so the per-key kernel at that count must match bit for bit; anything else,
// including shorter histories MLX reads in one pass, within tol.
func requireStockAttention(label string, got, want *mlx.Array, kernel *mlx.Kernel, parts, visible, sharing int, tol float64) error {
	_, size := mlx.AppleGPU(mlx.KernelArchitecture())
	native := relativeVectorParts(relativeAttentionParts(), visible, sharing, size)
	if kernel == relativeAttentionPart && parts == native && visible >= mlxTwoPassKeys && (size == 'd' || size == 's') {
		tol = 0
	}
	return requireAbsolute(label, mlx.Contiguous(got, false), mlx.Contiguous(want, false), tol)
}

// Draft verification must score each query exactly as single-token decode does
// at its position, so which drafts are accepted cannot depend on the block
// width. Cover blocks that straddle a history length where the kernel or the
// partition count changes, long blocks past it, and a local window. Windows
// under 1,024 keys take the stock graph for both decode and verification, so
// the cases use Inkling's 1,024-key local window or none.
func TestRelativeAttentionBlockMatchesDecode(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if relativeAttentionParts() == 0 {
			t.Skip("requires an Apple GPU")
		}
		scale := float32(1 / math.Sqrt(128))
		for _, tc := range []struct {
			queries, keys, window int
			// rolling views start at the newest window, as an ordered window
			// cache hands them out: a block's view starts at its first query's
			// window, single-token decode's at its own.
			rolling bool
		}{
			{8, 4100, 0, false},
			{4, 4098, 0, false},
			{8, 5000, 0, false},
			{8, 16388, 0, false},
			{3, 2050, 0, false},
			{8, 1100, 1024, false},
			{4, 3000, 1024, true},
			{8, 3000, 1024, true},
			{4, 300, 0, false},
			{8, 1020, 0, false},
			{8, 1027, 0, false},
			{8, 1500, 1024, false},
		} {
			for _, dtype := range []mlx.DType{mlx.DTypeFloat32, mlx.DTypeBFloat16} {
				mlx.Scoped(func() {
					q, k, v, table, sink := relativeAttentionTestInputs(tc.queries, tc.keys, 24, 8, 128, 1024)
					q = q.AsType(dtype)
					first := tc.keys - tc.queries
					start := func(end int) int {
						if tc.rolling {
							return max(0, end-tc.window)
						}
						return 0
					}
					view := func(x *mlx.Array, from, to int) *mlx.Array {
						return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(from, to), mlx.Slice())
					}
					from := start(first + 1)
					block := relativePositionAttention(q, view(k, from, tc.keys), view(v, from, tc.keys), table, sink, tc.window, scale)
					if block == nil {
						t.Fatalf("%d queries over %d keys declined", tc.queries, tc.keys)
					}
					for j := range tc.queries {
						query := func(x *mlx.Array) *mlx.Array {
							return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(j, j+1), mlx.Slice())
						}
						end := first + j + 1
						single := relativePositionAttention(query(q), view(k, start(end), end), view(v, start(end), end), query(table), query(sink), tc.window, scale)
						got := mlx.Contiguous(query(block), false).AsType(mlx.DTypeFloat32).Floats()
						want := mlx.Contiguous(single, false).AsType(mlx.DTypeFloat32).Floats()
						for i := range want {
							if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
								t.Errorf("%v: %d queries over %d keys, window %d: query %d value %d is %v, single-token decode gives %v",
									dtype, tc.queries, tc.keys, tc.window, j, i, got[i], want[i])
								return
							}
						}
					}
				})
			}
		}
	})
}

// Long global histories take larger partition counts than the 1-8K the
// split was first tuned at. Every count must still agree with native SDPA.
func TestRelativeAttentionLongHistories(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if relativeAttentionParts() == 0 {
			t.Skip("requires an Apple GPU")
		}
		scale := float32(1 / math.Sqrt(128))
		// The base partition count up to 16K keys, twice it past.
		for _, keys := range []int{9000, 20000} {
			for _, queries := range []int{1, 3, 8} {
				mlx.Scoped(func() {
					q, k, v, table, sink := relativeAttentionTestInputs(queries, keys, 24, 8, 128, 1024)
					q = q.AsType(mlx.DTypeFloat32)
					got := relativePositionAttention(q, k, v, table, sink, 0, scale)
					if got == nil {
						t.Fatalf("%d queries over %d keys declined", queries, keys)
					}
					want := stockRelativeAttention(q, k.AsType(mlx.DTypeFloat32), v.AsType(mlx.DTypeFloat32), table, sink, 0, scale)
					kernel, parts := relativeSplit(queries, keys, miniSharing)
					label := fmt.Sprintf("%d queries over %d keys (%s, %d parts)", queries, keys, kernel.Spec().Name, parts)
					if err := requireStockAttention(label, got, want, kernel, parts, keys, miniSharing, relativeAttentionFP32Tol); err != nil {
						t.Fatal(err)
					}
				})
			}
		}
	})
}

// Every split kernel must agree with native SDPA for each block width,
// partition count and window, whichever one the device selection picks.
func TestRelativeAttentionSplitKernels(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if relativeAttentionParts() == 0 {
			t.Skip("requires an Apple GPU")
		}
		scale := float32(1 / math.Sqrt(128))
		kernels := map[string]*mlx.Kernel{
			"per-key": relativeAttentionPart, "block": relativeAttentionBlockPart, "shared": relativeAttentionSharedPart,
			"mma": relativeAttentionMMAPart,
		}
		// Short histories leave partitions empty, down to one visible key for
		// the first query of a block.
		for _, tc := range []struct{ keys, window int }{{8, 0}, {37, 0}, {300, 1024}, {1023, 0}, {1100, 1024}, {1031, 0}, {5003, 0}} {
			for _, queries := range []int{1, 3, 8} {
				if queries > tc.keys {
					continue
				}
				mlx.Scoped(func() {
					q, k, v, table, sink := relativeAttentionTestInputs(queries, tc.keys, 24, 8, 128, 1024)
					q = q.AsType(mlx.DTypeFloat32)
					want := stockRelativeAttention(q, k.AsType(mlx.DTypeFloat32), v.AsType(mlx.DTypeFloat32), table, sink, tc.window, scale)
					for name, kernel := range kernels {
						for _, parts := range []int{relativeAttentionParts() / 2, relativeAttentionParts(), 2 * relativeAttentionParts()} {
							label := fmt.Sprintf("%s kernel, %d parts, %d queries over %d keys, window %d", name, parts, queries, tc.keys, tc.window)
							got := relativeAttentionSplitMerge(kernel, parts, q, k, v, table, sink, tc.window, scale)
							if got == nil {
								t.Fatalf("%s: declined", label)
							}
							if err := requireStockAttention(label, got, want, kernel, parts, relativeAttentionVisible(k, tc.window), miniSharing, relativeAttentionFP32Tol); err != nil {
								t.Fatal(err)
							}
						}
					}
				})
			}
		}
	})
}

// Inkling 2 Small has six query heads per KV head. The per-key kernel at MLX's
// partition count matches stock SDPA bit for bit, and devices unmeasured for
// wide groups decline to the stock graph.
func TestRelativeAttentionWideHeadGroups(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if relativeAttentionParts() == 0 {
			t.Skip("requires an Apple GPU")
		}
		_, size := mlx.AppleGPU(mlx.KernelArchitecture())
		scale := float32(1 / math.Sqrt(128))
		for _, keys := range []int{1100, 9000, 20000, 70000} {
			for _, queries := range []int{1, 3} {
				mlx.Scoped(func() {
					q, k, v, table, sink := relativeAttentionTestInputs(queries, keys, smallHeads, inkling2KVHeads, 128, 1024)
					q = q.AsType(mlx.DTypeFloat32)
					want := stockRelativeAttention(q, k.AsType(mlx.DTypeFloat32), v.AsType(mlx.DTypeFloat32), table, sink, 0, scale)
					parts := relativeVectorParts(relativeAttentionParts(), keys, 6, size)
					label := fmt.Sprintf("per-key kernel, %d parts, %d queries over %d keys", parts, queries, keys)
					got := relativeAttentionSplitMerge(relativeAttentionPart, parts, q, k, v, table, sink, 0, scale)
					if got == nil {
						t.Fatalf("%s: declined", label)
					}
					if err := requireStockAttention(label, got, want, relativeAttentionPart, parts, keys, smallSharing, relativeAttentionFP32Tol); err != nil {
						t.Fatal(err)
					}
					kernel, _ := relativeSplit(queries, keys, smallSharing)
					decoded := relativePositionAttention(q, k, v, table, sink, 0, scale)
					if (decoded == nil) != (kernel == nil) {
						t.Fatalf("%d queries over %d keys: decode ran %v, device split %v", queries, keys, decoded != nil, kernel != nil)
					}
					if decoded != nil {
						if err := requireStockAttention("decode, "+label, decoded, want, kernel, parts, keys, smallSharing, relativeAttentionFP32Tol); err != nil {
							t.Fatal(err)
						}
					}
				})
			}
		}
		// Verification blocks that straddle a partition-count change score each
		// query exactly as single-token decode does.
		for _, tc := range []struct{ queries, keys int }{{4, 16386}, {8, 16390}, {3, 65537}} {
			mlx.Scoped(func() {
				q, k, v, table, sink := relativeAttentionTestInputs(tc.queries, tc.keys, smallHeads, inkling2KVHeads, 128, 1024)
				q = q.AsType(mlx.DTypeFloat32)
				block := relativePositionAttention(q, k, v, table, sink, 0, scale)
				if kernel, _ := relativeSplit(tc.queries, tc.keys, smallSharing); kernel == nil {
					if block != nil {
						t.Fatalf("%d queries over %d keys ran without a wide-group split", tc.queries, tc.keys)
					}
					return
				}
				if block == nil {
					t.Fatalf("%d queries over %d keys declined", tc.queries, tc.keys)
				}
				first := tc.keys - tc.queries
				for j := range tc.queries {
					at := func(x *mlx.Array) *mlx.Array {
						return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(j, j+1), mlx.Slice())
					}
					upTo := func(x *mlx.Array) *mlx.Array {
						return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, first+j+1), mlx.Slice())
					}
					single := relativePositionAttention(at(q), upTo(k), upTo(v), at(table), at(sink), 0, scale)
					if err := requireAbsolute(fmt.Sprintf("%d queries over %d keys, query %d", tc.queries, tc.keys, j), mlx.Contiguous(at(block), false), mlx.Contiguous(single, false), 0); err != nil {
						t.Fatal(err)
					}
				}
			})
		}
	})
}

func TestRelativeAttentionCUDAFallback(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() {
			t.Skip("requires CUDA")
		}
		for _, width := range []int{1, 4, 8, 9, 64} {
			q, k, v, table, sink := relativeAttentionTestInputs(width, 1041, 8, 2, 128, 1024)
			for _, dtype := range []mlx.DType{mlx.DTypeFloat32, mlx.DTypeBFloat16} {
				if out := relativePositionAttention(q.AsType(dtype), k, v, table, sink, 1024, 0.125); out != nil {
					t.Fatalf("CUDA attention with %d queries of dtype %v must use native SDPA", width, dtype)
				}
			}
		}
	})
}

// GPUs without the split kernels, such as Intel or virtual Macs, report no
// partitions. Every decode and verification route then declines, short and
// long histories alike, so callers keep the stock graph.
func TestRelativeAttentionDeclinesWithoutSplitKernels(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		parts := relativeAttentionParts
		t.Cleanup(func() { relativeAttentionParts = parts })
		relativeAttentionParts = func() int { return 0 }
		const scale = 0.125
		for _, tc := range []struct{ queries, keys, window int }{{1, 32, 0}, {8, 32, 0}, {4, 1500, 1024}, {8, 3000, 0}} {
			mlx.Scoped(func() {
				q, k, v, table, sink := relativeAttentionTestInputs(tc.queries, tc.keys, 24, 8, 128, 1024)
				if relativePositionAttention(q, k, v, table, sink, tc.window, scale) != nil {
					t.Fatalf("%d queries over %d keys ran without the split kernels", tc.queries, tc.keys)
				}
				gate := mlx.Zeros(mlx.DTypeBFloat16, 1, tc.queries, 24*128)
				if relativePositionAttentionGated([]*mlx.Array{q}, []*mlx.Array{k}, []*mlx.Array{v}, []*mlx.Array{table}, []*mlx.Array{sink}, gate, tc.window, scale) != nil {
					t.Fatalf("gated %d queries over %d keys ran without the split kernels", tc.queries, tc.keys)
				}
			})
		}
	})
}

func TestRelativeAttentionOrderedViews(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if relativeAttentionParts() == 0 {
			t.Skip("requires an Apple GPU")
		}
		scale := float32(1 / math.Sqrt(128))
		for _, width := range []int{1, 8} {
			q, k, v, table, sink := relativeAttentionTestInputs(width, 1041, 24, 8, 128, 1024)
			for _, window := range []int{0, 1024} {
				kernel, parts := relativeSplit(width, relativeAttentionVisible(k, window), 3)
				got := relativePositionAttention(q, k, v, table, sink, window, scale)
				if got == nil {
					t.Fatal("eligible route declined")
				}
				want := stockRelativeAttention(q, k, v, table, sink, window, scale)
				if err := requireStockAttention(fmt.Sprintf("width %d window %d", width, window), got, want, kernel, parts, relativeAttentionVisible(k, window), miniSharing, relativeAttentionBF16Tol); err != nil {
					t.Fatal(err)
				}
				query := q.AsType(mlx.DTypeFloat32)
				got = relativePositionAttention(query, k, v, table, sink, window, scale)
				if got == nil || got.DType() != mlx.DTypeFloat32 {
					t.Fatal("FP32 query requires an FP32 result")
				}
				want = stockRelativeAttention(query, k.AsType(mlx.DTypeFloat32), v.AsType(mlx.DTypeFloat32), table, sink, window, scale)
				if err := requireStockAttention("FP32 per-query attention", got, want, kernel, parts, relativeAttentionVisible(k, window), miniSharing, relativeAttentionFP32Tol); err != nil {
					t.Fatal(err)
				}
			}
			if relativePositionAttention(q, k, v, table.AsType(mlx.DTypeFloat32), sink, 0, scale) != nil {
				t.Fatal("unexpected dispatch for FP32 bias")
			}
			if relativePositionAttention(q, k, v, table, sink, 32, scale) != nil {
				t.Fatal("unexpected dispatch with short local window")
			}
			// A history shorter than MLX's two-pass threshold is still served,
			// through the same cache-window views.
			short := func(x *mlx.Array) *mlx.Array {
				return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 1023), mlx.Slice())
			}
			got := relativePositionAttention(q, short(k), short(v), table, sink, 0, scale)
			if got == nil {
				t.Fatal("short history declined")
			}
			kernel, parts := relativeSplit(width, 1023, miniSharing)
			want := stockRelativeAttention(q, short(k), short(v), table, sink, 0, scale)
			if err := requireStockAttention(fmt.Sprintf("width %d short history", width), got, want, kernel, parts, 1023, miniSharing, relativeAttentionBF16Tol); err != nil {
				t.Fatal(err)
			}
			if width == 1 {
				// Verify that a rejected launch returns control to the model's
				// stock attention path, including after the first pass succeeded.
				passes := []**mlx.Kernel{&relativeAttentionPart, &relativeAttentionBlockPart, &relativeAttentionSharedPart}
				for _, stages := range [][]**mlx.Kernel{passes, {&relativeAttentionMerge}} {
					var originals []*mlx.Kernel
					for _, stage := range stages {
						originals = append(originals, *stage)
						*stage = unavailableKernel()
					}
					got := relativePositionAttention(q, k, v, table, sink, 0, scale)
					for i, stage := range stages {
						*stage = originals[i]
					}
					if got != nil {
						t.Fatal("disabled GPU kernel produced output")
					}
				}
			}
		}
	})
}

// Cache windows and query-major projections reach the kernel without a copy and
// give the same bits as row-contiguous inputs.
func TestRelativeAttentionReadsStridedInputs(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if relativeAttentionParts() == 0 {
			t.Skip("requires an Apple GPU")
		}
		scale := float32(1 / math.Sqrt(128))
		for _, tc := range []struct{ queries, keys, window int }{
			{1, 1024, 1024}, {4, 1027, 1024}, {8, 1031, 1024}, {3, 2050, 0}, {8, 8199, 0},
		} {
			mlx.Scoped(func() {
				q, k, v, table, sink := relativeAttentionTestInputs(tc.queries, tc.keys, 24, 8, 128, 1024)
				queryMajor := func(x *mlx.Array) *mlx.Array {
					return mlx.Contiguous(x.Transpose(0, 2, 1, 3), false).Transpose(0, 2, 1, 3)
				}
				q, table, sink = queryMajor(q.AsType(mlx.DTypeFloat32)), queryMajor(table), queryMajor(sink)
				dense := func(x *mlx.Array) *mlx.Array { return mlx.Contiguous(x, false) }
				want := relativePositionAttention(dense(q), dense(k), dense(v), dense(table), dense(sink), tc.window, scale)
				if want == nil {
					t.Fatal("eligible contiguous inputs declined")
				}
				mlx.Eval(q, k, v, table, sink, want)

				// Measure from an empty allocator cache so earlier tests' buffers do not count.
				mlx.ClearCache()
				before := mlx.ActiveMemory()
				var got *mlx.Array
				peak := mlx.MeasurePeakMemory(func() {
					if got = relativePositionAttention(q, k, v, table, sink, tc.window, scale); got != nil {
						mlx.Eval(got)
					}
				})
				if got == nil {
					t.Fatalf("%d queries over %d keys: strided inputs declined", tc.queries, tc.keys)
				}
				if err := requireExact(fmt.Sprintf("%d queries over %d keys", tc.queries, tc.keys), got, want); err != nil {
					t.Fatal(err)
				}
				// Partial sums, their statistics and the output; copying K and V
				// would add twice the window.
				rows := 24 * tc.queries
				_, parts := relativeSplit(tc.queries, relativeAttentionVisible(k, tc.window), 3)
				outputs := rows*parts*(128*4+8) + rows*128*4
				if extra := peak - before - outputs; extra >= k.NumBytes() {
					t.Fatalf("%d queries over %d keys allocated %d bytes beyond the outputs; window is %d bytes",
						tc.queries, tc.keys, extra, k.NumBytes())
				}
			})
		}
		// Token-major keys and values do not have contiguous rows. Every split
		// kernel reads them through their strides and agrees with the stock graph.
		mlx.Scoped(func() {
			q, k, v, table, sink := relativeAttentionTestInputs(4, 1031, 24, 8, 128, 1024)
			q = q.AsType(mlx.DTypeFloat32)
			tokenMajor := func(x *mlx.Array) *mlx.Array {
				return mlx.Contiguous(x.Transpose(0, 2, 1, 3), false).Transpose(0, 2, 1, 3)
			}
			want := stockRelativeAttention(q, k.AsType(mlx.DTypeFloat32), v.AsType(mlx.DTypeFloat32), table, sink, 1024, scale)
			parts := relativeAttentionParts()
			for name, kernel := range map[string]*mlx.Kernel{
				"per-key": relativeAttentionPart, "block": relativeAttentionBlockPart, "shared": relativeAttentionSharedPart,
			} {
				got := relativeAttentionSplitMerge(kernel, parts, q, tokenMajor(k), tokenMajor(v), table, sink, 1024, scale)
				if got == nil {
					t.Fatalf("%s kernel declined token-major keys", name)
				}
				if err := requireStockAttention(name+" kernel, token-major keys", got, want, kernel, parts, 1031, miniSharing, relativeAttentionFP32Tol); err != nil {
					t.Fatal(err)
				}
			}
			got := relativePositionAttention(q, tokenMajor(k), v, table, sink, 1024, scale)
			if got == nil {
				t.Fatal("eligible shape declined")
			}
			if err := requireStockAttention("token-major keys", got, want, nil, 0, 1031, miniSharing, relativeAttentionFP32Tol); err != nil {
				t.Fatal(err)
			}
		})
	})
}

// Folding the output gate into the merge must give the same BF16 bits as the
// separate merge and a graph gate (tolerance zero), for one and two requests of
// every short width, with the gate read through a column view. The gates run
// through every BF16 bit pattern across the cases.
func TestRelativeAttentionGatedMatchesSeparateGate(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if relativeAttentionParts() == 0 {
			t.Skip("requires an Apple GPU")
		}
		const heads, kvHeads, width = 24, 8, 128
		scale := float32(1 / math.Sqrt(width))
		pattern, covered := uint16(0), 0
		// The last pair of histories straddles a kernel or partition-count
		// change on devices whose split follows the history length; each
		// request must still match its own separate merge.
		for _, lengths := range [][4]int{{37, 300, 811, 129}, {1031, 1098, 1500, 1040}, {3000, 5000, 4500, 6000}} {
			for _, window := range []int{1024, 0} {
				for _, requests := range []int{1, 2, 3, 4} {
					for _, queries := range []int{1, 3, 4, 8} {
						mlx.Scoped(func() {
							label := fmt.Sprintf("histories %v, window %d, %d requests, %d queries", lengths, window, requests, queries)
							var q, k, v, table, sink, separate []*mlx.Array
							for r := range requests {
								rq, rk, rv, rt, rs := relativeAttentionTestInputs(queries, lengths[r], heads, kvHeads, width, 1024)
								rq = rq.AsType(mlx.DTypeFloat32)
								q, k, v, table, sink = append(q, rq), append(k, rk), append(v, rv), append(table, rt), append(sink, rs)
								attended := relativePositionAttention(rq, rk, rv, rt, rs, window, scale)
								if attended == nil {
									t.Fatalf("%s: separate merge declined", label)
								}
								separate = append(separate, attended.Transpose(0, 2, 1, 3).Reshape(1, queries, heads*width))
							}
							bits := make([]uint16, requests*queries*heads*width)
							for i := range bits {
								bits[i] = pattern
								pattern++
							}
							gate := mlx.FromValues(bits, requests, queries, heads*width).View(mlx.DTypeBFloat16)
							// Read the gate as a column view of a wider projection.
							pad := func(n int) *mlx.Array { return mlx.Zeros(mlx.DTypeBFloat16, requests, queries, n) }
							gate = mlx.Concatenate([]*mlx.Array{pad(72), gate, pad(128)}, 2).Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(72, 72+heads*width))
							want := mlx.Mul(mlx.Concatenate(separate, 0), gate.AsType(mlx.DTypeFloat32).Sigmoid()).AsType(mlx.DTypeBFloat16)
							got := relativePositionAttentionGated(q, k, v, table, sink, gate, window, scale)
							if got == nil {
								t.Fatalf("%s: gated merge declined", label)
							}
							gotBits := mlx.Contiguous(got.View(mlx.DTypeUint16).AsType(mlx.DTypeInt32), false).Ints()
							wantBits := mlx.Contiguous(want.View(mlx.DTypeUint16).AsType(mlx.DTypeInt32), false).Ints()
							if len(gotBits) != len(wantBits) {
								t.Fatalf("%s: %d values, want %d", label, len(gotBits), len(wantBits))
							}
							for i := range wantBits {
								if gotBits[i] != wantBits[i] {
									t.Fatalf("%s: value %d is %#04x, want %#04x", label, i, gotBits[i], wantBits[i])
								}
							}
							covered += len(wantBits)
						})
					}
				}
			}
		}
		if covered < 1<<16 {
			t.Fatalf("covered only %d gate values", covered)
		}
		q, k, v, table, sink := relativeAttentionTestInputs(4, 1031, heads, kvHeads, width, 1024)
		q = q.AsType(mlx.DTypeFloat32)
		one := func(x *mlx.Array) []*mlx.Array { return []*mlx.Array{x} }
		gate := mlx.Zeros(mlx.DTypeBFloat16, 1, 4, heads*width)
		for _, tc := range []struct {
			name                 string
			q, k, v, table, sink []*mlx.Array
			gate                 *mlx.Array
		}{
			{"FP32 gate", one(q), one(k), one(v), one(table), one(sink), gate.AsType(mlx.DTypeFloat32)},
			{"narrow gate", one(q), one(k), one(v), one(table), one(sink), gate.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, heads*width-128))},
			{"five requests", []*mlx.Array{q, q, q, q, q}, []*mlx.Array{k, k, k, k, k}, []*mlx.Array{v, v, v, v, v}, []*mlx.Array{table, table, table, table, table}, []*mlx.Array{sink, sink, sink, sink, sink}, mlx.Zeros(mlx.DTypeBFloat16, 5, 4, heads*width)},
		} {
			if relativePositionAttentionGated(tc.q, tc.k, tc.v, tc.table, tc.sink, tc.gate, 0, scale) != nil {
				t.Fatalf("%s unexpectedly launched", tc.name)
			}
		}
	})
}

// Small's six heads per KV head through the gated merge: two requests whose
// histories take different partition counts on Ultra GPUs each match their
// separate merge and gate bit for bit.
func TestRelativeAttentionGatedWideHeadGroups(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if relativeAttentionParts() == 0 {
			t.Skip("requires an Apple GPU")
		}
		const heads, kvHeads, width = smallHeads, inkling2KVHeads, 128
		lengths := [2]int{10000, 20000}
		if kernel, _ := relativeSplit(1, lengths[0], heads/kvHeads); kernel == nil {
			t.Skip("this GPU declines six heads per KV head")
		}
		scale := float32(1 / math.Sqrt(width))
		for _, window := range []int{1024, 0} {
			for _, queries := range []int{1, 4} {
				mlx.Scoped(func() {
					label := fmt.Sprintf("window %d, %d queries", window, queries)
					var q, k, v, table, sink, separate []*mlx.Array
					for _, history := range lengths {
						rq, rk, rv, rt, rs := relativeAttentionTestInputs(queries, history, heads, kvHeads, width, 1024)
						rq = rq.AsType(mlx.DTypeFloat32)
						q, k, v, table, sink = append(q, rq), append(k, rk), append(v, rv), append(table, rt), append(sink, rs)
						attended := relativePositionAttention(rq, rk, rv, rt, rs, window, scale)
						if attended == nil {
							t.Fatalf("%s: separate merge declined at %d keys", label, history)
						}
						separate = append(separate, attended.Transpose(0, 2, 1, 3).Reshape(1, queries, heads*width))
					}
					bits := make([]uint16, len(lengths)*queries*heads*width)
					for i := range bits {
						bits[i] = uint16(i * 40503)
					}
					gate := mlx.FromValues(bits, len(lengths), queries, heads*width).View(mlx.DTypeBFloat16)
					want := mlx.Mul(mlx.Concatenate(separate, 0), gate.AsType(mlx.DTypeFloat32).Sigmoid()).AsType(mlx.DTypeBFloat16)
					got := relativePositionAttentionGated(q, k, v, table, sink, gate, window, scale)
					if got == nil {
						t.Fatalf("%s: gated merge declined", label)
					}
					gotBits := mlx.Contiguous(got.View(mlx.DTypeUint16).AsType(mlx.DTypeInt32), false).Ints()
					wantBits := mlx.Contiguous(want.View(mlx.DTypeUint16).AsType(mlx.DTypeInt32), false).Ints()
					if len(gotBits) != len(wantBits) {
						t.Fatalf("%s: %d values, want %d", label, len(gotBits), len(wantBits))
					}
					for i := range wantBits {
						if gotBits[i] != wantBits[i] {
							t.Fatalf("%s: value %d is %#04x, want %#04x", label, i, gotBits[i], wantBits[i])
						}
					}
				})
			}
		}
	})
}

func TestRelativeAttentionHeadGroups(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if relativeAttentionParts() == 0 {
			t.Skip("requires an Apple GPU")
		}
		for _, tc := range []struct{ queries, heads, kvHeads, distances, window int }{
			{1, 4, 4, 1, 0},
			{3, 8, 2, 73, 1061},
			{8, 6, 2, 1600, 1200},
		} {
			mlx.Scoped(func() {
				q, k, v, table, sink := relativeAttentionTestInputs(tc.queries, 1243, tc.heads, tc.kvHeads, 128, tc.distances)
				scale := float32(1 / math.Sqrt(128))
				got := relativePositionAttention(q, k, v, table, sink, tc.window, scale)
				if got == nil {
					t.Fatal("eligible head group declined")
				}
				want := stockRelativeAttention(q, k, v, table, sink, tc.window, scale)
				kernel, parts := relativeSplit(tc.queries, relativeAttentionVisible(k, tc.window), tc.heads/tc.kvHeads)
				label := fmt.Sprintf("heads %d/%d, queries %d, distances %d, window %d", tc.heads, tc.kvHeads, tc.queries, tc.distances, tc.window)
				if err := requireStockAttention(label, got, want, kernel, parts, relativeAttentionVisible(k, tc.window), tc.heads/tc.kvHeads, relativeAttentionBF16Tol); err != nil {
					t.Fatal(err)
				}
			})
		}
	})
}

func TestRelativeAttentionRejectsIncompatibleShapes(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		q, k, v, table, sink := relativeAttentionTestInputs(3, 1027, 6, 2, 128, 31)
		shortHeads := func(x *mlx.Array, heads int) *mlx.Array {
			return x.Slice(mlx.Slice(), mlx.Slice(0, heads), mlx.Slice(), mlx.Slice())
		}
		emptyDistances := table.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, 0))
		for _, tc := range []struct {
			name                 string
			q, k, v, table, sink *mlx.Array
			window               int
		}{
			{"ungrouped heads", shortHeads(q, 5), k, v, shortHeads(table, 5), shortHeads(sink, 5), 0},
			{"wrong value heads", q, k, shortHeads(v, 1), table, sink, 0},
			{"wrong table heads", q, k, v, shortHeads(table, 3), sink, 0},
			{"missing distances", q, k, v, emptyDistances, sink, 0},
			{"negative window", q, k, v, table, sink, -1},
		} {
			if relativePositionAttention(tc.q, tc.k, tc.v, tc.table, tc.sink, tc.window, 0.125) != nil {
				t.Fatalf("%s unexpectedly launched", tc.name)
			}
		}
	})
}

func stockRelativeAttention(q, k, v, table, sink *mlx.Array, window int, scale float32) *mlx.Array {
	keys, rows := k.Dim(2), q.Dim(2)
	rowSlice := func(x *mlx.Array, row int) *mlx.Array {
		return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(row, row+1), mlx.Slice())
	}
	var out []*mlx.Array
	for row := range rows {
		end := keys - rows + row + 1
		begin := 0
		if window > 0 {
			begin = max(0, end-window)
		}
		distance := mlx.Arange(float64(end-begin-1), -1, -1, mlx.DTypeInt32)
		positions := mlx.Clip(distance, mlx.FromValue(0), mlx.FromValue(table.Dim(3)-1))
		bias := rowSlice(table, row).TakeAlongAxis(positions.Reshape(1, 1, 1, end-begin), -1).AsType(mlx.DTypeFloat32)
		bias = mlx.Where(positions.Equal(distance), bias, mlx.FromValue(float32(0)))
		mask := bias.Subtract(rowSlice(sink, row).AsType(mlx.DTypeFloat32)).AsType(q.DType())
		rowK := k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(begin, end), mlx.Slice())
		rowV := v.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(begin, end), mlx.Slice())
		out = append(out, mlx.FastScaledDotProductAttentionWithSinks(rowSlice(q, row), rowK, rowV, scale,
			mlx.FastSDPANoWindow, "", mask, mlx.Zeros(q.DType(), q.Dim(1))))
	}
	return mlx.Concatenate(out, 2)
}

// Query heads over Inkling 2's KV heads, and the heads sharing each KV head.
const (
	miniHeads, smallHeads, inkling2KVHeads = 24, 48, 8
	miniSharing, smallSharing              = miniHeads / inkling2KVHeads, smallHeads / inkling2KVHeads
)

// mlxTwoPassKeys is where MLX's vector SDPA starts splitting a query's keys
// into partitions on Ultra and Pro/Max GPUs; shorter histories take one pass.
const mlxTwoPassKeys = 1024

func relativeAttentionTestInputs(queries, keys, heads, kvHeads, width, distances int) (q, k, v, table, sink *mlx.Array) {
	// Leave unused capacity on both sides of each head's visible cache. The
	// logical sequence length differs from the physical head stride.
	history := func(stride, modulus int) *mlx.Array {
		raw := patternArray(mlx.DTypeBFloat16, []int{1, kvHeads, keys + 19, width}, 0, 0.015625, stride, modulus)
		return raw.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(5, 5+keys), mlx.Slice())
	}
	q = patternArray(mlx.DTypeBFloat16, []int{1, heads, queries, width}, 0, 0.03125, 7, 71)
	table = patternArray(mlx.DTypeBFloat16, []int{1, heads, queries, distances}, 0, 0.0078125, 9, 127)
	sink = patternArray(mlx.DTypeBFloat16, []int{1, heads, queries, 1}, 0, 0.1, 13, 67)
	return q, history(17, 79), history(31, 113), table, sink
}

func BenchmarkRelativePositionAttentionEager(b *testing.B) {
	benchmarkRelativeAttention(b, stockRelativeAttention)
}

func BenchmarkRelativePositionAttentionKernel(b *testing.B) {
	benchmarkRelativeAttention(b, relativePositionAttention)
}

func benchmarkRelativeAttention(b *testing.B, attend func(q, k, v, table, sink *mlx.Array, window int, scale float32) *mlx.Array) {
	thread := mlxtest.Worker(b)
	var supported bool
	if err := thread.Do(b.Context(), func() error {
		supported = relativeAttentionParts() != 0
		return nil
	}); err != nil {
		b.Fatal(err)
	}
	if !supported {
		b.Skip("requires an Apple GPU")
	}
	// The eager arm evaluates native vector SDPA separately for each query.
	// The checkpoint's full serving route is measured by the model benchmark.
	for _, width := range []int{1, 8} {
		for _, tc := range []struct {
			name         string
			keys, window int
		}{
			{"local", 1024 + width - 1, 1024}, {"global", 3484, 0},
		} {
			b.Run(fmt.Sprintf("%s/width%d", tc.name, width), func(b *testing.B) {
				err := thread.Do(b.Context(), func() error {
					var launchErr error
					mlx.Scoped(func() {
						q, k, v, table, sink := relativeAttentionTestInputs(width, tc.keys, 24, 8, 128, 1024)
						mlx.Eval(q, k, v, table, sink)
						run := func() *mlx.Array { return attend(q, k, v, table, sink, tc.window, float32(1/math.Sqrt(128))) }
						warm := run()
						if warm == nil {
							launchErr = fmt.Errorf("attention declined the %s inputs", tc.name)
							return
						}
						mlx.Eval(warm)
						b.ResetTimer()
						for range b.N {
							mlx.Scoped(func() { mlx.Eval(run()) })
						}
						b.StopTimer()
					})
					return launchErr
				})
				if err != nil {
					b.Fatal(err)
				}
			})
		}
	}
}
