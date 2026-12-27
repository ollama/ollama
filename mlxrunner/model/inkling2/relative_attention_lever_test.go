package inkling2

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// leverUniform returns pseudo-uniform [0, 1) values for the parity checks
// below: those compare launch configs against each other bit for bit, so
// the inputs need varied mantissas, not any particular distribution. Each
// call site passes its own seed so the inputs stay independent.
func leverUniform(seed uint64, dims ...int) *mlx.Array {
	size := 1
	for _, d := range dims {
		size *= d
	}
	r := rand.New(rand.NewPCG(seed, seed))
	values := make([]float32, size)
	for i := range values {
		values[i] = r.Float32()
	}
	return mlx.FromValues(values, dims...)
}

func checkPrologueOutputs(t *mlxtest.T, label string, got, want []*mlx.Array) {
	t.Helper()
	names := [...]string{"q", "k", "v", "table", "sink"}
	counts := mlx.ScopedEval(func() []*mlx.Array {
		counts := make([]*mlx.Array, len(names))
		for i, name := range names {
			if got[i].Size() != want[i].Size() {
				t.Fatalf("%s %s length = %d, want %d", label, name, got[i].Size(), want[i].Size())
			}
			counts[i] = mismatchCount(mlx.Contiguous(got[i], false), mlx.Contiguous(want[i], false))
		}
		return counts
	})
	for i, count := range counts {
		if count.Int() != 0 {
			t.Error(firstMismatch(label+" "+names[i], got[i], want[i]))
		}
	}
}

// TestRelativePrologueConfigsExact checks the prologue's launch shapes
// against each other bit for bit: every (row, head, token) pair computes the
// same reductions in the same order however its SIMD groups are arranged,
// with one or several groups per pair and any threadgroup size, and the
// FP32 projection copy reads the same values as BF16. Decode and verify
// blocks of 1 to 8 tokens, launches past every pair-count threshold of the
// layout plan, token counts that leave a partial last threadgroup, two batch
// rows, both table widths, with and without the per-token temperature.
func TestRelativePrologueConfigsExact(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		const heads, kvHeads, width, relDim = 24, 8, 128, 16
		stride := heads*(2*width+relDim+1) + 2*kvHeads*width
		type shape struct{ rows, tokens, distances int }
		var shapes []shape
		// At 24 heads the plan's 96, 192, 384 and 1536 pair limits fall at 4,
		// 8, 16 and 64 tokens; these straddle each.
		for _, tokens := range []int{1, 4, 5, 8, 9, 17, 33, 100} {
			shapes = append(shapes, shape{1, tokens, 1024})
		}
		shapes = append(shapes, shape{1, 5, 128}, shape{2, 3, 1024}, shape{2, 33, 1024})
		configs := [][2]int{{8, 1}, {1, 1}, {32, 1}, {2, 2}, {4, 4}, {8, 2}, {8, 8}, {16, 8}, {12, 4}, {0, 0}}
		checked := 0
		for _, s := range shapes {
			for _, withTau := range []bool{false, true} {
				mlx.Scoped(func() {
					source := leverUniform(1, s.rows, s.tokens, stride).AsType(mlx.DTypeBFloat16)
					k := leverUniform(2, s.rows, s.tokens, kvHeads*width).AsType(mlx.DTypeBFloat16)
					v := leverUniform(3, s.rows, s.tokens, kvHeads*width).AsType(mlx.DTypeBFloat16)
					queryScale := leverUniform(4, heads*width)
					relativeScale := leverUniform(5, heads*relDim)
					projection := leverUniform(6, relDim, s.distances).AsType(mlx.DTypeBFloat16)
					var tau *mlx.Array
					if withTau {
						tau = leverUniform(7, s.rows, s.tokens)
						mlx.Eval(tau)
					}
					mlx.Eval(source, k, v, queryScale, relativeScale, projection)
					want := make([]*mlx.Array, 5)
					want[0], want[1], want[2], want[3], want[4] = relativeAttentionInputsLaunch(8, 1, false, source, k, v, queryScale, relativeScale,
						projection, tau, heads, kvHeads, 22.627417, 8.0, 1e-6)
					if want[0] == nil {
						t.Fatalf("%+v tau=%v: reference config declined", s, withTau)
					}
					mlx.Eval(want...)
					wide := projection.AsType(mlx.DTypeFloat32)
					mlx.Eval(wide)
					for _, c := range configs {
						groups, split := c[0], c[1]
						got := make([]*mlx.Array, 5)
						proj := projection
						if checked%2 == 1 {
							proj = wide
						}
						got[0], got[1], got[2], got[3], got[4] = relativeAttentionInputsLaunch(groups, split, false, source, k, v, queryScale, relativeScale,
							proj, tau, heads, kvHeads, 22.627417, 8.0, 1e-6)
						if got[0] == nil {
							t.Fatalf("%+v tau=%v config=%v: declined", s, withTau, c)
						}
						label := fmt.Sprintf("rows=%d tokens=%d distances=%d tau=%v config=%v", s.rows, s.tokens, s.distances, withTau, c)
						checkPrologueOutputs(t, label, got, want)
						checked++
					}
				})
			}
		}
	})
}

// TestRelativePrefillTileRowsExact checks the prefill core's query tile
// heights against the 16-row launch bit for bit at Inkling shapes and edge
// shapes: the tile height only changes how many rows a threadgroup covers.
func TestRelativePrefillTileRowsExact(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
			t.Skip("requires Metal tensor ops")
		}
		const scale = 0.08838834624319813
		check := func(queries, keys, window int) {
			for _, c := range []struct{ rows, heads int }{{24, miniHeads}, {32, miniHeads}, {24, smallHeads}, {32, smallHeads}} {
				rows := c.rows
				mlx.Scoped(func() {
					q, k, v, table, sink := relativeAttentionTestInputs(queries+3, keys, c.heads, inkling2KVHeads, 128, 1024)
					q = q.AsType(mlx.DTypeFloat32)
					crop := func(x *mlx.Array) *mlx.Array {
						return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(3, queries+3), mlx.Slice())
					}
					q, table, sink = crop(q), crop(table), crop(sink)
					want := relativeAttentionPrefillRows(16, q, k, v, table, sink, 0, window, scale)
					got := relativeAttentionPrefillRows(rows, q, k, v, table, sink, 0, window, scale)
					if want == nil || got == nil {
						t.Fatalf("heads %d rows %d queries %d keys %d window %d: want=%v got=%v", c.heads, rows, queries, keys, window, want != nil, got != nil)
					}
					if err := requireExact("wide tile", mlx.Contiguous(got, false), mlx.Contiguous(want, false)); err != nil {
						t.Errorf("heads %d rows %d queries %d keys %d window %d: %v", c.heads, rows, queries, keys, window, err)
					}
				})
			}
		}
		relativePrefillTileShapes(check)
	})
}

// TestRelativePrefillChainExact checks the prefill core split into launches
// over key ranges against one launch bit for bit: 16 and 32 row tiles, the
// table and inline bias, a leading partial block, partial query tiles, query
// tiles whose newest block is below the top launch's range, launch sizes
// that divide the blocks evenly or leave a partial top launch, the default
// launch size, and inputs that are strided views. Each full-history call
// declines without the part kernel; a window shorter than the history does not.
func TestRelativePrefillChainExact(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
			t.Skip("requires Metal tensor ops")
		}
		const heads, kvHeads, width, relDim, distances = miniHeads, inkling2KVHeads, 128, 16, 1024
		const scale = 0.08838834624319813
		projection := leverUniform(20, relDim, distances).AsType(mlx.DTypeBFloat16)
		projectionT := transposedPositionProjection(projection)
		mlx.Eval(projection, projectionT)
		part, unavailable := relativeAttentionBF16ProbabilitiesPart, unavailableKernel()
		defer func() { relativeAttentionBF16ProbabilitiesPart = part }()
		cut := func(a *mlx.Array, n int) *mlx.Array {
			return a.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
		}
		// spare rows are cut from the end of every input, leaving strided views.
		for _, c := range []struct{ queries, keys, firstKey, window, spare int }{
			{40, 1000, 0, 1000, 0},
			{40, 1000, 61, 1000, 0},
			{300, 1300, 0, 1800, 0},
			{130, 1024, 0, 1024, 0},
			{1000, 1100, 7, 1100, 0},
			{96, 1280, 0, 1280, 9},
			{40, relativePrefillLaunchKeys + 128, 0, relativePrefillLaunchKeys + 128, 0},
			{40, relativePrefillLaunchKeys + 128, 0, inkling2Window, 0},
		} {
			for _, inline := range []bool{false, true} {
				for _, rows := range []int{16, 32} {
					mlx.Scoped(func() {
						q := cut(leverUniform(21, 1, heads, c.queries+c.spare, width), c.queries)
						k := cut(leverUniform(22, 1, kvHeads, c.keys+c.spare, width).AsType(mlx.DTypeBFloat16), c.keys)
						v := cut(leverUniform(23, 1, kvHeads, c.keys+c.spare, width).AsType(mlx.DTypeBFloat16), c.keys)
						profile := mlx.MulScalar(leverUniform(24, 1, heads, c.queries+c.spare, relDim), 4).AsType(mlx.DTypeBFloat16)
						sink := cut(leverUniform(25, 1, heads, c.queries+c.spare, 1).AsType(mlx.DTypeBFloat16), c.queries)
						table, projT := cut(relativeTableFromProfile(profile, projection), c.queries), (*mlx.Array)(nil)
						if inline {
							table, projT = cut(profile, c.queries), projectionT
						}
						want := relativeAttentionPrefillCore(rows, 1<<30, inline, q, k, v, table, projT, sink, c.firstKey, c.window, scale)
						for _, launchKeys := range []int{0, 128, 384, 512} {
							if launchKeys == 0 && c.keys <= relativePrefillLaunchKeys {
								continue
							}
							got := relativeAttentionPrefillCore(rows, launchKeys, inline, q, k, v, table, projT, sink, c.firstKey, c.window, scale)
							label := fmt.Sprintf("%+v inline=%v rows=%d launch keys=%d", c, inline, rows, launchKeys)
							if want == nil || got == nil {
								t.Fatalf("%s: want=%v got=%v", label, want != nil, got != nil)
							}
							if err := requireExact(label, mlx.Contiguous(got, false), mlx.Contiguous(want, false)); err != nil {
								t.Error(err)
							}
							relativeAttentionBF16ProbabilitiesPart = unavailable
							chained := relativeAttentionPrefillCore(rows, launchKeys, inline, q, k, v, table, projT, sink, c.firstKey, c.window, scale) == nil
							relativeAttentionBF16ProbabilitiesPart = part
							if chained != (c.window >= c.keys) {
								t.Errorf("%s: chained=%v", label, chained)
							}
						}
					})
				}
			}
		}
	})
}

// relativePrefillTileShapes covers the prefill core's tiling cases at small
// sizes: a window inside the chunk, history past the window, the 1,024-key
// local window over a longer history, a full window whose distances clip past
// the table, and query counts that leave partial tiles of 16, 24 and 32 rows.
func relativePrefillTileShapes(check func(queries, keys, window int)) {
	check(96, 96, 64)
	check(100, 600, 128)
	check(130, 1300, 1024)
	check(64, 1300, 1300)
	check(130, 260, 260)
}

// TestRelativeProfileInlineBiasExact checks the inline relative bias bit for
// bit against the table path: the profile prologue's q, k, v and sink equal
// the table prologue's, its profile expands to the table the table prologue
// writes, and the core that recomputes the bias from the profile (16 and 32
// rows) equals the core reading that table, at Inkling shapes and tails.
func TestRelativeProfileInlineBiasExact(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		const kvHeads, width, relDim, distances = inkling2KVHeads, 128, 16, 1024
		for _, heads := range []int{miniHeads, smallHeads} {
			stride := heads*(2*width+relDim+1) + 2*kvHeads*width
			projection := leverUniform(8, relDim, distances).AsType(mlx.DTypeBFloat16)
			mlx.Eval(projection)
			for _, tokens := range []int{64, 100, 33, 9} {
				for _, withTau := range []bool{false, true} {
					mlx.Scoped(func() {
						source := leverUniform(9, 1, tokens, stride).AsType(mlx.DTypeBFloat16)
						k := leverUniform(10, 1, tokens, kvHeads*width).AsType(mlx.DTypeBFloat16)
						v := leverUniform(11, 1, tokens, kvHeads*width).AsType(mlx.DTypeBFloat16)
						queryScale := leverUniform(12, heads*width)
						relativeScale := leverUniform(13, heads*relDim)
						var tau *mlx.Array
						if withTau {
							tau = leverUniform(14, 1, tokens)
						}
						want := make([]*mlx.Array, 5)
						want[0], want[1], want[2], want[3], want[4] = relativeAttentionInputs(source, k, v, queryScale, relativeScale,
							projection, tau, heads, kvHeads, 22.627417, 8.0, 1e-6)
						got := make([]*mlx.Array, 5)
						got[0], got[1], got[2], got[3], got[4] = relativeAttentionProfile(source, k, v, queryScale, relativeScale,
							projection, tau, heads, kvHeads, 22.627417, 8.0, 1e-6)
						if want[0] == nil || got[0] == nil {
							t.Fatalf("tokens %d: table=%v profile=%v", tokens, want[0] != nil, got[0] != nil)
						}
						got[3] = relativeTableFromProfile(got[3], projection)
						checkPrologueOutputs(t, fmt.Sprintf("profile tokens=%d tau=%v", tokens, withTau), got, want)
					})
				}
			}
			if !mlx.HasMetalTensorOps() {
				continue
			}
			const scale = 0.08838834624319813
			projectionT := transposedPositionProjection(projection)
			check := func(queries, keys, window int) {
				for _, rows := range []int{16, 32} {
					mlx.Scoped(func() {
						q := leverUniform(15, 1, heads, queries, width)
						kk := leverUniform(16, 1, kvHeads, keys, width).AsType(mlx.DTypeBFloat16)
						vv := leverUniform(17, 1, kvHeads, keys, width).AsType(mlx.DTypeBFloat16)
						profile := mlx.MulScalar(leverUniform(18, 1, heads, queries, relDim), 4).AsType(mlx.DTypeBFloat16)
						sink := leverUniform(19, 1, heads, queries, 1).AsType(mlx.DTypeBFloat16)
						table := relativeTableFromProfile(profile, projection)
						want := relativeAttentionPrefillRows(16, q, kk, vv, table, sink, 0, window, scale)
						got := relativeAttentionPrefillCore(rows, 0, true, q, kk, vv, profile, projectionT, sink, 0, window, scale)
						if want == nil || got == nil {
							t.Fatalf("rows %d queries %d keys %d window %d: want=%v got=%v", rows, queries, keys, window, want != nil, got != nil)
						}
						if err := requireExact(fmt.Sprintf("inline rows=%d queries=%d keys=%d window=%d", rows, queries, keys, window),
							mlx.Contiguous(got, false), mlx.Contiguous(want, false)); err != nil {
							t.Error(err)
						}
					})
				}
			}
			relativePrefillTileShapes(check)
		}
	})
}
