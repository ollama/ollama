package qwen4_exp

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// qsaSelectCase is one selection shape: a chunk of L queries over a history
// of blocks compressed blocks, with the model's four indexer heads.
type qsaSelectCase struct {
	name    string
	batch   int
	offsets []int32
	L       int
	blocks  int
	heads   int
	// alphabet zero uses continuous gaussian scores; any other value draws
	// scores from a small lattice so exact ties are common.
	alphabet float64
	// bf16 rounds the drawn scores to bf16, as the model's real inputs are.
	bf16 bool
	// nanRate is the chance each head score is NaN.
	nanRate float64
}

// qsaSelectScores draws the raw per-head score tensor [B, heads, L, blocks]
// and the query ends the case describes.
func qsaSelectScores(tc qsaSelectCase, random *rand.Rand) (scores4, ends *mlx.Array) {
	values := make([]float32, tc.batch*tc.heads*tc.L*tc.blocks)
	for i := range values {
		switch {
		case tc.alphabet == 0:
			values[i] = float32(random.NormFloat64())
		case tc.bf16:
			values[i] = float32(random.IntN(64) / 8.0)
		default:
			values[i] = float32(tc.alphabet) * float32(random.IntN(5))
		}
		if tc.nanRate > 0 && random.Float64() < tc.nanRate {
			values[i] = float32(math.NaN())
		}
	}
	scores4 = mlx.FromValues(values, tc.batch, tc.heads, tc.L, tc.blocks)
	if tc.bf16 {
		scores4 = scores4.AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32)
	}
	endValues := make([]int32, tc.batch*tc.L)
	for b := range tc.batch {
		for p := range tc.L {
			endValues[b*tc.L+p] = tc.offsets[b] + int32(p) + 1
		}
	}
	ends = mlx.FromValues(endValues, tc.batch, tc.L)
	return scores4, ends
}

// qsaSelectStock reproduces the graph path the kernel replaces: the head
// reduction, the visibility mask and Argpartition's full sort.
func qsaSelectStock(scores4, ends *mlx.Array, selectedCount, ratio int) *mlx.Array {
	B, L := scores4.Dim(0), scores4.Dim(2)
	blocks := scores4.Dim(3)
	blockIDs := mlx.Reshape(mlx.Arange(0, float64(blocks), 1, mlx.DTypeInt32), 1, 1, int32(blocks))
	visible := mlx.ExpandDims(ends, -1)
	visibleBlocks := mlx.FloorDivideScalar(visible, int32(ratio))
	fill := mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, B, L, blocks), -float32(math.MaxFloat32))
	invalid := mlx.AddScalar(mlx.Zeros(mlx.DTypeInt32, B, L, selectedCount), -1)

	reduced := mlx.DivScalar(mlx.Sum(mlx.ReLU(scores4), 1, false), float32(math.Sqrt(128)))
	masked := mlx.Where(blockIDs.Less(visibleBlocks), reduced, fill)
	partitioned := mlx.Argpartition(mlx.Neg(masked), selectedCount-1, -1)
	selected := partitioned.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, selectedCount))
	return mlx.Where(selected.Less(visibleBlocks), selected, invalid).AsType(mlx.DTypeInt32)
}

// TestQSASelectBlocksMatchesStock checks the fused selection against the
// graph path element for element: the selected set and its order are exact,
// including queries that cannot see a full budget of blocks, exact score
// ties, bf16-valued scores like the model's real inputs, and NaN head scores,
// which the stock sort ranks below every other block, even when it has to
// select them.
func TestQSASelectBlocksMatchesStock(t *testing.T) {
	for _, tc := range []qsaSelectCase{
		{name: "continuous", batch: 1, offsets: []int32{3000}, L: 32, blocks: 1024, heads: 4},
		{name: "short_history", batch: 1, offsets: []int32{64}, L: 24, blocks: 1024, heads: 4},
		{name: "just_over_budget", batch: 1, offsets: []int32{2600}, L: 16, blocks: 513, heads: 4},
		{name: "batched", batch: 2, offsets: []int32{0, 900}, L: 24, blocks: 2048, heads: 4},
		{name: "capacity", batch: 1, offsets: []int32{30000}, L: 24, blocks: 8192, heads: 4},
		{name: "one_head", batch: 1, offsets: []int32{1200}, L: 16, blocks: 1024, heads: 1},
		{name: "tied", batch: 1, offsets: []int32{2600}, L: 16, blocks: 1024, heads: 4, alphabet: 0.5},
		{name: "bf16_scores", batch: 1, offsets: []int32{2600}, L: 16, blocks: 2048, heads: 4, bf16: true},
		{name: "nan_scores", batch: 1, offsets: []int32{2600}, L: 16, blocks: 1024, heads: 4, alphabet: 0.5, nanRate: 0.01},
		{name: "mostly_nan", batch: 1, offsets: []int32{2400}, L: 16, blocks: 1024, heads: 4, nanRate: 0.5},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			if !mlx.MetalIsAvailable() {
				t.Skip("Metal unavailable")
			}
			random := rand.New(rand.NewPCG(uint64(tc.L)*3+1, uint64(tc.blocks)))
			mlx.Scoped(func() {
				scores4, ends := qsaSelectScores(tc, random)
				mlx.Eval(scores4, ends)
				got := qsaSelectBlocks(scores4, ends, qsaSelectTopK, 4, float32(math.Sqrt(128)))
				if got == nil {
					t.Fatalf("%s: select kernel declined the shape", tc.name)
				}
				want := qsaSelectStock(scores4, ends, qsaSelectTopK, 4)
				mlx.Eval(got, want)
				gv, wv := got.Ints(), want.Ints()
				if len(gv) != len(wv) {
					t.Fatalf("%s: length %d, want %d", tc.name, len(gv), len(wv))
				}
				diff := 0
				for i := range wv {
					if gv[i] != wv[i] {
						diff++
						if diff <= 3 {
							t.Errorf("%s[%d] = %d, want %d", tc.name, i, gv[i], wv[i])
						}
					}
				}
				if diff > 0 {
					t.Fatalf("%s: %d/%d selected entries differ", tc.name, diff, len(wv))
				}
			})
		})
	}
}

// TestQSASelectBlocksWired checks the model path end to end: the fused
// selection engages for budget-width selections and declines for others,
// and the wiring through qsaLogicalBlocks matches the stock graph.
func TestQSASelectBlocksWired(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(17, 19))
		mlx.Scoped(func() {
			const L, blocks = 32, 1200
			values := make([]float32, 4*L*blocks)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			scores4 := mlx.FromValues(values, 1, 4, L, blocks)
			ends := make([]int32, L)
			for p := range ends {
				ends[p] = int32(2800 + p + 1)
			}
			queryEnds := mlx.FromValues(ends, 1, L)
			mlx.Eval(scores4, queryEnds)

			// The model's budget: selection width 512 over 1200 blocks.
			cfg := &Config{IndexerBudget: 2048, IndexerCompressRatio: 4, IndexerHeadDim: 128}
			b := &batch.Batch{SeqOffsets: []int32{2800}}
			got, gotEnds := qsaLogicalBlocks(scores4, b, int32(blocks*4), cfg)
			if got == nil {
				t.Fatal("qsaLogicalBlocks returned no selection")
			}
			want := qsaSelectStock(scores4, queryEnds, qsaSelectTopK, 4)
			mlx.Eval(got, want)
			if !slices.Equal(got.Ints(), want.Ints()) {
				t.Fatal("wired selection differs from the stock graph")
			}
			if !slices.Equal(gotEnds.Ints(), queryEnds.Ints()) {
				t.Fatal("wired query ends differ")
			}

			// The capacity buckets: the narrow variant covers short histories,
			// the wide one long histories, and histories between the narrow
			// capacity and the wide start keep the stock path.
			for _, c := range []struct{ blocks, want int }{
				{600, 8}, {2048, 8}, {2400, 0}, {4096, 32}, {8192, 32},
			} {
				if got := qsaSelectKeysFor(c.blocks); got != c.want {
					t.Fatalf("qsaSelectKeysFor(%d) = %d, want %d", c.blocks, got, c.want)
				}
			}

			// A different selection width must decline the fused kernel and
			// still produce the stock selection.
			narrow := &Config{IndexerBudget: 32, IndexerCompressRatio: 4}
			if fused := qsaSelectBlocks(scores4, queryEnds, 8, 4, float32(math.Sqrt(128))); fused != nil {
				t.Fatal("select kernel took a non-budget selection width")
			}
			got, _ = qsaLogicalBlocks(scores4, b, int32(blocks*4), narrow)
			mlx.Eval(got)
			for _, id := range got.Ints() {
				if id < -1 || id >= int32(blocks) {
					t.Fatalf("narrow selection produced block %d", id)
				}
			}
		})
	})
}

// TestQSASelectBlocksFallback swaps in a kernel with no backend source,
// which must make the fused path decline and leave the selection on the
// graph path.
func TestQSASelectBlocksFallback(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		real := qsaSelectKernel
		qsaSelectKernel = mlx.NewKernel(mlx.KernelSpec{
			Name:    "qwen4_exp_qsa_select_nosource",
			Inputs:  real.Spec().Inputs,
			Outputs: real.Spec().Outputs,
			Strided: true,
			// A kernel with no backend source declines the launch, which
			// must leave the selection on the stock graph.
		})
		defer func() { qsaSelectKernel = real }()

		random := rand.New(rand.NewPCG(23, 29))
		mlx.Scoped(func() {
			tc := qsaSelectCase{name: "fallback", batch: 1, offsets: []int32{2600}, L: 16, blocks: 1024, heads: 4}
			scores4, ends := qsaSelectScores(tc, random)
			mlx.Eval(scores4, ends)
			if got := qsaSelectBlocks(scores4, ends, qsaSelectTopK, 4, float32(math.Sqrt(128))); got != nil {
				t.Fatal("select kernel did not decline a sourceless spec")
			}
			want := qsaSelectStock(scores4, ends, qsaSelectTopK, 4)
			cfg := &Config{IndexerBudget: 2048, IndexerCompressRatio: 4, IndexerHeadDim: 128}
			b := &batch.Batch{SeqOffsets: []int32{2600}}
			got, _ := qsaLogicalBlocks(scores4, b, int32(tc.blocks*4), cfg)
			mlx.Eval(got, want)
			if !slices.Equal(got.Ints(), want.Ints()) {
				t.Fatal("fallback selection differs from the stock graph")
			}
		})
	})
}

// TestQSASelectBlocksPadTail exercises the -1 tail: queries whose visible
// blocks fall short of the selection width keep pad slots the stock path
// would mark invalid.
func TestQSASelectBlocksPadTail(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(31, 37))
		mlx.Scoped(func() {
			// One query seeing eight of a thousand blocks: eight real
			// selections and a -1 tail, in stock order.
			const L, blocks = 1, 1000
			values := make([]float32, 4*L*blocks)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			scores4 := mlx.FromValues(values, 1, 4, L, blocks)
			ends := mlx.FromValues([]int32{32}, 1, L)
			mlx.Eval(scores4, ends)
			got := qsaSelectBlocks(scores4, ends, qsaSelectTopK, 4, float32(math.Sqrt(128)))
			if got == nil {
				t.Fatal("select kernel declined the shape")
			}
			want := qsaSelectStock(scores4, ends, qsaSelectTopK, 4)
			mlx.Eval(got, want)
			gv, wv := got.Ints(), want.Ints()
			if !slices.Equal(gv, wv) {
				t.Fatalf("pad-tail selection differs: got %v..., want %v...", gv[:16], wv[:16])
			}
			valid := 0
			for _, id := range gv {
				if id >= 0 {
					valid++
				}
			}
			if valid != 8 {
				t.Fatalf("visible selections = %d, want 8", valid)
			}
		})
	})
}
