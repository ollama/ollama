package qwen4_exp

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// qsaRangeCase is one sparse-attention shape: a chunk of L queries over a
// key history of keyLength tokens, with the model's head geometry.
type qsaRangeCase struct {
	name       string
	batch      int
	offsets    []int32
	L          int
	keyLength  int
	topK       int
	blockSize  int
	poolBlocks int
}

// qsaRangeInputs builds random test inputs: q [B, 16, L, 256] and a K/V
// history [B, 2, keyLength, 256] in BF16, and each query's distinct selected
// complete blocks — a shared per-band pool with per-position drift, so
// neighboring queries overlap like the trained indexer's selections. Slots
// past a query's visible blocks stay -1, as the model's selection leaves
// them.
func qsaRangeInputs(tc qsaRangeCase, random *rand.Rand) (q, k, v, blocks, ends *mlx.Array) {
	B := tc.batch
	heads, kvHeads, D := 16, 2, 256
	q = randomBF16(random, -1, B, heads, tc.L, D)
	k = randomBF16(random, -1, B, kvHeads, tc.keyLength, D)
	v = randomBF16(random, -1, B, kvHeads, tc.keyLength, D)

	pool := make([]int, tc.poolBlocks)
	for i := range pool {
		pool[i] = random.IntN(tc.keyLength / tc.blockSize)
	}
	selected := make([]int32, B*tc.L*tc.topK)
	endsV := make([]int32, B*tc.L)
	for b := range B {
		for p := range tc.L {
			end := tc.offsets[b] + int32(p) + 1
			endsV[b*tc.L+p] = end
			visible := int(end) / tc.blockSize
			chosen := map[int]struct{}{}
			for s := range tc.topK {
				idx := b*tc.L*tc.topK + p*tc.topK + s
				if s >= visible {
					selected[idx] = -1
					continue
				}
				// Alternate between the shared pool (which neighboring
				// queries also draw from) and a fresh block.
				block := pool[(p/8*tc.poolBlocks+s*3)%tc.poolBlocks]
				if s%2 == 0 || block >= visible {
					block = random.IntN(visible)
				}
				if _, dup := chosen[block]; dup || block >= visible {
					selected[idx] = -1
					continue
				}
				chosen[block] = struct{}{}
				selected[idx] = int32(block)
			}
		}
	}
	blocks = mlx.FromValues(selected, B, tc.L, tc.topK)
	ends = mlx.FromValues(endsV, B, tc.L)
	return q, k, v, blocks, ends
}

// requireQSARangeClose checks the range kernel against the reference
// attention output with a tolerance loose enough for the two paths' different
// online-softmax reduction orders at bf16.
func requireQSARangeClose(t *mlxtest.T, label string, got, want *mlx.Array) {
	t.Helper()
	gv, wv := bf16Floats(t, label, got, want)
	worst := 0.0
	for i := range wv {
		if d := math.Abs(float64(gv[i] - wv[i])); !(d <= math.Abs(float64(wv[i]))/16+4e-3) {
			t.Fatalf("%s[%d] = %v, want %v", label, i, gv[i], wv[i])
		}
		if d := math.Abs(float64(gv[i]-wv[i])) / (math.Abs(float64(wv[i])) + 1); d > worst {
			worst = d
		}
	}
	t.Logf("%s: worst relative delta %.2g", label, worst)
}

// qsaRangeTestWindow picks the bitset window a launch of the given history
// would compile, without the selection-density gate, so tests can force the
// kernel onto shapes the gate declines.
func qsaRangeTestWindow(keyLength, blockSize int) int {
	needed := (keyLength-1)/blockSize/32 + 1
	for _, window := range qsaRangeWordsBuckets {
		if needed <= window {
			return window
		}
	}
	return 0
}

// TestQSARangeAttentionMatchesExisting checks the range-walking kernel
// against the existing indexed-block attention at prefill shapes: chunks
// crossing the dense/sparse selection regimes, partial tiles, batched
// histories, and words-bucket boundaries. The walk itself is checked at
// every history length through the ungated launch; the gate's engage
// decision is checked against the selection density.
func TestQSARangeAttentionMatchesExisting(t *testing.T) {
	mlxtest.SkipHeavy(t)
	for _, tc := range []qsaRangeCase{
		{name: "dense_selection", batch: 1, offsets: []int32{0}, L: 24, keyLength: 24, topK: 8, blockSize: 4, poolBlocks: 16},
		{name: "sparse_short", batch: 1, offsets: []int32{0}, L: 24, keyLength: 2400, topK: 512, blockSize: 4, poolBlocks: 256},
		{name: "partial_tile", batch: 1, offsets: []int32{0}, L: 25, keyLength: 1024, topK: 64, blockSize: 4, poolBlocks: 64},
		{name: "bucket_edge", batch: 1, offsets: []int32{0}, L: 40, keyLength: 8196, topK: 128, blockSize: 4, poolBlocks: 128},
		{name: "batched", batch: 2, offsets: []int32{0, 700}, L: 32, keyLength: 768, topK: 96, blockSize: 4, poolBlocks: 96},
		{name: "prefill_band", batch: 1, offsets: []int32{2048}, L: 48, keyLength: 13000, topK: 512, blockSize: 4, poolBlocks: 384},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			if !mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
				t.Skip("requires Metal tensor ops")
			}
			random := rand.New(rand.NewPCG(uint64(tc.L), uint64(tc.keyLength)))
			mlx.Scoped(func() {
				q, k, v, blocks, ends := qsaRangeInputs(tc, random)
				scale := float32(1 / math.Sqrt(256))
				want := mlx.IndexedBlockScaledDotProductAttention(q, k, v, blocks, ends, tc.blockSize, scale)
				got := qsaRangeLaunch(q, k, v, blocks, ends, tc.keyLength, tc.blockSize, scale, qsaRangeTestWindow(tc.keyLength, tc.blockSize))
				if got == nil {
					t.Fatalf("%s: range kernel declined the shape", tc.name)
				}
				requireQSARangeClose(t, tc.name, got, want)

				// The gate must engage exactly where the selection density
				// holds, so thin histories stay on the existing path.
				blocksCount := (tc.keyLength-1)/tc.blockSize + 1
				engage := float64(tc.topK) >= qsaRangeMinDensity*float64(blocksCount)
				if got := qsaRangeAttention(q, k, v, blocks, ends, tc.keyLength, tc.blockSize, scale); (got != nil) != engage {
					t.Fatalf("%s: gate engaged=%v, want %v (density %.3f)", tc.name, got != nil, engage, float64(tc.topK)/float64(blocksCount))
				}
			})
		})
	}
}

// TestQSARangeAttentionHistoryTail runs the walk over K/V views of capacity
// buffers whose rows past keyLength hold NaN — what an unaligned KVCache
// buffer leaves in the rows it has not filled, seen through the same slice
// the cache hands attention. A partial last window must not read them: the
// mask keeps the scores of keys past keyLength out of the softmax, but the
// value matmul multiplies those V rows in, and 0*NaN is NaN.
func TestQSARangeAttentionHistoryTail(t *testing.T) {
	for _, tc := range []qsaRangeCase{
		{name: "tail_718", batch: 1, offsets: []int32{694}, L: 24, keyLength: 718, topK: 512, blockSize: 4, poolBlocks: 179},
		{name: "tail_200", batch: 1, offsets: []int32{176}, L: 24, keyLength: 200, topK: 64, blockSize: 4, poolBlocks: 50},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			if !mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
				t.Skip("requires Metal tensor ops")
			}
			random := rand.New(rand.NewPCG(uint64(tc.L), uint64(tc.keyLength)))
			mlx.Scoped(func() {
				q, k, v, blocks, ends := qsaRangeInputs(tc, random)
				scale := float32(1 / math.Sqrt(256))
				tail := mlx.AddScalar(
					mlx.Zeros(mlx.DTypeFloat32, tc.batch, 2, 128, 256), float32(math.NaN())).AsType(k.DType())
				toHistory := func(x *mlx.Array) *mlx.Array {
					return mlx.Concatenate([]*mlx.Array{x, tail}, 2).
						Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, tc.keyLength), mlx.Slice())
				}
				historyK, historyV := toHistory(k), toHistory(v)
				want := mlx.IndexedBlockScaledDotProductAttention(q, historyK, historyV, blocks, ends, tc.blockSize, scale)
				got := qsaRangeLaunch(q, historyK, historyV, blocks, ends, tc.keyLength, tc.blockSize, scale, qsaRangeTestWindow(tc.keyLength, tc.blockSize))
				if got == nil {
					t.Fatalf("%s: range kernel declined the shape", tc.name)
				}
				gf := got.AsType(mlx.DTypeFloat32)
				mlx.Eval(gf)
				for i, x := range gf.Floats() {
					if math.IsNaN(float64(x)) {
						t.Fatalf("%s[%d] = NaN: the walk read a K/V row past keyLength", tc.name, i)
					}
				}
				requireQSARangeClose(t, tc.name, got, want)
			})
		})
	}
}

// qsaRangeDotExtentKernel runs the range kernel's QK^T matmul alone, over a
// key window whose rows past the extent hold NaN. The walk's score columns
// past keyLength are masked, so an overread there is invisible in the range
// kernel's output; this kernel makes the dot's reads observable directly.
// The shapes mirror the launch's: Rows = qsaRangeTile * repeats, Keys, D.
var qsaRangeDotExtentKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_qsa_range_dot_extent",
	Inputs:  []string{"q", "k", "Live"},
	Outputs: []string{"out"},
	Strided: true,
	Metal: mlx.KernelSource{Header: `
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
`, Source: `
using namespace mpp::tensor_ops;
using dims = dextents<int, 2>;
using strides = array<int, 2>;
constexpr int Rows = 32, Keys = 128, D = 256;
constexpr matmul2d_descriptor dotShape(Rows, Keys, D, false, true, false);
matmul2d<dotShape, execution_simdgroups<8>> dot;

threadgroup float scores[Rows * Keys] __attribute__((aligned(16)));
const int tid = thread_index_in_threadgroup;
for (int i = tid; i < Rows * Keys; i += 256) scores[i] = 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

tensor<device bfloat16_t, dims, tensor_inline> queryT((device bfloat16_t*)q, dims(D, Rows), strides{1, D});
tensor<device bfloat16_t, dims, tensor_inline> keyT((device bfloat16_t*)k, dims(D, int(Live)), strides{1, D});
tensor<threadgroup float, dims, tensor_inline> scoreT(scores, dims(int(Live), Rows), strides{1, Keys});
dot.run(queryT, keyT, scoreT);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = tid; i < Rows * Keys; i += 256) ((device float*)out)[i] = scores[i];
`},
})

// TestQSARangeDotReadsOnlyLiveKeys checks the dot's side of the history bound
// the range kernel's extents must hold: a partial window's key tensor and
// score destination carry the live key count, and the matmul may not read a
// K row past it. The NaN rows sit inside the allocation, so an overread is a
// wrong value here, not a fault.
func TestQSARangeDotReadsOnlyLiveKeys(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
			t.Skip("requires Metal tensor ops")
		}
		random := rand.New(rand.NewPCG(3, 7))
		qv := make([]float32, 32*256)
		for i := range qv {
			qv[i] = float32(random.NormFloat64())
		}
		q := mlx.FromValues(qv, 32, 256).AsType(mlx.DTypeBFloat16)
		qf := q.AsType(mlx.DTypeFloat32)
		mlx.Eval(qf)
		qVals := qf.Floats()
		for _, live := range []int{128, 126, 4, 1} {
			mlx.Scoped(func() {
				kv := make([]float32, 128*256)
				for i := range kv {
					kv[i] = float32(random.NormFloat64())
				}
				for j := live; j < 128; j++ {
					for d := range 256 {
						kv[j*256+d] = float32(math.NaN())
					}
				}
				k := mlx.FromValues(kv, 128, 256).AsType(mlx.DTypeBFloat16)
				kf := k.AsType(mlx.DTypeFloat32)
				mlx.Eval(kf)
				kVals := kf.Floats()
				outs, ok := qsaRangeDotExtentKernel.ApplyMetal(mlx.KernelLaunch{
					Inputs:      []*mlx.Array{q, k, mlx.FromValue(live)},
					Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{128 * 32}, DType: mlx.DTypeFloat32}},
					Grid:        [3]int{256, 1, 1},
					ThreadGroup: [3]int{256, 1, 1},
				})
				if !ok {
					t.Fatalf("live=%d: extent kernel declined", live)
				}
				mlx.Eval(outs[0])
				got := outs[0].Floats()
				// The score tile is row-major [Rows, Keys].
				for r := range 32 {
					for j := range 128 {
						v := got[r*128+j]
						if math.IsNaN(float64(v)) {
							t.Fatalf("live=%d: score[row=%d,key=%d] = NaN: the dot read a key row past the extent", live, r, j)
						}
						if j >= live {
							if v != 0 {
								t.Fatalf("live=%d: score[row=%d,key=%d] = %v, want untouched zero past the extent", live, r, j, v)
							}
							continue
						}
						want := float32(0)
						for d := range 256 {
							want += qVals[r*256+d] * kVals[j*256+d]
						}
						if d := math.Abs(float64(v - want)); !(d <= math.Abs(float64(want))/1000+1e-3) {
							t.Fatalf("live=%d: score[row=%d,key=%d] = %v, want %v", live, r, j, v, want)
						}
					}
				}
			})
		}
	})
}

// TestQSARangeAttentionFallback swaps in a kernel whose source cannot build,
// which must make the range path decline and leave the sparse attention on
// the existing kernel.
func TestQSARangeAttentionFallback(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
			t.Skip("requires Metal tensor ops")
		}
		real := qsaRangeKernel
		qsaRangeKernel = mlx.NewKernel(mlx.KernelSpec{
			Name:    "qwen4_exp_qsa_range_attention_nosource",
			Inputs:  real.Spec().Inputs,
			Outputs: real.Spec().Outputs,
			Strided: true,
			// A kernel with no backend source declines the launch, which
			// must leave the sparse attention on the existing path.
		})
		defer func() { qsaRangeKernel = real }()

		tc := qsaRangeCase{name: "fallback", batch: 1, offsets: []int32{0}, L: 32, keyLength: 1024, topK: 64, blockSize: 4, poolBlocks: 64}
		random := rand.New(rand.NewPCG(3, 5))
		mlx.Scoped(func() {
			q, k, v, blocks, ends := qsaRangeInputs(tc, random)
			scale := float32(1 / math.Sqrt(256))
			if got := qsaRangeAttention(q, k, v, blocks, ends, tc.keyLength, tc.blockSize, scale); got != nil {
				t.Fatal("range attention did not decline an unbuildable kernel")
			}
			cfg := &Config{IndexerCompressRatio: int32(tc.blockSize), Scale: scale}
			history := nn.NewKVHistory(k, v, nil)
			want := mlx.IndexedBlockScaledDotProductAttention(q, k, v, blocks, ends, tc.blockSize, scale)
			requireQSARangeClose(t, "fallback", qsaSparseAttention(q, history, blocks, ends, tc.keyLength, cfg), want)
		})
	})
}

// TestQSARangeAttentionDeterminism stress-runs the range walk on fixed
// inputs: the probabilities live inside the score tile's bytes, so any
// ordering slip between one lane's prob store and another lane's score
// load of the same row shows up as run-to-run output drift. Every repeat
// must produce the same bits, at the widest stride and window the walk
// serves.
func TestQSARangeAttentionDeterminism(t *testing.T) {
	mlxtest.SkipHeavy(t)
	const repeats = 8
	for _, tc := range []qsaRangeCase{
		{name: "determinism_32k", batch: 1, offsets: []int32{0}, L: 32, keyLength: 32768, topK: 512, blockSize: 4, poolBlocks: 512},
		{name: "determinism_batched", batch: 2, offsets: []int32{0, 4096}, L: 24, keyLength: 12288, topK: 512, blockSize: 4, poolBlocks: 256},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			if !mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
				t.Skip("requires Metal tensor ops")
			}
			random := rand.New(rand.NewPCG(uint64(tc.L), uint64(tc.keyLength)))
			mlx.Scoped(func() {
				q, k, v, blocks, ends := qsaRangeInputs(tc, random)
				scale := float32(1 / math.Sqrt(256))
				window := qsaRangeTestWindow(tc.keyLength, tc.blockSize)
				first := qsaRangeLaunch(q, k, v, blocks, ends, tc.keyLength, tc.blockSize, scale, window)
				mlx.Eval(first)
				want := first.AsType(mlx.DTypeFloat32)
				mlx.Eval(want)
				wantVals := want.Floats()
				for repeat := 1; repeat <= repeats; repeat++ {
					got := qsaRangeLaunch(q, k, v, blocks, ends, tc.keyLength, tc.blockSize, scale, window)
					mlx.Eval(got)
					gv := got.AsType(mlx.DTypeFloat32)
					mlx.Eval(gv)
					gotVals := gv.Floats()
					if len(gotVals) != len(wantVals) {
						t.Fatalf("%s: length %d, want %d", tc.name, len(gotVals), len(wantVals))
					}
					for i := range wantVals {
						// Equal bits, not float equality: a race shows up as
						// drift in the low bits of any output element.
						if math.Float32bits(gotVals[i]) != math.Float32bits(wantVals[i]) {
							t.Fatalf("%s: repeat %d drifts at %d: %v, want %v",
								tc.name, repeat, i, gotVals[i], wantVals[i])
						}
					}
				}
				t.Logf("%s: %d repeats bit-identical", tc.name, repeats)
			})
		})
	}
}
