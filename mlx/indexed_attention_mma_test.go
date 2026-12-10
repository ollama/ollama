package mlx

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

// qsaBlockCase describes one block-indexed attention shape to check.
type qsaBlockCase struct {
	name                           string
	headDim, queryLength, keyLen   int
	queryHeads, kvHeads, blockSize int
	batch                          int
	causal                         bool
	// ordered selects blocks in index order instead of a pseudo-random spread.
	ordered bool
	// spare leaves every spare+1-th slot at -1, as a list shorter than the
	// budget does, when greater than zero.
	spare int
}

// qsaBlockList builds per-query block lists shaped like qsaLogicalBlocks:
// complete blocks below the query's visible range, -1 beyond the budget, and
// the incomplete causal block left to the kernel's tail step.
func qsaBlockList(tc qsaBlockCase, topK int) (blocks, ends *Array) {
	blockValues := make([]int32, tc.batch*tc.queryLength*topK)
	endValues := make([]int32, tc.batch*tc.queryLength)
	for b := range tc.batch {
		for row := range tc.queryLength {
			end := tc.keyLen - tc.queryLength + row + 1
			if !tc.causal {
				end = tc.keyLen
			}
			endValues[b*tc.queryLength+row] = int32(end)
			visible := end / tc.blockSize
			base := (b*tc.queryLength + row) * topK
			state := uint32(b*7919 + row*104729 + 1)
			for j := range topK {
				blockValues[base+j] = -1
				if visible <= 0 || (tc.spare > 0 && j%(tc.spare+1) == 0) {
					continue
				}
				if tc.ordered {
					blockValues[base+j] = int32(j % visible)
					continue
				}
				state = state*1664525 + 1013904223
				blockValues[base+j] = int32(state % uint32(visible))
			}
		}
	}
	return FromValues(blockValues, tc.batch, tc.queryLength, topK),
		FromValues(endValues, tc.batch, tc.queryLength)
}

func TestIndexedBlockAttentionMmaMatchesReference(t *testing.T) {
	skipHeavy(t)
	for _, tc := range []qsaBlockCase{
		{name: "prefill full", headDim: 256, queryLength: 64, keyLen: 4096, queryHeads: 16, kvHeads: 2, blockSize: 4, batch: 1},
		{name: "prefill ordered", headDim: 256, queryLength: 64, keyLen: 4096, queryHeads: 16, kvHeads: 2, blockSize: 4, batch: 1, ordered: true},
		{name: "prefill padded list", headDim: 256, queryLength: 64, keyLen: 4096, queryHeads: 16, kvHeads: 2, blockSize: 4, batch: 1, spare: 2},
		{name: "causal tail", headDim: 256, queryLength: 64, keyLen: 4111, queryHeads: 16, kvHeads: 2, blockSize: 4, batch: 1, causal: true},
		{name: "short history", headDim: 256, queryLength: 64, keyLen: 1500, queryHeads: 16, kvHeads: 2, blockSize: 4, batch: 1, causal: true},
		{name: "batched rows", headDim: 256, queryLength: 64, keyLen: 4096, queryHeads: 16, kvHeads: 2, blockSize: 4, batch: 2, causal: true},
		// Prompt tails and short turns reach the kernel from the query-length
		// gate up.
		{name: "gate width", headDim: 256, queryLength: indexedBlockAttentionMmaMinQueryLength, keyLen: 4096, queryHeads: 16, kvHeads: 2, blockSize: 4, batch: 1, causal: true},
		{name: "odd queries", headDim: 256, queryLength: 7, keyLen: 4096, queryHeads: 16, kvHeads: 2, blockSize: 4, batch: 1, causal: true},
		{name: "odd queries long", headDim: 256, queryLength: 17, keyLen: 8192, queryHeads: 16, kvHeads: 2, blockSize: 4, batch: 1, causal: true},
		{name: "short history rows", headDim: 256, queryLength: indexedBlockAttentionMmaMinQueryLength, keyLen: 2051, queryHeads: 16, kvHeads: 2, blockSize: 4, batch: 2, causal: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			withMLXThread(t, func(t *mlxthreadtest.T) {
				if !MetalIsAvailable() || !hasMetalTensorOps() {
					t.Skip("requires Metal tensor ops")
				}
				Scoped(func() {
					q := patternArray(DTypeBFloat16, []int{tc.batch, tc.queryHeads, tc.queryLength, tc.headDim}, 0.1, 0.03, 7, 19)
					k := patternArray(DTypeBFloat16, []int{tc.batch, tc.kvHeads, tc.keyLen, tc.headDim}, -0.05, 0.02, 5, 17)
					v := patternArray(DTypeBFloat16, []int{tc.batch, tc.kvHeads, tc.keyLen, tc.headDim}, 0.2, 0.04, 3, 13)
					topK := min(tc.keyLen/tc.blockSize, 512)
					blocks, ends := qsaBlockList(tc, topK)
					scale := float32(1 / math.Sqrt(float64(tc.headDim)))
					got := indexedBlockScaledDotProductAttentionMma(q, k, v, blocks, ends, tc.blockSize, scale)
					if got == nil {
						t.Fatal("tensor-unit path declined the shape")
					}
					want := indexedBlockScaledDotProductAttentionGraph(q, k, v, blocks, ends, tc.blockSize, scale)
					got, want = got.AsType(DTypeFloat32), want.AsType(DTypeFloat32)
					Eval(got, want)
					gv, wv := got.Floats(), want.Floats()
					// The output rounds to bf16, so agreement is exact to that
					// step: compare against one quantum of the largest magnitude.
					maxAbs, worst := 0.0, -1
					peak := 0.0
					for i := range wv {
						if math.IsNaN(float64(gv[i])) || math.IsInf(float64(gv[i]), 0) {
							t.Fatalf("out[%d] = %v", i, gv[i])
						}
						peak = math.Max(peak, math.Abs(float64(wv[i])))
						if abs := math.Abs(float64(gv[i] - wv[i])); abs > maxAbs {
							maxAbs, worst = abs, i
						}
					}
					t.Logf("max abs %.6f (peak %.4f) at %d", maxAbs, peak, worst)
					if maxAbs > peak/128 { // one bf16 mantissa step
						t.Fatalf("out[%d] = %v, reference %v (max abs %v)", worst, gv[worst], wv[worst], maxAbs)
					}
				})
			})
		})
	}
}

// TestIndexedBlockAttentionMmaDispatches pins the public entry point to the
// tensor-unit kernel from its query-length gate up and to the per-query kernel
// below it, down to one row.
func TestIndexedBlockAttentionMmaDispatches(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !MetalIsAvailable() || !hasMetalTensorOps() {
			t.Skip("requires Metal tensor ops")
		}
		Scoped(func() {
			const headDim, queryHeads, kvHeads, blockSize = 256, 16, 2, 4
			tc := qsaBlockCase{
				name: "dispatch", headDim: headDim, queryLength: 64, keyLen: 4096,
				queryHeads: queryHeads, kvHeads: kvHeads, blockSize: blockSize, batch: 1,
			}
			q := patternArray(DTypeBFloat16, []int{1, queryHeads, tc.queryLength, headDim}, 0.1, 0.03, 7, 19)
			k := patternArray(DTypeBFloat16, []int{1, kvHeads, tc.keyLen, headDim}, -0.05, 0.02, 5, 17)
			v := patternArray(DTypeBFloat16, []int{1, kvHeads, tc.keyLen, headDim}, 0.2, 0.04, 3, 13)
			blocks, ends := qsaBlockList(tc, tc.keyLen/blockSize)
			scale := float32(1 / math.Sqrt(float64(headDim)))
			if got := IndexedBlockScaledDotProductAttention(q, k, v, blocks, ends, blockSize, scale); got.name != indexedBlockAttentionMmaName {
				t.Fatalf("prefill executed %s", got.name)
			}
			row := func(a *Array, n int) *Array { return a.Slice(Slice(), Slice(), Slice(0, n), Slice()) }
			// kernel names the kernel the width must reach.
			check := func(queryLength int, kernel string) {
				dq, dk, dv := row(q, queryLength), row(k, 64), row(v, 64)
				db := blocks.Slice(Slice(), Slice(0, queryLength), Slice())
				de := ends.Slice(Slice(), Slice(0, queryLength))
				got := IndexedBlockScaledDotProductAttention(dq, dk, dv, db, de, blockSize, scale)
				if got.name != kernel {
					t.Fatalf("%d queries executed %s, want %s", queryLength, got.name, kernel)
				}
				want := indexedBlockScaledDotProductAttentionGraph(dq, dk, dv, db, de, blockSize, scale)
				got, want = got.AsType(DTypeFloat32), want.AsType(DTypeFloat32)
				Eval(got, want)
				gv, wv := got.Floats(), want.Floats()
				for i := range wv {
					// Positive form so a NaN output fails instead of comparing false.
					if diff := math.Abs(float64(gv[i] - wv[i])); !(diff <= 5e-3) {
						t.Fatalf("%d queries out[%d] = %v, reference %v", queryLength, i, gv[i], wv[i])
					}
				}
			}
			check(8, indexedBlockAttentionMmaName)
			check(indexedBlockAttentionMmaMinQueryLength, indexedBlockAttentionMmaName)
			check(indexedBlockAttentionMmaMinQueryLength-1, indexedBlockAttentionKernelName)
			check(1, indexedBlockAttentionKernelName)
		})
	})
}

// A declined tensor-unit launch takes the per-query kernel.
func TestIndexedBlockAttentionMmaDeclinesToPerQueryKernel(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !MetalIsAvailable() || !hasMetalTensorOps() {
			t.Skip("requires Metal tensor ops")
		}
		const headDim, queryHeads, kvHeads, blockSize, queries, keys = 256, 16, 2, 4, 8, 64
		tc := qsaBlockCase{
			name: "declined", headDim: headDim, queryLength: queries, keyLen: keys,
			queryHeads: queryHeads, kvHeads: kvHeads, blockSize: blockSize, batch: 1,
		}
		q := patternArray(DTypeBFloat16, []int{1, queryHeads, queries, headDim}, 0.1, 0.03, 7, 19)
		k := patternArray(DTypeBFloat16, []int{1, kvHeads, keys, headDim}, -0.05, 0.02, 5, 17)
		v := patternArray(DTypeBFloat16, []int{1, kvHeads, keys, headDim}, 0.2, 0.04, 3, 13)
		blocks, ends := qsaBlockList(tc, keys/blockSize)
		scale := float32(1 / math.Sqrt(float64(headDim)))
		if got := IndexedBlockScaledDotProductAttention(q, k, v, blocks, ends, blockSize, scale); got.name != indexedBlockAttentionMmaName {
			t.Fatalf("test shape executed %s, want %s", got.name, indexedBlockAttentionMmaName)
		}

		disabled := indexedBlockAttentionMma.metalDisabled
		indexedBlockAttentionMma.metalDisabled = true
		defer func() { indexedBlockAttentionMma.metalDisabled = disabled }()
		got := IndexedBlockScaledDotProductAttention(q, k, v, blocks, ends, blockSize, scale)
		if got.name != indexedBlockAttentionKernelName {
			t.Fatalf("declined tensor-unit launch executed %s, want %s", got.name, indexedBlockAttentionKernelName)
		}
		want := indexedBlockScaledDotProductAttentionGraph(q, k, v, blocks, ends, blockSize, scale)
		if err := requireClose("declined prefill", got, want, 5e-3); err != nil {
			t.Fatal(err)
		}
	})
}
