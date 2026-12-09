package inkling2

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestCUDAShortGlobalVerificationPadding(t *testing.T) {
	for _, tc := range []struct{ queries, keys, extent int }{
		{1, 19, 0},
		{2, 19, 256},
		{3, 31, 256},
		{5, 43, 256},
		{8, 63, 256},
		{8, 64, 256},
		{8, 65, 256},
		{8, 127, 256},
		{8, 128, 256},
		{8, 129, 256},
		{8, 255, 256},
		{8, 256, 0},
		{2, 257, 384},
		{3, 277, 384},
		{5, 383, 384},
		{8, 384, 0},
		{8, 385, 512},
		{3, 511, 512},
		{8, 512, 0},
		{8, 513, 640},
		{2, 639, 640},
		{8, 640, 0},
		{5, 641, 768},
		{8, 767, 768},
		{8, 768, 0},
		{2, 769, 896},
		{8, 895, 896},
		{8, 896, 0},
		{8, 897, 1024},
		{8, 1023, 1024},
		{8, 1024, 0},
		{8, 1025, 0},
	} {
		mlxtest.RunSubtest(t, fmt.Sprintf("q%d/k%d", tc.queries, tc.keys), func(t *mlxtest.T) {
			if !mlx.CUDAIsAvailable() || mlx.MetalIsAvailable() || mlx.KernelArchitecture() != "sm_121" {
				t.Skip("requires SM121 CUDA")
			}
			mlx.Scoped(func() {
				const heads, kvHeads, width, distances = 24, 8, 128, 1024
				const scale = 0.08838834764831845
				rng := rand.New(rand.NewPCG(47, uint64(tc.keys)))
				q := draftTestValues(rng, 0.3, 1, tc.queries, heads, width).Transpose(0, 2, 1, 3)
				table := draftTestValues(rng, 1, 1, tc.queries, heads, distances).Transpose(0, 2, 1, 3)
				sink := draftTestValues(rng, 1, 1, heads, tc.queries, 1)
				k := draftTestValues(rng, 1, 1, kvHeads, tc.keys+7, width).
					Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(5, 5+tc.keys), mlx.Slice())
				v := draftTestValues(rng, 1, 1, tc.keys+7, kvHeads, width).
					Slice(mlx.Slice(), mlx.Slice(2, 2+tc.keys), mlx.Slice(), mlx.Slice()).Transpose(0, 2, 1, 3)
				got := padShortGlobalVerification(q, k, v, table, sink, scale)
				if tc.queries > 1 && globalVerificationExtent(tc.keys) != tc.extent {
					t.Fatalf("wrong bucket for %d keys", tc.keys)
				}
				if tc.extent == 0 {
					if got != nil {
						t.Fatal("padding accepted an ordinary Q1, aligned history or out-of-range history")
					}
					return
				}
				want := relativePositionAttentionBlock(q, k, v, table, sink, 0, scale)
				shape := []int{1, heads, tc.queries, width}
				if got == nil || want == nil || got.DType() != mlx.DTypeBFloat16 || want.DType() != got.DType() ||
					!slices.Equal(got.Dims(), shape) || !slices.Equal(want.Dims(), shape) {
					t.Fatal("expected stock and padded BF16 attention output")
				}
				if err := requireAbsolute("finite global attention", got, want, 0); err != nil {
					t.Fatal(err)
				}
				if err := requireExact("right-padded global attention", got, want); err != nil {
					t.Fatal(err)
				}
			})
		})
	}
}

func TestCUDAShortGlobalVerificationPaddingGuard(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() || mlx.MetalIsAvailable() || mlx.KernelArchitecture() != "sm_121" {
			t.Skip("requires SM121 CUDA")
		}
		mlx.Scoped(func() {
			const prefix, queries = 15, 8
			owner := cache.NewRecurrentCache(3, 1024, 1, 1, 1)
			defer owner.Free()
			old := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, prefix), SeqOffsets: []int32{0}, SeqQueryLens: []int32{prefix}}
			state := owner.Get(old, mlx.DTypeBFloat16)
			owner.Put(old, []*mlx.Array{state.ConvState()}, []*mlx.Array{state.DeltaState()})
			b := &batch.Batch{SeqOffsets: []int32{prefix}, SeqQueryLens: []int32{queries}}
			if canPadGlobalVerification(b, 1, queries, 0, owner) {
				t.Fatal("ordinary short body reached the padded path")
			}
			splits := make([]int, queries-1)
			for i := range splits {
				splits[i] = prefix + i + 1
			}
			owner.PrepareSnapshots(splits)
			if !canPadGlobalVerification(b, 1, queries, 0, owner) {
				t.Fatal("real singleton rollback schedule was declined")
			}
			if canPadGlobalVerification(b, 2, queries, 0, owner) ||
				canPadGlobalVerification(b, 1, 1, 0, owner) ||
				canPadGlobalVerification(b, 1, queries, 1024, owner) {
				t.Fatal("packed, direct Q1 or local attention reached the padded path")
			}
			b.SeqQueryLens[0]--
			if canPadGlobalVerification(b, 1, queries, 0, owner) {
				t.Fatal("a physically padded query block reached the padded path")
			}
			b.SeqQueryLens[0] = queries
			b.SeqOffsets[0]--
			if canPadGlobalVerification(b, 1, queries, 0, owner) {
				t.Fatal("a mismatched owner frontier reached the padded path")
			}
		})
	})
}
