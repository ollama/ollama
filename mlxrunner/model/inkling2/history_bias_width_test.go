package inkling2

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
)

func TestCUDAHistoryBoundBiasWidths(t *testing.T) {
	for _, rows := range []int{2, 4, 8} {
		for _, width := range []int{64, 384, 960} {
			mlxtest.RunSubtest(t, fmt.Sprintf("rows%d/width%d", rows, width), func(t *mlxtest.T) {
				if !mlx.CUDAIsAvailable() || mlx.KernelArchitecture() != "sm_121" {
					t.Skip("requires stock CUDA SM121")
				}
				mlx.Scoped(func() {
					const channels, heads, headDim = relativeBiasChannels, relativeBiasHeads, 128
					const scale, window = 0.088388346, 1024
					rng := rand.New(rand.NewPCG(253, 123))
					values := func(shape ...int) *mlx.Array { return draftTestValues(rng, 0.57, shape...) }
					offsets := make([]int, rows)
					for i := range offsets {
						offsets[i] = (i+1)*width/rows - 1
					}
					b, history, owners := gatedTestHistory(offsets, 1, 1, window, values)
					defer closeCaches(owners)
					if !eligibleRelativeBiasQ1(b) || relativeBiasHistorySpan(history.Rows()) != width {
						t.Fatal("valid Q1 histories did not select the exact distance tile")
					}
					profile := values(rows, 1, heads, channels+4).Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(2, channels+2))
					projection := values(channels, relativeBiasDistances+8).Slice(mlx.Slice(), mlx.Slice(4, relativeBiasDistances+4))
					q := values(rows, 1, heads, headDim).Transpose(0, 2, 1, 3)
					sink := values(rows, 1, heads, 1).Transpose(0, 2, 1, 3)

					full := profile.Matmul(projection).Transpose(0, 2, 1, 3)
					wantPrefix := full.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, width))
					prefix := relativeBiasCUDAQ1Prefix(profile, projection, width)
					if prefix == nil {
						t.Fatal("short bias kernel declined valid strided inputs")
					}
					if err := requireExact("short bias", prefix, wantPrefix); err != nil {
						t.Fatal(err)
					}
					launch, ok := directRowAttentionLaunch(b, q, full, sink, history.Rows(), window, scale)
					if !ok {
						t.Fatal("full-table control reader declined")
					}
					expected, ok := separateKVAttention.ApplyCUDA(launch)
					if !ok {
						t.Fatal("separate CUDA control kernel declined")
					}
					actual, fallback := relativeBiasQ1ForHistory(b, q, profile, projection, sink, history, window, scale)
					if actual == nil || fallback != nil || !slices.Equal(actual.Dims(), []int{rows, heads, 1, headDim}) {
						t.Fatal("history-aware dispatch did not return the expected attention")
					}
					if err := requireExact("short-table attention", actual, expected[0]); err != nil {
						t.Fatal(err)
					}
					actual, fallback = relativeBiasQ1ForHistory(b, q.AsType(mlx.DTypeFloat32), profile, projection, sink, history, window, scale)
					if actual != nil || fallback == nil {
						t.Fatal("an unsupported query did not receive the ordinary full table")
					}
					if err := requireExact("ordinary full table", fallback, full); err != nil {
						t.Fatal(err)
					}
					t.Logf("small_history_bias_exact rows=%d span=%d", rows, width)
				})
			})
		}
	}
}

func TestCUDAHistoryBoundBiasDeclinesInvalidWidths(t *testing.T) {
	for _, rows := range []int{0, 1, 9} {
		b := &batch.Batch{SeqOffsets: make([]int32, rows), SeqQueryLens: make([]int32, rows)}
		for i := range b.SeqQueryLens {
			b.SeqQueryLens[i] = 1
		}
		if eligibleRelativeBiasQ1(b) {
			t.Fatalf("unexpected short-bias dispatch at width %d", rows)
		}
	}
}
