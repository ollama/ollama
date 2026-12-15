package inkling2

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestCUDAQ1PrefixBiasAndAttentionBitwise(t *testing.T) {
	for _, tc := range []struct{ window, longest, span int }{{0, 373, 384}, {1024, 415, 448}, {0, 383, 384}, {0, 384, 448}, {1024, 1023, 1024}, {0, 1024, 1024}} {
		mlxtest.RunSubtest(t, fmt.Sprintf("window%d/offset%d/span%d", tc.window, tc.longest, tc.span), func(t *mlxtest.T) {
			if mlx.KernelArchitecture() != "sm_121" {
				t.Skip("requires stock CUDA SM121")
			}
			mlx.Scoped(func() {
				rng := rand.New(rand.NewPCG(253, 123))
				values := func(shape ...int) *mlx.Array { return draftTestValues(rng, 0.57, shape...) }
				b, history, owners := gatedTestHistory([]int{63, 129, 191, 192, 245, 282, 325, tc.longest}, 1, 1, tc.window, values)
				defer closeCaches(owners)
				if got := relativeBiasHistorySpan(history.Rows()); got != tc.span {
					t.Fatalf("bias span %d, want %d", got, tc.span)
				}
				const rows, heads, width, channels = 8, 24, 128, 16
				profile := values(rows, 1, heads, channels+4).Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(2, channels+2))
				projection := values(channels, relativeBiasDistances+8).Slice(mlx.Slice(), mlx.Slice(4, relativeBiasDistances+4))
				full := relativeBiasCUDAQ1(profile, projection)
				prefix := relativeBiasCUDAQ1Prefix(profile, projection, tc.span)
				if full == nil || prefix == nil || prefix.Dim(3) != tc.span || prefix.DType() != mlx.DTypeBFloat16 {
					t.Fatal("eligible learned-bias kernel declined")
				}
				candidate := full.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, tc.span))
				if err := requireExact("learned table prefix", prefix, candidate); err != nil {
					t.Fatal(err)
				}
				q := values(rows, 1, heads, width).Transpose(0, 2, 1, 3)
				sink := values(rows, 1, heads, 1).Transpose(0, 2, 1, 3)
				const scale = 0.088388346
				fullLaunch, ok := directRowAttentionLaunch(b, q, full, sink, history.Rows(), tc.window, scale)
				if !ok {
					t.Fatal("full table was declined")
				}
				shortLaunch, ok := directRowAttentionLaunch(b, q, prefix, sink, history.Rows(), tc.window, scale)
				if !ok {
					t.Fatal("covering table prefix was declined")
				}
				undersized := prefix.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, tc.span-64))
				if _, ok := directRowAttentionLaunch(b, q, undersized, sink, history.Rows(), tc.window, scale); ok {
					t.Fatal("direct reader accepted a missing learned distance")
				}
				for _, variant := range []struct {
					name string
					run  func(mlx.KernelLaunch) ([]*mlx.Array, bool)
				}{{"grouped", applyGroupedDirectRowAttention}, {"separate", separateKVAttention.ApplyCUDA}} {
					want, fullOK := variant.run(fullLaunch)
					got, shortOK := variant.run(shortLaunch)
					if !fullOK || !shortOK {
						t.Fatalf("%s direct attention declined", variant.name)
					}
					if err := requireExact(variant.name, got[0], want[0]); err != nil {
						t.Fatal(err)
					}
				}
				for i, row := range history.Rows() {
					selectRow := func(x *mlx.Array) *mlx.Array {
						return x.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
					}
					keys := row.K().Dim(2)
					fullBias := relativePositionDecodeBias(selectRow(full), selectRow(sink), keys)
					shortBias := relativePositionDecodeBias(selectRow(prefix), selectRow(sink), keys)
					if fullBias == nil || shortBias == nil {
						t.Fatal("ordinary CUDA fallback bias declined")
					}
					if err := requireExact("ordinary CUDA fallback bias", shortBias, fullBias); err != nil {
						t.Fatal(err)
					}
				}
				t.Logf("relative_bias_prefix_exact window=%d span=%d", tc.window, tc.span)
			})
		})
	}
}
