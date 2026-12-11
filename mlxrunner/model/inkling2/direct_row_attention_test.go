package inkling2

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestCUDADirectRowAttentionMatchesCachedSingleQuery(t *testing.T) {
	for _, window := range []int{0, 1024} {
		mlxtest.RunSubtest(t, fmt.Sprintf("window%d", window), func(t *mlxtest.T) {
			if !mlx.CUDAIsAvailable() {
				t.Skip("requires CUDA")
			}
			mlx.Scoped(func() {
				const rows, heads, width, distances = 8, 24, 128, 1024
				const scale = 0.088388346
				rng := rand.New(rand.NewPCG(253, 123))
				values := func(shape ...int) *mlx.Array { return draftTestValues(rng, 0.57, shape...) }
				b, histories, owners := gatedTestHistory([]int{1, 17, 64, 191, 257, 1023, 1026, 2047}, 1, 1, window, values)
				defer closeCaches(owners)
				q := values(rows, 1, heads, width).Transpose(0, 2, 1, 3)
				table := values(rows, 1, heads, distances).Transpose(0, 2, 1, 3)
				sink := values(rows, 1, heads, 1).Transpose(0, 2, 1, 3)
				got := directRowAttention(b, q, table, sink, histories.Rows(), window, scale)
				if got == nil || got.DType() != mlx.DTypeFloat32 {
					t.Fatal("eligible direct single-query attention must return FP32")
				}
				for i, h := range histories.Rows() {
					row := func(x *mlx.Array) *mlx.Array {
						return x.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
					}
					keys := h.K().Dim(2)
					bias := relativePositionDecodeBias(row(table), row(sink), keys)
					if bias == nil || bias.DType() != mlx.DTypeFloat32 {
						t.Fatal("stock single-query shifted bias must return FP32")
					}
					want := relativeSDPA(b.Row(i), row(q), nil, nil, row(table), row(sink), h, window, scale, nil)
					if want.DType() != mlx.DTypeFloat32 {
						t.Fatal("stock cached single-query attention must return FP32")
					}
					requireDrift(t, fmt.Sprintf("cached row %d, %d keys", i, keys), row(got), want, 2e-5)
				}
			})
		})
	}
}

func TestCUDAGroupedDirectRowAttention(t *testing.T) {
	for _, window := range []int{0, 1024} {
		mlxtest.RunSubtest(t, fmt.Sprintf("window%d", window), func(t *mlxtest.T) {
			if !mlx.CUDAIsAvailable() || mlx.KernelArchitecture() != "sm_121" {
				t.Skip("requires SM121 CUDA")
			}
			mlx.Scoped(func() {
				// Cover partial tiles, the ordered window boundary and long rows.
				prefixes := []int{1, 3, 15, 16, 33, 1023, 1024, 2047}
				launch, owners, ok := groupedDirectRowFixture(window, prefixes)
				defer closeCaches(owners)
				if !ok {
					t.Fatal("direct attention declined the eight-row fixture")
				}
				want, ok := separateKVAttention.ApplyCUDA(launch)
				if !ok {
					t.Fatal("separate-view attention did not run")
				}
				got, ok := applyGroupedDirectRowAttention(launch)
				if !ok {
					t.Fatal("grouped attention did not run")
				}
				if got[0].DType() != mlx.DTypeFloat32 {
					t.Fatalf("grouped attention dtype = %v, want FP32", got[0].DType())
				}
				if err := requireExact("grouped attention", got[0], want[0]); err != nil {
					t.Fatal(err)
				}
			})
		})
	}
}

func groupedDirectRowFixture(window int, prefixes []int) (mlx.KernelLaunch, []cache.Cache, bool) {
	const distances, scale = 1024, 0.088388346
	rng := rand.New(rand.NewPCG(253, 123))
	values := func(shape ...int) *mlx.Array { return draftTestValues(rng, 0.57, shape...) }
	b, history, owners := gatedTestHistory(prefixes, 1, 1, window, values)
	rows := len(prefixes)
	q := values(rows, 1, gateTestHeads, gateTestWidth).Transpose(0, 2, 1, 3)
	table := values(rows, 1, gateTestHeads, distances).Transpose(0, 2, 1, 3)
	sink := values(rows, 1, gateTestHeads, 1).Transpose(0, 2, 1, 3)
	launch, ok := directRowAttentionLaunch(b, q, table, sink, history.Rows(), window, scale)
	return launch, owners, ok
}

func BenchmarkCUDAGroupedDirectRowAttention(b *testing.B) {
	for _, window := range []int{0, 1024} {
		for _, variant := range []struct {
			name string
			run  func(mlx.KernelLaunch) ([]*mlx.Array, bool)
		}{
			{"separate", separateKVAttention.ApplyCUDA},
			{"grouped", applyGroupedDirectRowAttention},
		} {
			b.Run(fmt.Sprintf("window%d/%s", window, variant.name), func(b *testing.B) {
				worker := mlxtest.Worker(b)
				var supported bool
				err := worker.Do(b.Context(), func() error {
					supported = mlx.CUDAIsAvailable() && mlx.KernelArchitecture() == "sm_121"
					if !supported {
						return nil
					}
					var launchErr error
					mlx.Scoped(func() {
						// Coding prompt lengths after 63 decode steps.
						prefixes := []int{292, 349, 213, 247, 273, 200, 415, 179}
						launch, owners, ok := groupedDirectRowFixture(window, prefixes)
						defer closeCaches(owners)
						if !ok {
							launchErr = fmt.Errorf("direct attention declined the coding fixture")
							return
						}
						run := func() {
							mlx.Scoped(func() {
								out, ok := variant.run(launch)
								if !ok {
									launchErr = fmt.Errorf("%s attention did not run", variant.name)
									return
								}
								mlx.Eval(out...)
							})
						}
						run()
						for launchErr == nil && b.Loop() {
							run()
						}
					})
					return launchErr
				})
				if err != nil {
					b.Fatal(err)
				}
				if !supported {
					b.Skip("requires SM121 CUDA")
				}
			})
		}
	}
}
