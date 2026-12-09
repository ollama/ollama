package inkling2

// Local probe (not for upstream): ZZ_REL=1 times the long-history relative
// attention split pass, serially chained, per kernel and partition count.

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestZZRelBench(t *testing.T) {
	if os.Getenv("ZZ_REL") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		const heads, kvHeads, width, distances = 24, 8, 128, 1024
		keyList := []int{32768, 131072}
		if os.Getenv("ZZ_REL_KEYS") != "" {
			keyList = nil
			for _, f := range splitInts(os.Getenv("ZZ_REL_KEYS")) {
				keyList = append(keyList, f)
			}
		}
		for _, keys := range keyList {
			const L = 8
			var ks, vs []*mlx.Array
			for i := 0; i < L; i++ {
				k := mlx.MulScalar(leverUniform(uint64(10+i), 1, kvHeads, 1, width), 1).AsType(mlx.DTypeBFloat16)
				k = mlx.Tile(k, []int32{1, 1, int32(keys), 1}).Add(mlx.FromValue(float32(i) * 0.001).AsType(mlx.DTypeBFloat16))
				v := mlx.Tile(leverUniform(uint64(30+i), 1, kvHeads, 1, width).AsType(mlx.DTypeBFloat16), []int32{1, 1, int32(keys), 1}).Add(mlx.FromValue(float32(i) * 0.001).AsType(mlx.DTypeBFloat16))
				k, v = mlx.Contiguous(k, false), mlx.Contiguous(v, false)
				mlx.Eval(k, v)
				ks, vs = append(ks, k), append(vs, v)
			}
			for _, queries := range []int{1, 4, 8} {
				q := leverUniform(1, 1, heads, queries, width).AsType(mlx.DTypeBFloat16)
				table := leverUniform(2, 1, heads, queries, distances).AsType(mlx.DTypeBFloat16)
				sink := leverUniform(3, 1, heads, queries, 1).AsType(mlx.DTypeBFloat16)
				mlx.Eval(q, table, sink)
				base, _ := relativeSplit(queries, keys)
				_, defParts := relativeSplit(queries, keys)
				fmt.Printf("keys=%d queries=%d default %s parts=%d\n", keys, queries, base.Spec().Name, defParts)
				for _, kernel := range []*mlx.Kernel{relativeAttentionBlockPart, relativeAttentionSharedPart, relativeAttentionMMAPart} {
					if queries == 1 && kernel == relativeAttentionSharedPart {
						continue
					}
					if kernel == relativeAttentionSharedPart && os.Getenv("ZZ_REL_ALL") == "" {
						continue
					}
					for _, parts := range zzParts() {
						var ds []time.Duration
						for rep := 0; rep < 7; rep++ {
							mlx.Scoped(func() {
								st := time.Now()
								var prev *mlx.Array
								for i := 0; i < L; i++ {
									qi := q
									if prev != nil {
										qi = q.Add(mlx.MulScalar(prev.Reshape(-1).Slice(mlx.Slice(0, 1)), 0).AsType(mlx.DTypeBFloat16))
									}
									prev = relativeAttentionSplitMerge(kernel, parts, qi, ks[i], vs[i], table, sink, 0, 0.088)
								}
								mlx.Eval(prev)
								ds = append(ds, time.Since(st))
							})
						}
						slices.Sort(ds)
						per := ds[3].Seconds() * 1e6 / L
						bytes := float64(2 * kvHeads * keys * width * 2)
						fmt.Printf("   %-40s parts=%4d: %7.1f us/launch (%.0f GB/s)\n", kernel.Spec().Name, parts, per, bytes/per/1e3)
					}
				}
			}
		}
	})
}

func splitInts(s string) []int {
	var out []int
	for _, f := range slices.Collect(func(yield func(string) bool) {
		start := 0
		for i := 0; i <= len(s); i++ {
			if i == len(s) || s[i] == ',' {
				if !yield(s[start:i]) {
					return
				}
				start = i + 1
			}
		}
	}) {
		var n int
		fmt.Sscan(f, &n)
		out = append(out, n)
	}
	return out
}

func zzParts() []int {
	if v := os.Getenv("ZZ_REL_PARTS"); v != "" {
		return splitInts(v)
	}
	return []int{64, 128, 256, 512}
}
