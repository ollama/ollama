package inkling2

// Local probe (not for upstream): ZZ_ROOF=1 times the short plan's NVFP4
// expert projections at 16 rows with 16, 32, 64 or 128 experts sharing
// the 128 routes evenly.

import (
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestZZRoof(t *testing.T) {
	if os.Getenv("ZZ_ROOF") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(1, 2))
		const experts, topK, channels, width, maxProduct, rows = 128, 8, 2304, 2304, 1536, 16
		weight, scales := shortGatherBank(r, "nvfp4", experts, channels, width)
		dweight, dscales := shortGatherBank(r, "nvfp4", experts, channels, width/2)
		maxima := patternArray(mlx.DTypeFloat32, []int{experts}, 3, 0.25, 7, 17)
		denominator := mlx.FromValue(float32(2688)).Reshape(1)
		mlx.Eval(weight, scales, dweight, dscales, maxima, denominator)
		values := make([]float32, rows*width)
		for i := range values {
			values[i] = float32(r.NormFloat64())
		}
		x, xmax := mlx.QuantizeNVFP4Activation4Over6(mlx.FromValues(values, rows, 1, 1, width).AsType(mlx.DTypeBFloat16), maxProduct)
		dv := make([]float32, rows*topK*width/2)
		for i := range dv {
			dv[i] = float32(r.NormFloat64())
		}
		d, _ := mlx.QuantizeNVFP4Activation4Over6(mlx.FromValues(dv, rows, topK, 1, width/2).AsType(mlx.DTypeBFloat16), maxProduct)
		scores := patternArray(mlx.DTypeFloat32, []int{rows, topK}, 0.5, 0.05, 5, 11)
		mlx.Eval(x, xmax, d, scores)
		kinds := map[string][2]*mlx.Kernel{"stock": {nvfp4MatrixGateUp, nvfp4MatrixDown}}
		tokh := strings.ReplaceAll(zzDotsTokOuter, "WTYPE4", "half4")
		kinds["tokh"] = [2]*mlx.Kernel{zzDotsKernel(nvfp4MatrixGateUp, "zz_tokh_gate", tokh), zzDotsKernel(nvfp4MatrixDown, "zz_tokh_down", tokh)}
		kinds["m3c8"] = [2]*mlx.Kernel{zzMultiKernel(nvfp4MatrixGateUp, "zz_m3c8_gate", 3, 8), zzMultiKernel(nvfp4MatrixDown, "zz_m3c8_down", 3, 8)}
		kinds["m2c8"] = [2]*mlx.Kernel{zzMultiKernel(nvfp4MatrixGateUp, "zz_m2c8_gate", 2, 8), zzMultiKernel(nvfp4MatrixDown, "zz_m2c8_down", 2, 8)}
		kinds["m3c4"] = [2]*mlx.Kernel{zzMultiKernel(nvfp4MatrixGateUp, "zz_m3c4_gate", 3, 4), zzMultiKernel(nvfp4MatrixDown, "zz_m3c4_down", 3, 4)}
		names := []string{"stock", "m3c8", "m2c8", "m3c4"}
		for _, u := range []int{16, 32, 64, 128} {
			const L = 44
			var idss []*mlx.Array
			for l := range L {
				perm := r.Perm(experts)[:u]
				ids := make([]int32, 0, rows*topK)
				for i := range rows {
					for k := range topK {
						ids = append(ids, int32(perm[(8*i+k+l)%u]))
					}
				}
				a := mlx.FromValues(ids, rows, topK)
				mlx.Eval(a)
				idss = append(idss, a)
			}
			gbytes := float64(u) * float64(channels*width) * (0.5 + 1.0/16)
			timeIt := func(f func(ids *mlx.Array) *mlx.Array) float64 {
				var ds []time.Duration
				for rep := 0; rep < 15; rep++ {
					mlx.Scoped(func() {
						st := time.Now()
						var outs []*mlx.Array
						for _, ids := range idss {
							outs = append(outs, f(ids))
						}
						mlx.Eval(outs...)
						ds = append(ds, time.Since(st))
					})
				}
				slices.Sort(ds)
				return ds[len(ds)/2].Seconds() * 1e6 / L
			}
			for _, name := range names {
				k := kinds[name]
				tg := timeIt(func(ids *mlx.Array) *mlx.Array {
					return newNVFP4ShortPlan(ids).projectX(x, weight, scales, k[0], true, xmax, maxima, denominator, scores, maxProduct)
				})
				td := timeIt(func(ids *mlx.Array) *mlx.Array {
					return newNVFP4ShortPlan(ids).projectX(d, dweight, dscales, k[1], false, nil, nil, nil, nil, 0)
				})
				if name != "stock" {
					for _, ids := range idss[:4] {
						mlx.Scoped(func() {
							a := newNVFP4ShortPlan(ids).projectX(x, weight, scales, k[0], true, xmax, maxima, denominator, scores, maxProduct)
							b := newNVFP4ShortPlan(ids).GateUp(x, weight, scales, xmax, maxima, denominator, scores, 4, 25, maxProduct)
							c := newNVFP4ShortPlan(ids).projectX(d, dweight, dscales, k[1], false, nil, nil, nil, nil, 0)
							e := newNVFP4ShortPlan(ids).Down(d, dweight, dscales)
							if err := requireExact(name+" gate", a, b); err != nil {
								t.Fatal(err)
							}
							if err := requireExact(name+" down", c, e); err != nil {
								t.Fatal(err)
							}
						})
					}
				}
				fmt.Printf("experts=%3d x%d routes %-6s gate_up %.1f us (%.0f GB/s) down %.1f us (%.0f GB/s)\n",
					u, 128/u, name, tg, gbytes/tg/1e3, td, gbytes/2/td/1e3)
			}
		}
	})
}
