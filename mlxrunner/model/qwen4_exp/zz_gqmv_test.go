package qwen4_exp

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// Local microbenchmark (not for upstream): MoE expert gather matvec.
func TestZZGQMV(t *testing.T) {
	if os.Getenv("ZZ_GQMV") == "" {
		t.Skip()
	}
	worker := mlxtest.Worker(t)
	worker.Do(t.Context(), func() error {
		const E, H, I, K = 256, 2048, 512, 8
		for _, mode := range []string{"nvfp4", "affine4", "mxfp4"} {
			gs, md := 16, "nvfp4"
			switch mode {
			case "affine4":
				gs, md = 64, "affine"
			case "mxfp4":
				gs, md = 32, "mxfp4"
			}
			mk := func(seed float64, o, i int) (*mlx.Array, *mlx.Array, *mlx.Array) {
				var ws, ss, bs []*mlx.Array
				for e := 0; e < E; e += 32 {
					w := mlx.MulScalar(fusedPattern(seed+float64(e), 32, o, i).AsType(mlx.DTypeFloat32), 0.05).AsType(mlx.DTypeBFloat16)
					q, s, b := mlx.Quantize(w, gs, 4, md)
					mlx.Eval(q, s)
					ws, ss = append(ws, q), append(ss, s)
					if b != nil {
						mlx.Eval(b)
						bs = append(bs, b)
					}
				}
				var b *mlx.Array
				if len(bs) > 0 {
					b = mlx.Concatenate(bs, 0)
				}
				return mlx.Concatenate(ws, 0), mlx.Concatenate(ss, 0), b
			}
			gw, gsc, gb := mk(1, 2*I, H)
			dw, dsc, db := mk(2, H, I)
			mlx.Eval(gw, gsc, dw, dsc)
			if gb != nil {
				mlx.Eval(gb, db)
			}
			x := fusedPattern(3, 1, 1, 1, H)
			const chain = 40
			idsList := make([]*mlx.Array, chain)
			for c := range idsList {
				v := make([]int32, K)
				for k := range v {
					v[k] = int32((c*37 + k*29) % E)
				}
				idsList[c] = mlx.FromValues(v, 1, K).AsType(mlx.DTypeUint32)
			}
			mlx.Eval(idsList...)
			var best time.Duration
			for it := 0; it < 10; it++ {
				st := time.Now()
				mlx.Scoped(func() {
					h := x
					for c := 0; c < chain; c++ {
						ids := idsList[c]
						gu := mlx.GatherQMM(h, gw, gsc, gb, nil, ids, true, gs, 4, md, nil, false) // [1,K,1,2I]
						hid := mlx.SwiGLU(gu.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, I)), gu.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(I, mlx.End)))
						dn := mlx.GatherQMM(mlx.Reshape(hid, 1, K, 1, I), dw, dsc, db, nil, ids, true, gs, 4, md, nil, false)
						h = mlx.Reshape(mlx.Sum(dn, 1, false), 1, 1, 1, H)
					}
					mlx.Eval(h)
				})
				if d := time.Since(st); it > 2 && (best == 0 || d < best) {
					best = d
				}
			}
			bytes := float64(K) * float64(2*I*H+H*I) * (4.0 + 8.0/float64(gs)) / 8
			per := best.Seconds() / chain
			fmt.Printf("%-8s moe step %.1f us, %.0f GB/s\n", mode, per*1e6, bytes/per/1e9)
		}
		return nil
	})
}
