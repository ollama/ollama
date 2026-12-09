package qwen4_exp

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Local microbenchmark (not for upstream).
func TestZZQMV(t *testing.T) {
	if os.Getenv("ZZ_QMV") == "" {
		t.Skip()
	}
	worker := mlxtest.Worker(t)
	worker.Do(t.Context(), func() error {
		type shape struct{ n, k int }
		pairs := [][2]shape{{{8192, 2048}, {2048, 8192}}, {{4096, 2048}, {2048, 4096}}, {{256, 8192}, {8192, 256}}, {{1024, 2048}, {2048, 512}}}
		for _, p := range pairs {
			for _, mode := range []string{"mxfp8", "affine8", "custom"} {
				mk := func(s shape, seed float64) nn.LinearLayer {
					w := mlx.MulScalar(fusedPattern(seed, s.n, s.k).AsType(mlx.DTypeFloat32), 0.05).AsType(mlx.DTypeBFloat16)
					var l *nn.QuantizedLinear
					if mode == "affine8" {
						l = nn.NewQuantizedLinear(w, nil, 64, 8, "affine")
					} else {
						l = nn.NewQuantizedLinear(w, nil, 32, 8, "mxfp8")
					}
					if mode == "custom" {
						return &fastMXFP8{l}
					}
					return l
				}
				const distinct = 8
				var as, bs []nn.LinearLayer
				for i := 0; i < distinct; i++ {
					as = append(as, mk(p[0], float64(1+2*i)))
					bs = append(bs, mk(p[1], float64(2+2*i)))
				}
				x := fusedPattern(3, 1, 1, p[0].k)
				mlx.Eval(x)
				const chain = 40
				var best time.Duration
				for it := 0; it < 12; it++ {
					st := time.Now()
					mlx.Scoped(func() {
						h := x
						for i := 0; i < chain; i++ {
							h = bs[i%distinct].Forward(as[i%distinct].Forward(h))
							if p[1].k != p[0].n {
								h = h.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, p[0].k))
							}
						}
						mlx.Eval(h)
					})
					d := time.Since(st)
					if it > 2 && (best == 0 || d < best) {
						best = d
					}
				}
				bytes := float64(p[0].n*p[0].k+p[1].n*p[1].k) * (8.0 + 8.0/32) / 8
				per := best.Seconds() / chain
				fmt.Printf("%-8s %5dx%-5d + %5dx%-5d: %.1f us/pair, %.0f GB/s\n", mode, p[0].n, p[0].k, p[1].n, p[1].k, per*1e6, bytes/per/1e9)
			}
		}
		return nil
	})
}
