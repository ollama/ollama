package inkling2

// Local probe (not for upstream): ZZ_HEADBENCH=1 times the capped vocabulary
// head at 16 rows for kernel variants and checks they match bit for bit.

import (
	"fmt"
	"math/rand/v2"
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestZZHeadBench(t *testing.T) {
	if os.Getenv("ZZ_HEADBENCH") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(3, 4))
		const vocab, width = 201088, 2304
		w := mlx.MulScalar(mlx.Sin(mlx.MulScalar(mlx.Arange(0, float64(vocab*width), 1, mlx.DTypeFloat32), 0.0377)), 0.05).AsType(mlx.DTypeBFloat16).Reshape(vocab, width)
		xs := make([]float32, 16*width)
		for i := range xs {
			xs[i] = float32(r.NormFloat64())
		}
		x := mlx.FromValues(xs, 16, width).AsType(mlx.DTypeBFloat16)
		mlx.Eval(w, x)
		type v struct {
			name     string
			cols, sg int
			unstaged bool
		}
		vs := []v{{"base", 0, 0, false}}
		for _, c := range []int{2, 3, 4, 6, 8} {
			for _, g := range []int{2, 4, 8, 16} {
				vs = append(vs, v{fmt.Sprintf("u%dsg%d", c, g), c, g, true})
			}
		}
		var ref []float32
		for _, rows := range []int{16, 8} {
			xr := mlx.SliceStartStop(x, []int32{0, 0}, []int32{int32(rows), width})
			for _, c := range vs {
				probeHeadCols, probeHeadSG, probeHeadUnstaged = c.cols, c.sg, c.unstaged
				y := shortMatmulSoftcap(xr, w, 30)
				mlx.Eval(y)
				got := y.Floats()
				if c.name == "base" {
					ref = got
				}
				same := len(got) == len(ref)
				for i := 0; same && i < len(got); i++ {
					same = got[i] == ref[i]
				}
				const n = 30
				start := time.Now()
				for range n {
					y := shortMatmulSoftcap(xr, w, 30)
					mlx.Eval(y)
				}
				fmt.Printf("rows %2d %-8s %7.1f us  same=%v\n", rows, c.name, float64(time.Since(start).Microseconds())/n, same)
			}
		}
	})
}
