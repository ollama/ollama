package inkling2

import (
	"fmt"
	"math"
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// PROBE: chained timing of the local-window attention at decode widths.
func TestZZRelParts(t *testing.T) {
	if os.Getenv("ZZ_RELPARTS") == "" {
		t.Skip()
	}
	thread := mlxtest.Worker(t)
	for _, width := range []int{1, 4, 8, 16} {
		for _, tc := range []struct {
			name         string
			keys, window int
		}{{"local", 2048 + width - 1, 1024}, {"global", 2048 + width - 1, 0}} {
			if err := thread.Do(t.Context(), func() error {
				mlx.Scoped(func() {
					q, k, v, table, sink := relativeAttentionTestInputs(width, tc.keys, 24, 8, 128, 1024)
					mlx.Eval(q, k, v, table, sink)
					const chain = 48
					run := func() {
						x := q
						var out *mlx.Array
						for range chain {
							out = relativePositionAttention(x, k, v, table, sink, tc.window, float32(1/math.Sqrt(128)))
							// Feed back so launches serialize like layers.
							x = q.Add(out.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice()).Multiply(mlx.FromValue(float32(0))).AsType(q.DType()))
						}
						mlx.Eval(x)
					}
					run()
					best := time.Duration(math.MaxInt64)
					for range 20 {
						start := time.Now()
						run()
						best = min(best, time.Since(start))
					}
					fmt.Printf("%s width %2d: %.1f us/layer\n", tc.name, width, float64(best.Microseconds())/chain)
				})
				return nil
			}); err != nil {
				t.Fatal(err)
			}
		}
	}
}
