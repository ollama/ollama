package mlx

// PROBE: ZZ_NODECOST=1 measures host cost per graph node and handle.

import (
	"fmt"
	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
	"os"
	"testing"
	"time"
)

func TestZZNodeCost(t *testing.T) {
	if os.Getenv("ZZ_NODECOST") == "" {
		t.Skip()
	}
	withMLXThread(t, func(_ *mlxthreadtest.T) {
		base := Zeros(DTypeBFloat16, 4, 4, 2304)
		Eval(base)
		const n = 4000
		for rep := 0; rep < 3; rep++ {
			// slices that are evaluated
			start := time.Now()
			s := NewScope()
			arrs := make([]*Array, n)
			for i := range arrs {
				arrs[i] = base.Slice(Slice(i%4, i%4+1), Slice(), Slice())
			}
			build := time.Since(start)
			Eval(arrs...)
			ev := time.Since(start) - build
			s.Close()
			total := time.Since(start)
			fmt.Printf("slice: build %.2f us/node eval %.2f us/node total(with free) %.2f us/node\n", float64(build.Nanoseconds())/n/1e3, float64(ev.Nanoseconds())/n/1e3, float64(total.Nanoseconds())/n/1e3)
			// clones
			start = time.Now()
			s = NewScope()
			for i := range arrs {
				arrs[i] = base.Clone()
			}
			s.Close()
			fmt.Printf("clone+free: %.2f us/handle\n", float64(time.Since(start).Nanoseconds())/n/1e3)
			// small add kernels chained
			start = time.Now()
			s = NewScope()
			x := base
			for i := 0; i < n/4; i++ {
				x = Add(x, base)
			}
			build = time.Since(start)
			AsyncEval(x)
			ev = time.Since(start) - build
			Eval(x)
			s.Close()
			fmt.Printf("add chain: build %.2f us/node eval %.2f us/node\n", float64(build.Nanoseconds())/(n/4)/1e3, float64(ev.Nanoseconds())/(n/4)/1e3)
		}
	})
}
