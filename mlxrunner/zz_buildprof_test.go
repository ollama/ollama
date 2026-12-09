package mlxrunner

// Local probe (not for upstream): splits a verify forward's time into the
// host's graph build and the evaluation, and profiles the build.
//   BUILDPROF_MODEL=... BUILDPROF_TEXT=file BUILDPROF_PPROF=out.pprof go test ./mlxrunner -run TestBuildProf -v

import (
	"fmt"
	"os"
	"runtime/pprof"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestBuildProf(t *testing.T) {
	name := os.Getenv("BUILDPROF_MODEL")
	if name == "" {
		t.Skip("BUILDPROF_MODEL not set")
	}
	text, err := os.ReadFile(os.Getenv("BUILDPROF_TEXT"))
	if err != nil {
		t.Fatal(err)
	}
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		r := &Runner{}
		weights, err := r.loadModel(name)
		if err != nil {
			return err
		}
		mlx.Eval(weights...)
		m := r.Model
		toks := m.Tokenizer().Encode(string(text), false)
		const ctx = 1024
		shapes := [][2]int{{1, 1}, {1, 5}, {1, 8}, {4, 4}, {1, 16}}
		iters := 40
		if v := os.Getenv("BUILDPROF_SHAPE"); v != "" {
			var b, l int
			fmt.Sscanf(v, "%dx%d", &b, &l)
			shapes = [][2]int{{b, l}}
		}
		if os.Getenv("BUILDPROF_LONG") != "" {
			shapes, iters = [][2]int{{4, 4}}, 2000
		}
		for _, shape := range shapes {
			B, L := shape[0], shape[1]
			caches := make([][]cache.Cache, B)
			layers := make([][]cache.Layer, B)
			for b := range B {
				caches[b] = m.NewCaches()
				layers[b] = cache.Layers(caches[b])
				mlx.Scoped(func() {
					h, _ := m.Forward(&batch.Batch{InputIDs: mlx.FromValues(toks[b*97:b*97+ctx], 1, ctx), SeqOffsets: []int32{0}, SeqQueryLens: []int32{ctx}}, layers[b])
					mlx.Eval(h)
				})
			}
			owners := make([][]cache.Cache, B)
			copy(owners, caches)
			var builds, evals, totals []time.Duration
			var prof *os.File
			for it := 0; it < iters; it++ {
				if it == 10 && B == 4 {
					if path := os.Getenv("BUILDPROF_PPROF"); path != "" {
						prof, _ = os.Create(path)
						pprof.StartCPUProfile(prof)
					}
				}
				bl, err := cache.Batch(owners)
				if err != nil {
					return err
				}
				ids := make([]int32, B*L)
				offs, lens := make([]int32, B), make([]int32, B)
				for b := range B {
					copy(ids[b*L:], toks[ctx+b*97+it%64:ctx+b*97+it%64+L])
					offs[b], lens[b] = ctx, int32(L)
					if L > 1 {
						scheduleSpeculation(caches[b], ctx+1, L-1)
					}
				}
				if it == 20 {
					mlx.KCaptureOn = true
				}
				st := time.Now()
				var mid time.Time
				mlx.Scoped(func() {
					h, _ := m.Forward(&batch.Batch{InputIDs: mlx.FromValues(ids, B, L), SeqOffsets: offs, SeqQueryLens: lens}, bl)
					var out *mlx.Array
					if sl, ok := m.(shortListHead); ok {
						out = sl.UnembedTopK(h, 1)
					}
					if out == nil {
						out = m.Unembed(h)
					}
					out = out.Argmax(-1, false)
					mid = time.Now()
					mlx.Eval(out)
				})
				end := time.Now()
				if it == 20 {
					fmt.Printf("B=%d L=%d custom kernel launches %d\n", B, L, len(mlx.KCaptured))
					names := map[string]int{}
					for _, c := range mlx.KCaptured {
						names[c.Name()]++
					}
					for k, v := range names {
						fmt.Printf("   K %s %d\n", k, v)
					}
					timeChain := func(keep func(i int, name string) bool) float64 {
						var ds []time.Duration
						for range 7 {
							mlx.Scoped(func() {
								outs := mlx.ReplayKernelsChained(keep)
								st := time.Now()
								mlx.Eval(outs...)
								ds = append(ds, time.Since(st))
							})
						}
						return median(ds[2:]).Seconds() * 1e3
					}
					fmt.Printf("   chain all %.2f ms\n", timeChain(func(int, string) bool { return true }))
					seen := map[string]bool{}
					for _, c := range mlx.KCaptured {
						if seen[c.Name()] {
							continue
						}
						seen[c.Name()] = true
						name := c.Name()
						fmt.Printf("   chain %-45s %3d launches %.3f ms  e.g.%s\n", name, names[name], timeChain(func(_ int, n string) bool { return n == name }), c.Describe())
					}
					mlx.KCaptureOn, mlx.KCaptured = false, nil
				}
				builds = append(builds, mid.Sub(st))
				evals = append(evals, end.Sub(mid))
				totals = append(totals, end.Sub(st))
				for b := range B {
					if L > 1 {
						commitSpeculation(caches[b], 0, L-1, ctx+1)
					}
					// roll back to ctx
				}
				_ = bl
			}
			if prof != nil {
				pprof.StopCPUProfile()
				prof.Close()
			}
			fmt.Printf("B=%d L=%d build %.2f ms  eval %.2f ms  total %.2f ms\n", B, L, median(builds[6:]).Seconds()*1e3, median(evals[6:]).Seconds()*1e3, median(totals[6:]).Seconds()*1e3)
			for b := range B {
				for _, c := range caches[b] {
					if c != nil {
						c.Free()
					}
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
