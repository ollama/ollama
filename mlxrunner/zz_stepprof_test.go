package mlxrunner

// Local step profiler (not for upstream). Loads a real model and times the
// target forward at decode/verify shapes.
//   STEPPROF_MODEL=inkling-2-mini:26b-a5b-nvfp4 go test ./mlxrunner -run TestStepProf -v -count=1

import (
	"golang.org/x/sys/unix"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model/inkling2"
)

func median(ds []time.Duration) time.Duration {
	s := append([]time.Duration(nil), ds...)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	return s[len(s)/2]
}

func TestStepProf(t *testing.T) {
	name := os.Getenv("STEPPROF_MODEL")
	if name == "" {
		t.Skip("STEPPROF_MODEL not set")
	}
	ctxLen := 1024
	if v := os.Getenv("STEPPROF_CTX"); v != "" {
		ctxLen, _ = strconv.Atoi(v)
	}
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		r := &Runner{}
		weights, err := r.loadModel(name)
		if err != nil {
			return err
		}
		mlx.Eval(weights...)
		mlx.ClearCache()
		m := r.Model
		caches := m.NewCaches()
		layers := cache.Layers(caches)
		pos := 0
		unembed := func(h *mlx.Array) *mlx.Array {
			if os.Getenv("STEPPROF_NOHEAD") != "" {
				return h.AsType(mlx.DTypeFloat32)
			}
			if os.Getenv("STEPPROF_FULLHEAD") == "" {
				if sl, ok := m.(shortListHead); ok {
					if l := sl.UnembedTopK(h, 1); l != nil {
						return l
					}
				}
			}
			return m.Unembed(h)
		}
		forward := func(ids []int32) *mlx.Array {
			b := &batch.Batch{
				InputIDs:     mlx.FromValues(ids, 1, len(ids)),
				SeqOffsets:   []int32{int32(pos)},
				SeqQueryLens: []int32{int32(len(ids))},
			}
			h, _ := m.Forward(b, layers)
			pos += len(ids)
			return unembed(h)
		}
		// prefill
		for pos < ctxLen {
			n := min(2048, ctxLen-pos)
			ids := make([]int32, n)
			for i := range ids {
				ids[i] = int32(1000 + (pos+i)%5000)
			}
			mlx.Scoped(func() { mlx.Eval(forward(ids)) })
		}
		fmt.Printf("model %s, context %d\n", name, pos)

		if v := os.Getenv("STEPPROF_BATCH"); v != "" {
			seqs, _ := strconv.Atoi(v)
			per := 4
			if v := os.Getenv("STEPPROF_BT"); v != "" {
				per, _ = strconv.Atoi(v)
			}
			owners := [][]cache.Cache{caches}
			offsets := []int{pos}
			for len(owners) < seqs {
				c := m.NewCaches()
				l := cache.Layers(c)
				p := 0
				for p < ctxLen {
					n := min(2048, ctxLen-p)
					ids := make([]int32, n)
					for i := range ids {
						ids[i] = int32(1000 + (p+i+len(owners)*13)%5000)
					}
					mlx.Scoped(func() {
						h, _ := m.Forward(&batch.Batch{InputIDs: mlx.FromValues(ids, 1, n), SeqOffsets: []int32{int32(p)}, SeqQueryLens: []int32{int32(n)}}, l)
						mlx.Eval(h)
					})
					p += n
				}
				owners = append(owners, c)
				offsets = append(offsets, p)
			}
			states := func(ls []cache.Layer) []*mlx.Array {
				var out []*mlx.Array
				for _, l := range ls {
					if l != nil {
						out = append(out, l.State()...)
					}
				}
				return out
			}
			timeIt := func(label string, step func(it int)) {
				var ds []time.Duration
				iters := 30
				if v, err := strconv.Atoi(os.Getenv("STEPPROF_ITERS")); err == nil {
					iters = v
				}
				if label[0] == 'b' {
					fmt.Println("batched start")
				}
				for it := 0; it < iters; it++ {
					st := time.Now()
					step(it)
					ds = append(ds, time.Since(st))
				}
				fmt.Printf("%s: %.2f ms\n", label, median(ds[6:]).Seconds()*1e3)
			}
			timeIt(fmt.Sprintf("single 1x%d", seqs*per), func(it int) {
				ids := make([]int32, seqs*per)
				for i := range ids {
					ids[i] = int32(2000 + (it*7+i)%3000)
				}
				spec := os.Getenv("STEPPROF_SPEC") != ""
				before := pos
				if spec {
					scheduleSpeculation(caches, before+1, len(ids)-1)
				}
				mlx.Scoped(func() {
					st := time.Now()
					logits := forward(ids)
					out := append(states(layers), logits.Argmax(-1, false))
					bt := time.Since(st)
					mlx.Eval(out...)
					if it == 20 {
						fmt.Printf("  build %.2f ms, eval wait %.2f ms\n", bt.Seconds()*1e3, (time.Since(st) - bt).Seconds()*1e3)
					}
				})
				if spec {
					commitSpeculation(caches, 1, len(ids)-1, before+1)
					pos = before + 2
				}
			})
			offsets[0] = pos
			timeIt(fmt.Sprintf("batched %dx%d", seqs, per), func(it int) {
				layers, err := cache.Batch(owners)
				if err != nil {
					panic(err)
				}
				ids := make([]int32, seqs*per)
				for i := range ids {
					ids[i] = int32(2000 + (it*7+i)%3000)
				}
				offs, lens := make([]int32, seqs), make([]int32, seqs)
				for i := range offs {
					offs[i], lens[i] = int32(offsets[i]), int32(per)
					offsets[i] += per
				}
				spec := os.Getenv("STEPPROF_SPEC") != ""
				if spec {
					for i, o := range owners {
						scheduleSpeculation(o, int(offs[i])+1, per-1)
					}
				}
				mlx.Scoped(func() {
					capture := it == 20 && os.Getenv("STEPPROF_BREPLAY") != ""
					if capture {
						mlx.KCaptureOn, mlx.KCaptured = true, nil
						mlx.KTraceOn, mlx.KTraceNames = true, nil
					}
					kprof := it == 22 && os.Getenv("STEPPROF_KPROF") != ""
					var k0 int64
					if kprof {
						time.Sleep(20 * time.Millisecond)
						k0 = mlx.CBTraceCount()
					}
					st, c0 := time.Now(), threadCPU()
					h, _ := m.Forward(&batch.Batch{InputIDs: mlx.FromValues(ids, seqs, per), SeqOffsets: offs, SeqQueryLens: lens}, layers)
					out := append(states(layers), unembed(h).Argmax(-1, false))
					bt, bc := time.Since(st), threadCPU()-c0
					mlx.KCaptureOn, mlx.KTraceOn = false, false
					mlx.Eval(out...)
					if kprof {
						time.Sleep(20 * time.Millisecond)
						kprofReport(fmt.Sprintf("%dx%d", seqs, per), k0, mlx.CBTraceCount())
					}
					if capture {
						cnt := map[string]int{}
						for _, n := range mlx.KTraceNames {
							cnt[n]++
						}
						fmt.Printf("  custom launches %d: %v\n", len(mlx.KTraceNames), cnt)
						rt := func(chained bool) float64 {
							var ds []time.Duration
							for rep := 0; rep < 9; rep++ {
								mlx.Scoped(func() {
									t0 := time.Now()
									var outs []*mlx.Array
									if chained {
										outs = mlx.ReplayKernelsChained(func(int, string) bool { return true })
									} else {
										outs = mlx.ReplayKernels(func(int, string) bool { return true })
									}
									mlx.Eval(outs...)
									ds = append(ds, time.Since(t0))
								})
							}
							return median(ds[2:]).Seconds() * 1e3
						}
						call := rt(true)
						fmt.Printf("  replay independent %.2f ms, chained %.2f ms\n", rt(false), call)
						if os.Getenv("STEPPROF_BDELTA") != "" {
							for n, c := range cnt {
								var ds []time.Duration
								for rep := 0; rep < 9; rep++ {
									mlx.Scoped(func() {
										t0 := time.Now()
										if os.Getenv("STEPPROF_INDEP") != "" {
											mlx.Eval(mlx.ReplayKernels(func(_ int, x string) bool { return x != n })...)
										} else {
											mlx.Eval(mlx.ReplayKernelsChained(func(_ int, x string) bool { return x != n })...)
										}
										ds = append(ds, time.Since(t0))
									})
								}
								base := call
								if os.Getenv("STEPPROF_INDEP") != "" {
									base = rt(false)
								}
								d := base - median(ds[2:]).Seconds()*1e3
								fmt.Printf("    %-44s n=%4d chain delta %.2f ms (%.1f us each)\n", n, c, d, d*1e3/float64(c))
							}
						}
						mlx.KCaptured = nil
					}
					if it == 20 {
						fmt.Printf("  build %.2f ms (cpu %.2f), eval wait %.2f ms\n", bt.Seconds()*1e3, bc.Seconds()*1e3, (time.Since(st) - bt).Seconds()*1e3)
					}
				})
				if spec {
					for i, o := range owners {
						commitSpeculation(o, 1, per-1, int(offs[i])+1)
						offsets[i] = int(offs[i]) + 2
					}
				}
			})
			return nil
		}

		if os.Getenv("STEPPROF_KTRACE") != "" {
			krows := []int{1, 8}
			if v := os.Getenv("STEPPROF_KROWS"); v != "" {
				krows = nil
				for _, f := range strings.Split(v, ",") {
					n, _ := strconv.Atoi(f)
					krows = append(krows, n)
				}
			}
			for _, rows := range krows {
				mlx.KTraceOn, mlx.KTraceNames = true, nil
				mlx.Scoped(func() {
					ids := make([]int32, rows)
					for i := range ids {
						ids[i] = int32(2100 + i)
					}
					mlx.Eval(forward(ids).Argmax(-1, false))
				})
				mlx.KTraceOn = false
				cnt := map[string]int{}
				for _, n := range mlx.KTraceNames {
					cnt[n]++
				}
				type kv struct {
					k string
					v int
				}
				var list []kv
				for k, v := range cnt {
					list = append(list, kv{k, v})
				}
				sort.Slice(list, func(i, j int) bool { return list[i].v > list[j].v })
				if os.Getenv("STEPPROF_KSEQ") != "" {
					for i, n := range mlx.KTraceNames {
						fmt.Printf("seq %4d %s\n", i, n)
					}
				}
				fmt.Printf("ktrace rows=%d: %d launches\n", rows, len(mlx.KTraceNames))
				for _, e := range list {
					fmt.Printf("  %5d %s\n", e.v, e.k)
				}
			}
			return nil
		}
		if v := os.Getenv("STEPPROF_REPLAY"); v != "" {
			rows, _ := strconv.Atoi(v)
			mlx.Scoped(func() {
				ids := make([]int32, rows)
				for i := range ids {
					ids[i] = int32(2100 + i*17)
				}
				os.Setenv("INK_NO_EARLY", "1")
				mlx.KCaptureOn, mlx.KCaptured = true, nil
				am := forward(ids).Argmax(-1, false)
				mlx.KCaptureOn = false
				mlx.Eval(am)
				timeIt := func(keep func(int, string) bool) float64 {
					var ds []time.Duration
					for rep := 0; rep < 9; rep++ {
						mlx.Scoped(func() {
							st := time.Now()
							outs := mlx.ReplayKernels(keep)
							if len(outs) > 0 {
								mlx.Eval(outs...)
							}
							ds = append(ds, time.Since(st))
						})
					}
					return median(ds[2:]).Seconds() * 1e3
				}
				cnt := map[string]int{}
				var names []string
				for _, c := range mlx.KCaptured {
					if cnt[c.Name()] == 0 {
						names = append(names, c.Name())
					}
					cnt[c.Name()]++
				}
				uniq, visits := 0, 0
				for _, c := range mlx.KCaptured {
					if c.Name() == "inkling2_short_gather_nvfp4_swiglu" {
						u := map[int32]bool{}
						for _, v := range c.Input(3).AsType(mlx.DTypeInt32).Ints() {
							u[v] = true
						}
						uniq += len(u)
						visits++
					}
				}
				if visits > 0 {
					fmt.Printf("nvfp4 visits %d, mean unique experts %.1f\n", visits, float64(uniq)/float64(visits))
				}
				if os.Getenv("STEPPROF_SHAPES") != "" {
					seen := map[string]int{}
					var order []string
					for _, c := range mlx.KCaptured {
						k := c.Name() + c.Describe()
						if seen[k] == 0 {
							order = append(order, k)
						}
						seen[k]++
					}
					for _, k := range order {
						fmt.Printf("SHAPES n=%3d %s\n", seen[k], k)
					}
					return
				}
				if os.Getenv("STEPPROF_SERIAL") != "" {
					one := func(i int) time.Duration {
						var best time.Duration
						for rep := 0; rep < 5; rep++ {
							mlx.Scoped(func() {
								st := time.Now()
								mlx.Eval(mlx.ReplayKernels(func(j int, _ string) bool { return j == i })...)
								if d := time.Since(st); rep == 0 || d < best {
									best = d
								}
							})
						}
						return best
					}
					// baseline: the cheapest launch class
					base := time.Hour
					for i, c := range mlx.KCaptured {
						if c.Name() == "inkling2_block_residual_mix" {
							if d := one(i); d < base {
								base = d
							}
						}
					}
					sum := map[string]time.Duration{}
					var tot time.Duration
					for i, c := range mlx.KCaptured {
						d := one(i) - base
						sum[c.Name()] += d
						tot += d
					}
					fmt.Printf("serial rows=%d: baseline %.1f us, sum over baseline %.2f ms\n", rows, base.Seconds()*1e6, tot.Seconds()*1e3)
					for _, n := range names {
						fmt.Printf("  %-44s n=%3d %.2f ms (%.1f us each)\n", n, cnt[n], sum[n].Seconds()*1e3, sum[n].Seconds()*1e6/float64(cnt[n]))
					}
					return
				}
				if os.Getenv("STEPPROF_CHAIN") != "" {
					chainTime := func(keep func(int, string) bool) float64 {
						var ds []time.Duration
						for rep := 0; rep < 9; rep++ {
							mlx.Scoped(func() {
								st := time.Now()
								outs := mlx.ReplayKernelsChained(keep)
								if len(outs) > 0 {
									mlx.Eval(outs...)
								}
								ds = append(ds, time.Since(st))
							})
						}
						return median(ds[2:]).Seconds() * 1e3
					}
					call := chainTime(func(int, string) bool { return true })
					fmt.Printf("chained replay rows=%d: %d launches, %.2f ms\n", rows, len(mlx.KCaptured), call)
					for _, n := range names {
						without := chainTime(func(_ int, x string) bool { return x != n })
						fmt.Printf("  %-44s n=%3d chain delta %.2f ms (%.1f us each)\n", n, cnt[n], call-without, (call-without)*1e3/float64(cnt[n]))
					}
					return
				}
				all := timeIt(func(int, string) bool { return true })
				fmt.Printf("replay rows=%d: %d launches, all independent %.2f ms\n", rows, len(mlx.KCaptured), all)
				for _, n := range names {
					only := timeIt(func(_ int, x string) bool { return x == n })
					without := timeIt(func(_ int, x string) bool { return x != n })
					fmt.Printf("  %-44s n=%3d only %.2f ms  all-minus %.2f ms (delta %.2f)\n", n, cnt[n], only, without, all-without)
				}
			})
			os.Unsetenv("INK_NO_EARLY")
			return nil
		}
		if os.Getenv("STEPPROF_LOOP") != "" {
			os.Setenv("INK_NO_EARLY", "1")
			st := time.Now()
			loopN := 300
			fmt.Sscan(os.Getenv("STEPPROF_LOOP"), &loopN)
			fmt.Println("loop start")
			for it := 0; it < loopN; it++ {
				mlx.Scoped(func() { mlx.Eval(forward([]int32{int32(2000 + it)}).Argmax(-1, false)) })
			}
			fmt.Printf("loop: %.2f ms/step\n", time.Since(st).Seconds()*1e3/float64(loopN))
			os.Unsetenv("INK_NO_EARLY")
			return nil
		}
		// synchronous step timing at row counts 1..8 (verify shapes)
		rowList := []int{1, 2, 4, 6, 8}
		if v := os.Getenv("STEPPROF_ROWS"); v != "" {
			rowList = nil
			for _, f := range strings.Split(v, ",") {
				n, _ := strconv.Atoi(f)
				rowList = append(rowList, n)
			}
		}
		for _, rows := range rowList {
			var ds []time.Duration
			for it := 0; it < 24; it++ {
				ids := make([]int32, rows)
				for i := range ids {
					ids[i] = int32(2000 + (it*7+i)%3000)
				}
				start := time.Now()
				mlx.Scoped(func() {
					logits := forward(ids)
					mlx.Eval(logits.Argmax(-1, false))
				})
				ds = append(ds, time.Since(start))
			}
			md := median(ds[4:])
			fmt.Printf("rows=%d sync step median %.2f ms (%.1f steps/s)\n", rows, md.Seconds()*1e3, 1/md.Seconds())
		}

		for _, rows := range []int{1, 8} {
			if os.Getenv("STEPPROF_HEADONLY") == "" {
				break
			}
			hid := mlx.Zeros(mlx.DTypeBFloat16, 1, rows, 2304).Add(mlx.FromValues([]float32{0.01}, 1).AsType(mlx.DTypeBFloat16))
			mlx.Eval(hid)
			var ds []time.Duration
			for it := 0; it < 20; it++ {
				st := time.Now()
				mlx.Scoped(func() { mlx.Eval(unembed(hid).Argmax(-1, false)) })
				ds = append(ds, time.Since(st))
			}
			fmt.Printf("head only rows=%d: %.2f ms\n", rows, median(ds[4:]).Seconds()*1e3)
		}
		if os.Getenv("STEPPROF_ROUTES") != "" {
			for _, rows := range []int{1, 2, 4, 8} {
				inkling2.ProbeRouteOn, inkling2.ProbeRoutes = true, nil
				mlx.Scoped(func() {
					ids := make([]int32, rows)
					for i := range ids {
						ids[i] = int32(2500 + i*13)
					}
					l := forward(ids)
					var keep []*mlx.Array
					keep = append(keep, l)
					keep = append(keep, inkling2.ProbeRoutes...)
					mlx.Eval(keep...)
					tot, runs := 0, 0
					for _, r := range inkling2.ProbeRoutes {
						u := map[int32]int{}
						for _, v := range r.AsType(mlx.DTypeInt32).Ints() {
							u[v]++
						}
						tot += len(u)
						for _, k := range u {
							runs += (k + 3) / 4
						}
					}
					fmt.Printf("  chunk4 runs/visit %.1f\n", float64(runs)/float64(len(inkling2.ProbeRoutes)))
					fmt.Printf("routes rows=%d: visits %d, mean unique experts/visit %.1f (x%.2f of 1 row)\n", rows, len(inkling2.ProbeRoutes), float64(tot)/float64(len(inkling2.ProbeRoutes)), float64(tot)/float64(len(inkling2.ProbeRoutes))/8)
				})
				inkling2.ProbeRouteOn, inkling2.ProbeRoutes = false, nil
			}
		}
		// host graph-build time for a one-row step, then eval time separately
		for _, early := range []bool{true, false} {
			if !early {
				os.Setenv("INK_NO_EARLY", "1")
			} else {
				os.Unsetenv("INK_NO_EARLY")
		if path := os.Getenv("STEPPROF_GRAPH"); path != "" {
			os.Setenv("INK_NO_EARLY", "1")
			mlx.Scoped(func() {
				gids := []int32{4321}
				if os.Getenv("STEPPROF_GRAPH_ROWS") == "2" {
					gids = []int32{4321, 4322}
				}
				logits := forward(gids)
				am := logits.Argmax(-1, false)
				mlx.PrintGraphTo(path, am)
				mlx.Eval(am)
			})
			os.Unsetenv("INK_NO_EARLY")
		}
			}
			var build, buildCPU, eval, encs, cpus []time.Duration
			var ops int
			for it := 0; it < 16; it++ {
				mlx.Scoped(func() {
					before := mlx.LiveArrays()
					var rb0, rb1 unix.Timespec
					unix.ClockGettime(unix.CLOCK_THREAD_CPUTIME_ID, &rb0)
					start := time.Now()
					logits := forward([]int32{int32(3000 + it)})
					am := logits.Argmax(-1, false)
					build = append(build, time.Since(start))
					unix.ClockGettime(unix.CLOCK_THREAD_CPUTIME_ID, &rb1)
					buildCPU = append(buildCPU, time.Duration(rb1.Nano()-rb0.Nano()))
					ops = mlx.LiveArrays() - before
					var ru0, ru1 syscall.Rusage
					syscall.Getrusage(syscall.RUSAGE_SELF, &ru0)
					s2 := time.Now()
					mlx.AsyncEval(am)
					enc := time.Since(s2)
					syscall.Getrusage(syscall.RUSAGE_SELF, &ru1)
					cpu := time.Duration(ru1.Utime.Nano()-ru0.Utime.Nano()+ru1.Stime.Nano()-ru0.Stime.Nano())
					cpus = append(cpus, cpu)
					mlx.Eval(am)
					eval = append(eval, time.Since(s2))
					encs = append(encs, enc)
				})
			}
			fmt.Printf("rows=1 early=%v: host graph build %.2f ms, asynceval(encode+commit) %.2f ms (process cpu %.2f ms), total eval %.2f ms, live arrays created %d, build cpu %.2f ms\n", early, median(build[2:]).Seconds()*1e3, median(encs[2:]).Seconds()*1e3, median(cpus[2:]).Seconds()*1e3, median(eval[2:]).Seconds()*1e3, ops, median(buildCPU[2:]).Seconds()*1e3)
		}
		os.Unsetenv("INK_NO_EARLY")

		// pipelined one-row decode (next step built while previous runs)
		var tok *mlx.Array = mlx.FromValues([]int32{1234}, 1, 1)
		n := 64
		start := time.Now()
		var prev *mlx.Array
		for i := 0; i < n; i++ {
			b := &batch.Batch{InputIDs: tok, SeqOffsets: []int32{int32(pos)}, SeqQueryLens: []int32{1}}
			h, _ := m.Forward(b, layers)
			pos++
			next := unembed(h).Argmax(-1, false).AsType(mlx.DTypeInt32)
			mlx.AsyncEval(next)
			if prev != nil {
				_ = prev.Ints()
			}
			prev, tok = next, next
		}
		_ = prev.Ints()
		el := time.Since(start)
		fmt.Printf("rows=1 pipelined decode %.2f ms/token (%.1f tok/s)\n", el.Seconds()*1e3/float64(n), float64(n)/el.Seconds())
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

// kprofReport sums command buffer GPU time by kernel names, for runs with
// MLX_MAX_OPS_PER_BUFFER=1 and INK_CBTRACE=1.
func kprofReport(label string, from, to int64) {
	type agg struct {
		n   int
		sum float64
	}
	by := map[string]*agg{}
	var total, first, last float64
	for i := from; i < to; i++ {
		s, e := mlx.CBTraceGet(i)
		if i == from {
			first = s
		}
		last = max(last, e)
		name := mlx.CBTraceName(i)
		if name == "" {
			name = "(none)"
		}
		a := by[name]
		if a == nil {
			a = &agg{}
			by[name] = a
		}
		a.n++
		a.sum += e - s
		total += e - s
	}
	names := make([]string, 0, len(by))
	for k := range by {
		names = append(names, k)
	}
	sort.Slice(names, func(i, j int) bool { return by[names[i]].sum > by[names[j]].sum })
	fmt.Printf("kprof %s: %d buffers, busy %.2f ms, span %.2f ms\n", label, to-from, total*1e3, (last-first)*1e3)
	for _, k := range names {
		a := by[k]
		fmt.Printf("  %8.1f us  n=%4d  %6.1f us/each  %s\n", a.sum*1e6, a.n, a.sum*1e6/float64(a.n), k)
	}
}
