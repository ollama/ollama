package inkling2

// Local probe (not for upstream): ZZ_GB=1 times the NVFP4 gate/up gather at
// verification shapes with realistic expert sharing.

import (
	"strconv"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

var zzLeaderSwiGLU = mlx.NewKernel(mlx.KernelSpec{
	Name:    "zz_swiglu_leaders",
	Inputs:  append(slices.Clone(shortGatherNVFP4SwiGLUKernel.Spec().Inputs), "leaders"),
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: shortGatherNVFP4SwiGLUKernel.Spec().Metal.Header,
		Source: strings.Replace(shortGatherSwiGLUSource, "route = threadgroup_position_in_grid.y", "route = uint(leaders[threadgroup_position_in_grid.y])", 1)},
})

var zzDenseGateUp = mlx.NewKernel(mlx.KernelSpec{
	Name:   "zz_dense_gate_up",
	Inputs: nvfp4MatrixGateUp.Spec().Inputs, Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: nvfp4MatrixGateUp.Spec().Metal.Header,
		Source: strings.Replace(nvfp4MatrixMetalSource, "if (count <= sparseSlots) {", "if (false) {", 1)},
})

var zzSparse8GateUp = mlx.NewKernel(mlx.KernelSpec{
	Name:   "zz_sparse8_gate_up",
	Inputs: nvfp4MatrixGateUp.Spec().Inputs, Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: nvfp4MatrixGateUp.Spec().Metal.Header,
		Source: strings.Replace(nvfp4MatrixMetalSource, "constexpr uint sparseSlots = 4;", "constexpr uint sparseSlots = 8;", 1)},
})

var zzInlineGateUp = mlx.NewKernel(mlx.KernelSpec{
	Name:   "zz_inline_gate_up",
	Inputs: nvfp4MatrixGateUp.Spec().Inputs, Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: nvfp4MatrixGateUp.Spec().Metal.Header,
		Source: strings.Replace(strings.Replace(nvfp4MatrixMetalSource,
			"const uint meta = route * (TileRows + 1);\nconst uint count = route_table[meta];\nif (count == 0) return;",
			"const uint meta = 0; uint owners0[4]; const uint count = expert_run<4>(ids, ids_shape[0] * ids_shape[1], route, expert, thread_index_in_simdgroup, owners0);\nif (count == 0) return;", 1),
			"for (uint j = 0; j < sparseSlots; ++j) owners[j] = route_table[meta + 1 + j];", "for (uint j = 0; j < sparseSlots; ++j) owners[j] = owners0[j];", 1)},
})

func zzPadded(kb int) *mlx.Kernel {
	spec := shortGatherNVFP4SwiGLUTable.Spec()
	pad := fmt.Sprintf("threadgroup float zzpad[%d];\nif (threadgroup_position_in_grid.y > 100000) { zzpad[thread_index_in_threadgroup] = 1.0f; threadgroup_barrier(mem_flags::mem_threadgroup); y[0] = bfloat(zzpad[thread_index_in_threadgroup ^ 1]); }\n", kb*256)
	return mlx.NewKernel(mlx.KernelSpec{Name: fmt.Sprintf("zz_padded_%d", kb), Inputs: spec.Inputs, Outputs: spec.Outputs,
		Metal: mlx.KernelSource{Header: spec.Metal.Header, Source: pad + spec.Metal.Source}})
}

var zzPads = map[int]*mlx.Kernel{4: zzPadded(4), 8: zzPadded(8), 14: zzPadded(14), 20: zzPadded(20)}

func (p *nvfp4ExpertPlan) projectWith(k *mlx.Kernel, x, weight, scales, xmax, maxima, denominator, scores *mlx.Array, gateCap, upCap float32, maxProduct int) *mlx.Array {
	rows, topK := p.indices.Dim(0), p.indices.Dim(1)
	return p.project(x, weight, scales, k, 1, 2304, topK, 32,
		[]*mlx.Array{xmax, maxima, denominator.Reshape(1), scores}, []mlx.KernelIntArg{
			{Name: "XmaxStride", Value: topK},
			{Name: "MaxProduct", Value: maxProduct},
			{Name: "GateCapBits", Value: int(math.Float32bits(gateCap))},
			{Name: "UpCapBits", Value: int(math.Float32bits(upCap))},
		}, mlx.KernelOutput{Name: "inkling_expert_gated", Shape: []int32{int32(rows * topK), 1152}, DType: mlx.DTypeBFloat16})
}

func zzPoolRoutes(r *rand.Rand, rows, topK, experts, pool int) ([]int32, *mlx.Array) {
	p := r.Perm(experts)[:pool]
	ids := make([]int32, 0, rows*topK)
	for range rows {
		for _, i := range r.Perm(pool)[:topK] {
			ids = append(ids, int32(p[i]))
		}
	}
	return ids, mlx.FromValues(ids, rows, topK)
}

func TestZZGatherBench(t *testing.T) {
	if os.Getenv("ZZ_GB") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(1, 2))
		const experts, topK, channels, width, maxProduct = 128, 8, 2304, 2304, 1536
		weight, scales := shortGatherBank(r, "nvfp4", experts, channels, width)
		maxima := patternArray(mlx.DTypeFloat32, []int{experts}, 3, 0.25, 7, 17)
		denominator := mlx.FromValue(float32(2688)).Reshape(1)
		mlx.Eval(weight, scales, maxima, denominator)
		rowList := []int{1, 2, 4, 8}
		if v := os.Getenv("ZZ_GB_ROWS"); v != "" {
			rowList = nil
			for _, f := range strings.Split(v, ",") {
				n, _ := strconv.Atoi(f)
				rowList = append(rowList, n)
			}
		}
		for _, rows := range rowList {
			pool := map[int]int{1: 8, 2: 12, 4: 16, 8: 34, 12: 41, 16: 47}[rows]
			const L = 44
			type in struct{ x, xmax, ids, scores, leaders *mlx.Array; uniq, nl int }
			var ins []in
			for range L {
				values := make([]float32, rows*width)
				for i := range values {
					values[i] = float32(r.NormFloat64())
				}
				x, xmax := mlx.QuantizeNVFP4Activation4Over6(mlx.FromValues(values, rows, 1, 1, width).AsType(mlx.DTypeBFloat16), maxProduct)
				raw, ids := zzPoolRoutes(r, rows, topK, experts, pool)
				scores := patternArray(mlx.DTypeFloat32, []int{rows, topK}, 0.5, 0.05, 5, 11)
				plan, _ := planShortGather(x, weight, scales, ids, "nvfp4", mlx.KernelArchitecture())
				seen := map[int32]int{}
				var leaders []int32
				for i, e := range raw {
					if seen[e]%plan.chunk == 0 {
						leaders = append(leaders, int32(i))
					}
					seen[e]++
				}
				la := mlx.FromValues(leaders, len(leaders))
				mlx.Eval(x, xmax, ids, scores, la)
				ins = append(ins, in{x: x, xmax: xmax, ids: ids, scores: scores, leaders: la, uniq: len(seen), nl: len(leaders)})
			}
			uniq, nl := 0, 0
			for _, v := range ins {
				uniq += v.uniq
				nl += v.nl
			}
			bytes := float64(uniq) / L * float64(channels*width) * (0.5 + 1.0/16)
			timeIt := func(f func(v in) *mlx.Array) float64 {
				var ds []time.Duration
				for rep := 0; rep < 12; rep++ {
					mlx.Scoped(func() {
						st := time.Now()
						var outs []*mlx.Array
						for _, v := range ins {
							outs = append(outs, f(v))
						}
						mlx.Eval(outs...)
						ds = append(ds, time.Since(st))
					})
				}
				slices.Sort(ds)
				return ds[len(ds)/2].Seconds() * 1e6 / L
			}
			stock := func(v in) *mlx.Array {
				return shortGatherNVFP4SwiGLU(v.x, weight, scales, v.ids, v.xmax, maxima, denominator, v.scores, topK, 4, 25, maxProduct)
			}
			lead := func(v in) *mlx.Array {
				plan, _ := planShortGather(v.x, weight, scales, v.ids, "nvfp4", mlx.KernelArchitecture())
				l := plan.launch([]*mlx.Array{v.x, weight, scales, v.ids, v.xmax, maxima, denominator, v.scores, v.leaders},
					[]mlx.KernelIntArg{{Name: "XmaxStride", Value: topK}, {Name: "MaxProduct", Value: maxProduct},
						{Name: "GateCapBits", Value: int(math.Float32bits(4))}, {Name: "UpCapBits", Value: int(math.Float32bits(25))}},
					mlx.KernelOutput{Name: "y", Shape: []int32{int32(plan.routes), int32(channels / 2)}, DType: mlx.DTypeBFloat16})
				l.Grid[1] = v.leaders.Dim(0)
				out, _ := zzLeaderSwiGLU.ApplyMetal(l)
				return out[0]
			}
			// exactness of the leader variant on the routes it writes: all of them
			mlx.Scoped(func() {
				a, b := stock(ins[0]), lead(ins[0])
				if err := requireExact("leaders", b, a); err != nil {
					t.Fatal(err)
				}
			})
			if os.Getenv("ZZ_GB_SWEEP") != "" && rows >= 2 {
				for _, tu := range [][3]int{{4, 4, 2}, {2, 4, 2}, {2, 8, 2}, {4, 8, 2}, {2, 8, 4}, {4, 4, 1}, {2, 4, 1}, {4, 8, 1}, {2, 8, 1}, {8, 4, 2}, {8, 4, 1}, {2, 16, 2}, {4, 2, 2}, {2, 4, 3}, {4, 4, 3}} {
					f := func(v in) *mlx.Array {
						plan, _ := planShortGather(v.x, weight, scales, v.ids, "nvfp4", mlx.KernelArchitecture())
						plan.outputs, plan.simdgroups, plan.chunk = tu[0], tu[1], min(tu[2], rows)
						return plan.swiglu(v.x, weight, scales, v.ids, v.xmax, maxima, denominator, v.scores, topK, 4, 25, maxProduct)
					}
					ok := true
					mlx.Scoped(func() {
						if err := requireExact("tune", f(ins[0]), stock(ins[0])); err != nil {
							ok = false
						}
					})
					tt := timeIt(f)
					fmt.Printf("   rows=%d outputs=%d sg=%d chunk=%d: %.1f us (%.0f GB/s) exact=%v\n", rows, tu[0], tu[1], tu[2], tt, bytes/tt/1e3, ok)
				}
			}
			short := func(v in) *mlx.Array {
				return newNVFP4ShortPlan(v.ids).GateUp(v.x, weight, scales, v.xmax, maxima, denominator, v.scores, 4, 25, maxProduct)
			}
			for i := range ins {
				mlx.Scoped(func() {
					if err := requireExact("short plan", short(ins[i]), stock(ins[i])); err != nil {
						t.Fatal(err)
					}
				})
			}
			tsp := timeIt(short)
			fmt.Printf("rows=%d short plan: %.1f us (%.0f GB/s)\n", rows, tsp, bytes/tsp/1e3)
			stockTable := func(v in) *mlx.Array {
				plan, _ := planShortGather(v.x, weight, scales, v.ids, "nvfp4", mlx.KernelArchitecture())
				table := shortGatherRouteTableFor(v.ids, plan.chunk)
				l := plan.launch([]*mlx.Array{v.x, weight, scales, v.ids, v.xmax, maxima, denominator, v.scores, table},
					[]mlx.KernelIntArg{{Name: "XmaxStride", Value: topK}, {Name: "MaxProduct", Value: maxProduct},
						{Name: "GateCapBits", Value: int(math.Float32bits(4))}, {Name: "UpCapBits", Value: int(math.Float32bits(25))}},
					mlx.KernelOutput{Name: "y", Shape: []int32{int32(plan.routes), int32(channels / 2)}, DType: mlx.DTypeBFloat16})
				out, _ := shortGatherNVFP4SwiGLUTable.ApplyMetal(l)
				return out[0]
			}
			tst := timeIt(stockTable)
			fmt.Printf("rows=%d stock+table %.1f us (%.0f GB/s)\n", rows, tst, bytes/tst/1e3)
			for _, kb := range []int{4, 8, 14, 20} {
				padded := func(v in) *mlx.Array {
					plan, _ := planShortGather(v.x, weight, scales, v.ids, "nvfp4", mlx.KernelArchitecture())
					table := shortGatherRouteTableFor(v.ids, plan.chunk)
					l := plan.launch([]*mlx.Array{v.x, weight, scales, v.ids, v.xmax, maxima, denominator, v.scores, table},
						[]mlx.KernelIntArg{{Name: "XmaxStride", Value: topK}, {Name: "MaxProduct", Value: maxProduct},
							{Name: "GateCapBits", Value: int(math.Float32bits(4))}, {Name: "UpCapBits", Value: int(math.Float32bits(25))}},
						mlx.KernelOutput{Name: "y", Shape: []int32{int32(plan.routes), int32(channels / 2)}, DType: mlx.DTypeBFloat16})
					out, _ := zzPads[kb].ApplyMetal(l)
					return out[0]
				}
				tp := timeIt(padded)
				fmt.Printf("rows=%d stock+table pad %dKB %.1f us (%.0f GB/s)\n", rows, kb, tp, bytes/tp/1e3)
			}
			ts, tl := timeIt(stock), timeIt(lead)
			fmt.Printf("rows=%d unique %.1f leaders %.1f: stock %.1f us (%.0f GB/s)  leaders %.1f us (%.0f GB/s)\n",
				rows, float64(uniq)/L, float64(nl)/L, ts, bytes/ts/1e3, tl, bytes/tl/1e3)
		}
	})
}

// ZZ_GB2=1 sweeps the plain (down and MXFP8) gathers.
func TestZZGatherBench2(t *testing.T) {
	if os.Getenv("ZZ_GB2") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(3, 4))
		const experts, topK = 128, 8
		for _, c := range []struct {
			mode            string
			channels, width int
			perRoute        bool
		}{{"nvfp4", 2304, 1152, true}, {"mxfp8", 2304, 2304, false}, {"mxfp8", 2304, 1152, true}} {
			weight, scales := shortGatherBank(r, c.mode, experts, c.channels, c.width)
			mlx.Eval(weight, scales)
			per := 0.5 + 1.0/16
			if c.mode == "mxfp8" {
				per = 1 + 1.0/32
			}
			rowList := []int{1, 2, 4, 8}
			if v := os.Getenv("ZZ_GB_ROWS"); v != "" {
				rowList = nil
				for _, f := range strings.Split(v, ",") {
					n, _ := strconv.Atoi(f)
					rowList = append(rowList, n)
				}
			}
			for _, rows := range rowList {
				pool := map[int]int{1: 8, 2: 12, 4: 16, 8: 34, 12: 41, 16: 47}[rows]
				const L = 44
				type in struct{ x, ids *mlx.Array }
				var ins []in
				uniq := 0
				for range L {
					vec := 1
					if c.perRoute {
						vec = topK
					}
					x, _, _, _ := shortGatherInput(c.mode, rows, vec, c.width)
					raw, ids := zzPoolRoutes(r, rows, topK, experts, pool)
					u := map[int32]bool{}
					for _, e := range raw {
						u[e] = true
					}
					uniq += len(u)
					mlx.Eval(x, ids)
					ins = append(ins, in{x, ids})
				}
				bytes := float64(uniq) / L * float64(c.channels*c.width) * per
				timeIt := func(f func(v in) *mlx.Array) float64 {
					var ds []time.Duration
					for rep := 0; rep < 12; rep++ {
						mlx.Scoped(func() {
							st := time.Now()
							var outs []*mlx.Array
							for _, v := range ins {
								outs = append(outs, f(v))
							}
							mlx.Eval(outs...)
							ds = append(ds, time.Since(st))
						})
					}
					slices.Sort(ds)
					return ds[len(ds)/2].Seconds() * 1e6 / L
				}
				stock := func(v in) *mlx.Array { return shortGatherQMM(v.x, weight, scales, v.ids, c.mode) }
				ts := timeIt(stock)
				plan, _ := planShortGather(ins[0].x, weight, scales, ins[0].ids, c.mode, mlx.KernelArchitecture())
				fmt.Printf("%s %dx%d perRoute=%v rows=%d: stock (o%d sg%d c%d) %.1f us (%.0f GB/s)\n", c.mode, c.channels, c.width, c.perRoute, rows, plan.outputs, plan.simdgroups, plan.chunk, ts, bytes/ts/1e3)
				if c.mode == "nvfp4" && c.perRoute {
					f := func(v in) *mlx.Array { return newNVFP4ShortPlan(v.ids).Down(v.x, weight, scales) }
					for i := range ins {
						mlx.Scoped(func() {
							if err := requireExact("short plan", f(ins[i]), stock(ins[i])); err != nil {
								t.Fatal(err)
							}
						})
					}
					tt := timeIt(f)
					fmt.Printf("   short plan down: %.1f us (%.0f GB/s)\n", tt, bytes/tt/1e3)
					continue
				}
				for _, tu := range [][3]int{{2, 2, 2}, {4, 4, 2}, {2, 4, 2}, {4, 8, 2}, {2, 8, 2}, {4, 2, 2}, {4, 4, 4}, {2, 4, 4}, {4, 8, 4}, {4, 4, 1}, {8, 4, 2}, {1, 4, 2}, {1, 8, 2}, {2, 2, 4}, {4, 2, 4}, {4, 4, 8}} {
					if rows == 1 && tu[2] > 1 {
						continue
					}
					f := func(v in) *mlx.Array {
						p, _ := planShortGather(v.x, weight, scales, v.ids, c.mode, mlx.KernelArchitecture())
						p.outputs, p.simdgroups, p.chunk = tu[0], tu[1], min(tu[2], rows)
						return p.qmm(v.x, weight, scales, v.ids)
					}
					ok := true
					mlx.Scoped(func() {
						if err := requireExact("tune", f(ins[0]), stock(ins[0])); err != nil {
							ok = false
						}
					})
					tt := timeIt(f)
					fmt.Printf("   o%d sg%d c%d: %.1f us (%.0f GB/s) exact=%v\n", tu[0], tu[1], tu[2], tt, bytes/tt/1e3, ok)
				}
			}
		}
	})
}

// ZZ_GB3=1: all four gathers, rows 1..8 and 16, a fixed candidate set.
func TestZZGatherBench3(t *testing.T) {
	if os.Getenv("ZZ_GB3") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(3, 4))
		const experts, topK, maxProduct = 128, 8, 1536
		maxima := patternArray(mlx.DTypeFloat32, []int{experts}, 3, 0.25, 7, 17)
		denominator := mlx.FromValue(float32(2688)).Reshape(1)
		cands := [][3]int{{4, 4, 4}, {8, 2, 4}, {8, 4, 4}, {8, 1, 4}, {8, 2, 2}, {8, 4, 2}, {16, 1, 2}, {16, 2, 2}, {8, 2, 1}, {8, 4, 1}}
		for _, c := range []struct {
			name            string
			mode            string
			channels, width int
			perRoute        bool
		}{{"nvfp4-swiglu", "nvfp4", 2304, 2304, false}, {"nvfp4-down", "nvfp4", 2304, 1152, true}, {"mxfp8-up", "mxfp8", 2304, 2304, false}, {"mxfp8-down", "mxfp8", 2304, 1152, true}} {
			weight, scales := shortGatherBank(r, c.mode, experts, c.channels, c.width)
			mlx.Eval(weight, scales, maxima, denominator)
			for _, rows := range zzRows() {
				pool := 8 + rows*2
				const L = 44
				type in struct{ x, xmax, ids, scores *mlx.Array }
				var ins []in
				for range L {
					vec := 1
					if c.perRoute {
						vec = topK
					}
					var x, xmax *mlx.Array
					if c.name == "nvfp4-swiglu" {
						values := make([]float32, rows*c.width)
						for i := range values {
							values[i] = float32(r.NormFloat64())
						}
						x, xmax = mlx.QuantizeNVFP4Activation4Over6(mlx.FromValues(values, rows, 1, 1, c.width).AsType(mlx.DTypeBFloat16), maxProduct)
					} else {
						x, _, _, _ = shortGatherInput(c.mode, rows, vec, c.width)
					}
					_, ids := zzPoolRoutes(r, rows, topK, experts, min(pool, experts))
					scores := patternArray(mlx.DTypeFloat32, []int{rows, topK}, 0.5, 0.05, 5, 11)
					mlx.Eval(x, ids, scores)
					if xmax != nil {
						mlx.Eval(xmax)
					}
					ins = append(ins, in{x, xmax, ids, scores})
				}
				run := func(v in, tu *[3]int) *mlx.Array {
					p, ok := planShortGather(v.x, weight, scales, v.ids, c.mode, mlx.KernelArchitecture())
					if !ok {
						return nil
					}
					if tu != nil {
						p.outputs, p.simdgroups, p.chunk = tu[0], tu[1], min(tu[2], rows)
					}
					if c.name == "nvfp4-swiglu" {
						return p.swiglu(v.x, weight, scales, v.ids, v.xmax, maxima, denominator, v.scores, topK, 4, 25, maxProduct)
					}
					return p.qmm(v.x, weight, scales, v.ids)
				}
				serial := os.Getenv("ZZ_SERIAL") != ""
				timeIt := func(tu *[3]int) float64 {
					var ds []time.Duration
					for rep := 0; rep < 10; rep++ {
						mlx.Scoped(func() {
							st := time.Now()
							var outs []*mlx.Array
							var prev *mlx.Array
							for _, v := range ins {
								if serial && prev != nil {
									dep := mlx.MulScalar(prev.Reshape(-1).Slice(mlx.Slice(0, 1)).AsType(mlx.DTypeFloat32), 0)
									v.x = v.x.Add(dep)
								}
								prev = run(v, tu)
								outs = append(outs, prev)
							}
							mlx.Eval(outs...)
							ds = append(ds, time.Since(st))
						})
					}
					slices.Sort(ds)
					return ds[len(ds)/2].Seconds() * 1e6 / L
				}
				p, _ := planShortGather(ins[0].x, weight, scales, ins[0].ids, c.mode, mlx.KernelArchitecture())
				ts := timeIt(nil)
				best, bt := "stock", ts
				for _, tu := range cands {
					if rows == 1 && tu[2] > 1 {
						continue
					}
					if c.channels%(tu[0]*tu[1]) != 0 {
						continue
					}
					exact := true
					mlx.Scoped(func() {
						if err := requireExact("tune", run(ins[0], &tu), run(ins[0], nil)); err != nil {
							exact = false
						}
					})
					tt := timeIt(&tu)
					if exact && tt < bt {
						best, bt = fmt.Sprintf("o%d sg%d c%d", tu[0], tu[1], tu[2]), tt
					}
				}
				fmt.Printf("%-13s rows=%2d stock(o%d sg%d c%d) %6.1f us  best %-12s %6.1f us (%.0f%%)\n", c.name, rows, p.outputs, p.simdgroups, p.chunk, ts, best, bt, 100*(1-bt/ts))
			}
		}
	})
}

func zzRows() []int {
	if v := os.Getenv("ZZ_ROWS"); v != "" {
		var out []int
		for _, f := range strings.Split(v, ",") {
			var n int
			fmt.Sscan(f, &n)
			out = append(out, n)
		}
		return out
	}
	return []int{1, 2, 3, 4, 5, 6, 7, 8, 16}
}

// ZZ_BW=1: streaming bandwidth of a plain read-reduce and of a copy.
func TestZZBandwidth(t *testing.T) {
	if os.Getenv("ZZ_BW") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		for _, mb := range []int{16, 64, 256, 1024} {
			n := mb << 20 / 4
			var xs []*mlx.Array
			for i := 0; i < 4; i++ {
				x := mlx.Zeros(mlx.DTypeUint32, n).Add(uint32Scalar(uint32(i)))
				mlx.Eval(x)
				xs = append(xs, x)
			}
			var ds, dc []time.Duration
			for rep := 0; rep < 12; rep++ {
				mlx.Scoped(func() {
					st := time.Now()
					mlx.Eval(mlx.Sum(xs[rep%4].AsType(mlx.DTypeFloat32), 0, false))
					ds = append(ds, time.Since(st))
				})
				mlx.Scoped(func() {
					st := time.Now()
					mlx.Eval(xs[(rep+1)%4].Add(uint32Scalar(1)))
					dc = append(dc, time.Since(st))
				})
			}
			slices.Sort(ds)
			slices.Sort(dc)
			fmt.Printf("%5d MB: sum %.1f us (%.0f GB/s read)  add %.1f us (%.0f GB/s r+w)\n", mb, ds[6].Seconds()*1e6, float64(mb<<20)/ds[6].Seconds()/1e9, dc[6].Seconds()*1e6, float64(2*mb<<20)/dc[6].Seconds()/1e9)
		}
	})
}

// ZZ_CHAIN=1: GPU cost of a dependent launch.
func TestZZChain(t *testing.T) {
	if os.Getenv("ZZ_CHAIN") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		for _, n := range []int{100, 400, 800} {
			for _, size := range []int{2304, 8 * 2304 * 4} {
				var ds []time.Duration
				for rep := 0; rep < 7; rep++ {
					mlx.Scoped(func() {
						x := mlx.Zeros(mlx.DTypeFloat32, size)
						mlx.Eval(x)
						st := time.Now()
						for i := 0; i < n; i++ {
							x = mlx.MulScalar(x, 1.0001)
						}
						mlx.Eval(x)
						ds = append(ds, time.Since(st))
					})
				}
				slices.Sort(ds)
				fmt.Printf("chain n=%d size=%d: %.2f ms (%.2f us/launch)\n", n, size, ds[3].Seconds()*1e3, ds[3].Seconds()*1e6/float64(n))
			}
		}
	})
}

// ZZ_GCHAIN=1 times 44 dependent gate/up -> quantize -> down chains, the way
// a forward runs them, so each launch's latency counts.
func TestZZGatherChain(t *testing.T) {
	if os.Getenv("ZZ_GCHAIN") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(1, 2))
		const experts, topK, maxProduct = 128, 8, 1536
		gw, gs := shortGatherBank(r, "nvfp4", experts, 2304, 2304)
		dw, ds := shortGatherBank(r, "nvfp4", experts, 2304, 1152)
		maxima := patternArray(mlx.DTypeFloat32, []int{experts}, 3, 0.25, 7, 17)
		denominator := mlx.FromValue(float32(2688)).Reshape(1)
		mlx.Eval(gw, gs, dw, ds, maxima, denominator)
		rowList := []int{1, 2, 4, 8}
		if v := os.Getenv("ZZ_GB_ROWS"); v != "" {
			rowList = nil
			for _, f := range strings.Split(v, ",") {
				n, _ := strconv.Atoi(f)
				rowList = append(rowList, n)
			}
		}
		for _, rows := range rowList {
			pool := map[int]int{1: 8, 2: 12, 4: 16, 8: 34, 12: 41, 16: 47}[rows]
			const L = 44
			values := make([]float32, rows*2304)
			for i := range values {
				values[i] = float32(r.NormFloat64())
			}
			x, xmax := mlx.QuantizeNVFP4Activation4Over6(mlx.FromValues(values, rows, 1, 1, 2304).AsType(mlx.DTypeBFloat16), maxProduct)
			scores := patternArray(mlx.DTypeFloat32, []int{rows, topK}, 0.5, 0.05, 5, 11)
			var ids []*mlx.Array
			for range L {
				_, a := zzPoolRoutes(r, rows, topK, experts, pool)
				ids = append(ids, a)
			}
			mlx.Eval(append(ids, x, xmax, scores)...)
			run := func(short bool) float64 {
				var dsz []time.Duration
				for rep := 0; rep < 15; rep++ {
					mlx.Scoped(func() {
						st := time.Now()
						s := scores
						var last *mlx.Array
						for i := range L {
							var g, d *mlx.Array
							var plan *nvfp4ExpertPlan
							if short {
								plan = newNVFP4ShortPlan(ids[i])
								g = plan.GateUp(x, gw, gs, xmax, maxima, denominator, s, 4, 25, maxProduct)
							} else {
								g = shortGatherNVFP4SwiGLU(x, gw, gs, ids[i], xmax, maxima, denominator, s, topK, 4, 25, maxProduct)
							}
							dx, _ := mlx.QuantizeNVFP4Activation4Over6(g, maxProduct)
							dx = dx.Reshape(rows, topK, 1, 1152)
							if short {
								d = plan.Down(dx, dw, ds)
							} else {
								d = shortGatherQMM(dx, dw, ds, ids[i], "nvfp4")
							}
							s = d.Reshape(-1).Slice(mlx.Slice(0, rows*topK)).Reshape(rows, topK)
							last = d
						}
						mlx.Eval(last)
						dsz = append(dsz, time.Since(st))
					})
				}
				slices.Sort(dsz)
				return dsz[len(dsz)/2].Seconds() * 1e3
			}
			a, b := run(false), run(true)
			fmt.Printf("chain rows=%d: stock %.2f ms  short plan %.2f ms\n", rows, a, b)
		}
	})
}
