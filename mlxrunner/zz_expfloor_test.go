package mlxrunner

// Local probe (not for upstream): times a forward's expert products against
// launches that only stream the same experts' weight bytes, in the same
// chained order, on the model's own weight arrays.
//   EXPFLOOR_MODEL=... EXPFLOOR_TEXT=file EXPFLOOR_ROWS=5 go test ./mlxrunner -run TestZZExpFloor -v

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
)

var zzExpStream = mlx.NewKernel(mlx.KernelSpec{
	Name:   "zz_exp_stream",
	Inputs: []string{"weight", "ids", "dep"}, Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: "#include <metal_stdlib>\nusing namespace metal;\n", Source: `
const uint e = uint(ids[threadgroup_position_in_grid.y]) + uint(dep[0] > 1e30f);
const ulong words = ulong(weight_shape[1]) * weight_shape[2];
const device uint4* base = (const device uint4*)(weight + ulong(e) * words);
const uint per = uint(words / 4) / threadgroups_per_grid.x;
const uint start = threadgroup_position_in_grid.x * per;
uint acc = 0;
for (uint i = thread_index_in_threadgroup; i < per; i += threads_per_threadgroup.x) {
    uint4 v = base[start + i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
}
acc = simd_xor(acc);
if (thread_index_in_simdgroup == 0) out[threadgroup_position_in_grid.y * threadgroups_per_grid.x + threadgroup_position_in_grid.x] = float(acc & 1);
`},
})

func TestZZExpFloor(t *testing.T) {
	name := os.Getenv("EXPFLOOR_MODEL")
	if name == "" {
		t.Skip("EXPFLOOR_MODEL not set")
	}
	text, err := os.ReadFile(os.Getenv("EXPFLOOR_TEXT"))
	if err != nil {
		t.Fatal(err)
	}
	rows := 5
	if v := os.Getenv("EXPFLOOR_ROWS"); v != "" {
		rows, _ = strconv.Atoi(v)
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
		ids := toks[1000 : 1000+rows]
		os.Setenv("INK_NO_EARLY", "1")
		mlx.KCaptureOn, mlx.KCaptured = true, nil
		var keepAlive []*mlx.Array
		mlx.Scoped(func() {
			h, _ := m.Forward(&batch.Batch{
				InputIDs:     mlx.FromValues(ids, 1, rows),
				SeqOffsets:   []int32{0},
				SeqQueryLens: []int32{int32(rows)},
			}, nil)
			mlx.Eval(h)
		})
		mlx.KCaptureOn = false
		os.Unsetenv("INK_NO_EARLY")
		type job struct {
			weight, ids *mlx.Array
			n           int
		}
		var jobs []job
		var bytes float64
		for _, c := range mlx.KCaptured {
			if c.Name() != "inkling2_nvfp4_matrix_gate_up" && c.Name() != "inkling2_nvfp4_matrix_down" {
				continue
			}
			w := c.Input(1)
			all := c.Input(3).AsType(mlx.DTypeInt32).Ints()
			uniq := slices.Compact(slices.Sorted(slices.Values(all)))
			a := mlx.FromValues(uniq, len(uniq))
			mlx.Eval(a)
			keepAlive = append(keepAlive, a)
			jobs = append(jobs, job{w, a, len(uniq)})
			// weight words plus the E4M3 scales (one byte per 16 values)
			bytes += float64(len(uniq)) * float64(w.Dim(1)*w.Dim(2)*4) * 1.125
		}
		_ = keepAlive
		reps := 9
		if v := os.Getenv("EXPFLOOR_REPS"); v != "" {
			reps, _ = strconv.Atoi(v)
		}
		median := func(f func()) float64 {
			var ds []time.Duration
			for rep := 0; rep < reps; rep++ {
				mlx.Scoped(func() {
					st := time.Now()
					f()
					ds = append(ds, time.Since(st))
				})
			}
			if os.Getenv("EXPFLOOR_ALL") != "" {
				var b []string
				for _, d := range ds {
					b = append(b, fmt.Sprintf("%.1f", d.Seconds()*1e3))
				}
				fmt.Println("    reps:", b)
			}
			slices.Sort(ds)
			return ds[len(ds)/2].Seconds() * 1e3
		}
		real := median(func() {
			outs := mlx.ReplayKernelsChained(func(_ int, n string) bool {
				return n == "inkling2_nvfp4_matrix_gate_up" || n == "inkling2_nvfp4_matrix_down"
			})
			mlx.Eval(outs...)
		})
		fmt.Printf("rows=%d: %d expert launches, %.2f GB of expert bytes\n", rows, len(jobs), bytes/1e9)
		fmt.Printf("  real products chained: %.2f ms (%.0f GB/s)\n", real, bytes/real/1e6)
		for _, tgs := range []int{18, 36, 72, 144} {
			for _, threads := range []int{256, 1024} {
				ms := median(func() {
					dep := mlx.FromValues([]float32{0}, 1)
					for _, j := range jobs {
						out, ok := zzExpStream.ApplyMetal(mlx.KernelLaunch{
							Inputs:  []*mlx.Array{j.weight, j.ids, dep},
							Outputs: []mlx.KernelOutput{{Name: "out", Shape: []int32{int32(j.n * tgs)}, DType: mlx.DTypeFloat32}},
							Grid:    [3]int{tgs * threads, j.n, 1}, ThreadGroup: [3]int{threads, 1, 1},
						})
						if !ok {
							t.Fatal("launch")
						}
						dep = out[0]
					}
					mlx.Eval(dep)
				})
				fmt.Printf("  stream tgs/expert=%3d threads=%4d: %.2f ms (%.0f GB/s of weight words)\n", tgs, threads, ms, bytes/1.125/ms/1e6)
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
