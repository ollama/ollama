package mlxrunner

// Local probe (not for upstream): JOINT_MODEL=... JOINT_TEXT=file checks that
// two prompts prefilled in one forward match their solo prefills bit for bit.

import (
	"fmt"
	"math"
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model/inkling2"
)

func TestZZJointPrefill(t *testing.T) {
	name := os.Getenv("JOINT_MODEL")
	if name == "" {
		t.Skip("JOINT_MODEL not set")
	}
	text, err := os.ReadFile(os.Getenv("JOINT_TEXT"))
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
		const n, rows = 1000, 4
		if len(toks) < rows*n+8*rows {
			return fmt.Errorf("text too short: %d tokens", len(toks))
		}
		prompt := func(i int) []int32 { return toks[i*n : (i+1)*n] }
		next := func(i int) []int32 { return toks[rows*n+8*i : rows*n+8*i+8] }
		forward := func(layers []cache.Layer, offsets []int32, ids [][]int32) *mlx.Array {
			var flat []int32
			lens := make([]int32, len(ids))
			for i, r := range ids {
				flat = append(flat, r...)
				lens[i] = int32(len(r))
			}
			h, _ := m.Forward(&batch.Batch{InputIDs: mlx.FromValues(flat, len(ids), len(ids[0])), SeqOffsets: offsets, SeqQueryLens: lens}, layers)
			return h.AsType(mlx.DTypeFloat32)
		}
		bits := func(a *mlx.Array) []uint32 {
			f := a.Floats()
			out := make([]uint32, len(f))
			for i := range f {
				out[i] = math.Float32bits(f[i])
			}
			return out
		}
		var visits [][]uint32
		var record bool
		var recordRows int
		inkling2.ZZVisitHook = func(i int, partial *mlx.Array) {
			if !record {
				return
			}
			row := partial.Slice(mlx.Slice(0, 1), mlx.Slice(), mlx.Slice()).AsType(mlx.DTypeFloat32)
			mlx.Eval(row)
			visits = append(visits, bits(row))
		}
		_ = recordRows
		var stageNames []string
		inkling2.ZZStageHook = func(stage string, x *mlx.Array) {
			if !record || len(stageNames) > 400 {
				return
			}
			row := x.Slice(mlx.Slice(0, 1), mlx.Slice(), mlx.Slice()).AsType(mlx.DTypeFloat32)
			mlx.Eval(row)
			stageNames = append(stageNames, fmt.Sprintf("v%d %s", len(visits), stage))
			visits = append(visits, bits(row))
		}
		// Solo prefill of each prompt, then one 8-token step.
		var soloPre, soloNext [][]uint32
		var soloTime time.Duration
		for i := range rows {
			caches := m.NewCaches()
			layers := cache.Layers(caches)
			record = i == 0
			mlx.Scoped(func() {
				st := time.Now()
				h := forward(layers, []int32{0}, [][]int32{prompt(i)})
				mlx.Eval(h)
				soloTime += time.Since(st)
				soloPre = append(soloPre, bits(h))
			})
			record = false
			mlx.Scoped(func() {
				h := forward(layers, []int32{n}, [][]int32{next(i)})
				mlx.Eval(h)
				soloNext = append(soloNext, bits(h))
			})
		}
		for _, joint := range []int{2, 4} {
			owners := make([][]cache.Cache, joint)
			for i := range owners {
				owners[i] = m.NewCaches()
			}
			layers, err := cache.Batch(owners)
			if err != nil {
				return err
			}
			var ids [][]int32
			offsets := make([]int32, joint)
			for i := range joint {
				ids = append(ids, prompt(i))
			}
			var jt time.Duration
			var pre []uint32
			soloVisits := visits
			visits = nil
			record = true
			mlx.Scoped(func() {
				h := forward(layers, offsets, ids)
				mlx.Eval(h)
				pre = bits(h)
			})
			record = false
			for v := range min(len(soloVisits), len(visits)) {
				d := 0
				for j := range soloVisits[v] {
					if soloVisits[v][j] != visits[v][j] {
						d++
					}
				}
				if d > 0 {
					name := ""
					if v < len(stageNames) {
						name = stageNames[v]
					}
					fmt.Printf("joint %d: first diverging record %d %q (%d of %d differ)\n", joint, v, name, d, len(soloVisits[v]))
					break
				}
			}
			visits = soloVisits
			// Time a second identical joint forward on fresh caches.
			{
				o2 := make([][]cache.Cache, joint)
				for i := range o2 {
					o2[i] = m.NewCaches()
				}
				l2, _ := cache.Batch(o2)
				mlx.Scoped(func() {
					st := time.Now()
					mlx.Eval(forward(l2, offsets, ids))
					jt = time.Since(st)
				})
			}
			per := len(pre) / joint
			bad := 0
			for i := range joint {
				d := 0
				for j := range per {
					if pre[i*per+j] != soloPre[i][j] {
						d++
					}
				}
				if d > 0 {
					bad++
				}
				fmt.Printf("joint %d row %d prefill diffs %d of %d\n", joint, i, d, per)
			}
			// Continue each row solo on its own caches.
			for i := range joint {
				var got []uint32
				mlx.Scoped(func() {
					h := forward(cache.Layers(owners[i]), []int32{n}, [][]int32{next(i)})
					mlx.Eval(h)
					got = bits(h)
				})
				d := 0
				for j := range got {
					if got[j] != soloNext[i][j] {
						d++
					}
				}
				fmt.Printf("joint %d row %d next-step diffs %d\n", joint, i, d)
			}
			// A joint 3-token step (the prompt tails) against each row alone.
			{
				o3 := make([][]cache.Cache, joint)
				for i := range o3 {
					o3[i] = m.NewCaches()
				}
				for i := range joint {
					mlx.Scoped(func() { mlx.Eval(forward(cache.Layers(o3[i]), []int32{0}, [][]int32{prompt(i)})) })
				}
				l3, _ := cache.Batch(o3)
				var tails [][]int32
				for i := range joint {
					tails = append(tails, next(i)[:3])
				}
				var got []uint32
				offs := make([]int32, joint)
				for i := range offs {
					offs[i] = n
				}
				mlx.Scoped(func() {
					h := forward(l3, offs, tails)
					mlx.Eval(h)
					got = bits(h)
				})
				per := len(got) / joint
				for i := range joint {
					c := m.NewCaches()
					var want []uint32
					mlx.Scoped(func() { mlx.Eval(forward(cache.Layers(c), []int32{0}, [][]int32{prompt(i)})) })
					mlx.Scoped(func() {
						h := forward(cache.Layers(c), []int32{n}, [][]int32{tails[i]})
						mlx.Eval(h)
						want = bits(h)
					})
					d := 0
					for j := range want {
						if want[j] != got[i*per+j] {
							d++
						}
					}
					fmt.Printf("joint %d row %d tail-step diffs %d\n", joint, i, d)
				}
			}
			fmt.Printf("joint %d: solo %.1f ms per prompt, joint %.1f ms per prompt\n", joint, soloTime.Seconds()*1e3/rows, jt.Seconds()*1e3/float64(joint))
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
