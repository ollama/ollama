package mlxrunner

// Local probe (not for upstream): prompts of different lengths prefilled in
// one padded forward, then their tails in one forward at different offsets,
// must match their solo prefills bit for bit.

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
)

func TestZZPaddedJoint(t *testing.T) {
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
		lens := []int{1000, 993, 1004, 997}
		if len(toks) < 4*1100 {
			return fmt.Errorf("text too short")
		}
		prompt := func(i int) []int32 { return toks[i*1100 : i*1100+lens[i]] }
		tail := func(i int) []int32 { return toks[i*1100+lens[i] : i*1100+lens[i]+3] }
		next := func(i int) []int32 { return toks[i*1100+lens[i]+3 : i*1100+lens[i]+11] }
		forward := func(layers []cache.Layer, offsets []int32, ids [][]int32) *mlx.Array {
			width := 0
			for _, r := range ids {
				width = max(width, len(r))
			}
			var flat []int32
			ql := make([]int32, len(ids))
			for i, r := range ids {
				flat = append(flat, r...)
				for range width - len(r) {
					flat = append(flat, 0)
				}
				ql[i] = int32(len(r))
			}
			h, _ := m.Forward(&batch.Batch{InputIDs: mlx.FromValues(flat, len(ids), width), SeqOffsets: offsets, SeqQueryLens: ql}, layers)
			return h.AsType(mlx.DTypeFloat32)
		}
		rowBits := func(h *mlx.Array, i, n int) []uint32 {
			f := h.Slice(mlx.Slice(i, i+1), mlx.Slice(0, n), mlx.Slice()).Floats()
			out := make([]uint32, len(f))
			for j := range f {
				out[j] = math.Float32bits(f[j])
			}
			return out
		}
		diff := func(a, b []uint32) int {
			if len(a) != len(b) {
				return -1
			}
			d := 0
			for j := range a {
				if a[j] != b[j] {
					d++
				}
			}
			return d
		}
		for _, joint := range []int{2, 4} {
			var soloPre, soloTail, soloNext [][]uint32
			var soloTime time.Duration
			for i := range joint {
				layers := cache.Layers(m.NewCaches())
				mlx.Scoped(func() {
					st := time.Now()
					h := forward(layers, []int32{0}, [][]int32{prompt(i)})
					mlx.Eval(h)
					soloTime += time.Since(st)
					soloPre = append(soloPre, rowBits(h, 0, lens[i]))
				})
				mlx.Scoped(func() {
					h := forward(layers, []int32{int32(lens[i])}, [][]int32{tail(i)})
					mlx.Eval(h)
					soloTail = append(soloTail, rowBits(h, 0, 3))
				})
				mlx.Scoped(func() {
					h := forward(layers, []int32{int32(lens[i] + 3)}, [][]int32{next(i)})
					mlx.Eval(h)
					soloNext = append(soloNext, rowBits(h, 0, 8))
				})
			}
			owners := make([][]cache.Cache, joint)
			for i := range owners {
				owners[i] = m.NewCaches()
			}
			layers, err := cache.Batch(owners)
			if err != nil {
				return err
			}
			var ids, tails [][]int32
			offsets, toffsets := make([]int32, joint), make([]int32, joint)
			for i := range joint {
				ids, tails = append(ids, prompt(i)), append(tails, tail(i))
				toffsets[i] = int32(lens[i])
			}
			var jt time.Duration
			mlx.Scoped(func() {
				st := time.Now()
				h := forward(layers, offsets, ids)
				mlx.Eval(h)
				jt = time.Since(st)
				for i := range joint {
					fmt.Printf("padded %d row %d prefill diffs %d\n", joint, i, diff(soloPre[i], rowBits(h, i, lens[i])))
				}
			})
			for i := range joint {
				for _, c := range owners[i] {
					if c != nil && c.Offset() != lens[i] {
						fmt.Printf("padded %d row %d cache offset %d want %d\n", joint, i, c.Offset(), lens[i])
						break
					}
				}
			}
			layers, _ = cache.Batch(owners)
			mlx.Scoped(func() {
				st := time.Now()
				h := forward(layers, toffsets, tails)
				built := time.Since(st)
				mlx.Eval(h)
				fmt.Printf("padded %d tail build %.1f ms total %.1f ms\n", joint, built.Seconds()*1e3, time.Since(st).Seconds()*1e3)
				for i := range joint {
					fmt.Printf("padded %d row %d tail diffs %d\n", joint, i, diff(soloTail[i], rowBits(h, i, 3)))
				}
			})
			for i := range joint {
				mlx.Scoped(func() {
					h := forward(cache.Layers(owners[i]), []int32{int32(lens[i] + 3)}, [][]int32{next(i)})
					mlx.Eval(h)
					fmt.Printf("padded %d row %d next diffs %d\n", joint, i, diff(soloNext[i], rowBits(h, 0, 8)))
				})
			}
			fmt.Printf("padded %d: solo %.1f ms per prompt, joint %.1f ms per prompt\n", joint, float64(soloTime.Microseconds())/1e3/float64(joint), float64(jt.Microseconds())/1e3/float64(joint))
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
