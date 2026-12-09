package mlxrunner

// Local probe (not for upstream): checks a short forward's logits bit for
// bit between kernel variants and between one verify forward and the same
// rows decoded one at a time.
//   BITEXACT_MODEL=inkling-2-mini:26b-a5b-dflash2-nvfp4 BITEXACT_TEXT=file go test ./mlxrunner -run TestZZBitExact -v -count=1

import (
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model/inkling2"
)

func TestZZBitExact(t *testing.T) {
	name := os.Getenv("BITEXACT_MODEL")
	if name == "" {
		t.Skip("BITEXACT_MODEL not set")
	}
	text, err := os.ReadFile(os.Getenv("BITEXACT_TEXT"))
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
		forward := func(layers []cache.Layer, pos int, ids []int32) *mlx.Array {
			h, _ := m.Forward(&batch.Batch{
				InputIDs:     mlx.FromValues(ids, 1, len(ids)),
				SeqOffsets:   []int32{int32(pos)},
				SeqQueryLens: []int32{int32(len(ids))},
			}, layers)
			return m.Unembed(h).AsType(mlx.DTypeFloat32)
		}
		caches := m.NewCaches()
		layers := cache.Layers(caches)
		const prefill = 700
		mlx.Scoped(func() { mlx.Eval(forward(layers, 0, toks[:prefill])) })
		// run computes the rows' logits from pos and rolls the caches back.
		run := func(pos int, ids []int32) []float32 {
			scheduleSpeculation(caches, pos, len(ids))
			var out []float32
			mlx.Scoped(func() {
				l := forward(layers, pos, ids)
				mlx.Eval(l)
				out = l.Floats()
			})
			commitSpeculation(caches, 0, len(ids), pos)
			return out
		}
		// decode computes each row alone, committing it, then rolls back.
		decode := func(pos int, ids []int32) []float32 {
			scheduleSpeculation(caches, pos, len(ids))
			var out []float32
			for i, id := range ids {
				mlx.Scoped(func() {
					l := forward(layers, pos+i, []int32{id})
					mlx.Eval(l)
					out = append(out, l.Floats()...)
				})
			}
			commitSpeculation(caches, 0, len(ids), pos)
			return out
		}
		diff := func(a, b []float32) (int, int) {
			if len(a) != len(b) {
				return -1, len(a) - len(b)
			}
			n, first := 0, -1
			for i := range a {
				if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
					if first < 0 {
						first = i
					}
					n++
				}
			}
			return first, n
		}
		failed := false
		pos := prefill
		for _, rows := range []int{1, 2, 3, 4, 5, 6, 7, 8, 12, 16} {
			ids := toks[pos : pos+rows]
			inkling2.ZZSetRoutePrep(false)
			stock := run(pos, ids)
			inkling2.ZZSetRoutePrep(true)
			fused := run(pos, ids)
			again := run(pos, ids)
			seq := decode(pos, ids)
			f1, n1 := diff(fused, stock)
			f2, n2 := diff(fused, again)
			f3, n3 := diff(fused, seq)
			fmt.Printf("rows=%2d fused-vs-stock %d diffs (first %d), repeat %d (first %d), verify-vs-decode %d (first %d)\n", rows, n1, f1, n2, f2, n3, f3)
			failed = failed || n1 != 0 || n2 != 0 || n3 != 0
		}
		if failed {
			return fmt.Errorf("logits differ")
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
