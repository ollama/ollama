package mlxrunner

// Local probe (not for upstream): times target verify steps whose rows are
// real text tokens, against the synthetic ids TestStepProf uses.
//   REALROWS_MODEL=inkling-2-mini:26b-a5b-nvfp4 REALROWS_TEXT=file go test ./mlxrunner -run TestRealRows -v -count=1

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestRealRows(t *testing.T) {
	name := os.Getenv("REALROWS_MODEL")
	if name == "" {
		t.Skip("REALROWS_MODEL not set")
	}
	text, err := os.ReadFile(os.Getenv("REALROWS_TEXT"))
	if err != nil {
		t.Fatal(err)
	}
	ctxLen := 1024
	if v := os.Getenv("REALROWS_CTX"); v != "" {
		ctxLen, _ = strconv.Atoi(v)
	}
	rowList := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16}
	if v := os.Getenv("REALROWS_ROWS"); v != "" {
		rowList = nil
		for _, f := range strings.Split(v, ",") {
			n, _ := strconv.Atoi(f)
			rowList = append(rowList, n)
		}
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
		toks := m.Tokenizer().Encode(string(text), false)
		if len(toks) < ctxLen+600 {
			return fmt.Errorf("text has %d tokens, need %d", len(toks), ctxLen+600)
		}
		fmt.Printf("text %d tokens\n", len(toks))
		forward := func(layers []cache.Layer, pos int, ids []int32) *mlx.Array {
			h, _ := m.Forward(&batch.Batch{
				InputIDs:     mlx.FromValues(ids, 1, len(ids)),
				SeqOffsets:   []int32{int32(pos)},
				SeqQueryLens: []int32{int32(len(ids))},
			}, layers)
			if sl, ok := m.(shortListHead); ok {
				if l := sl.UnembedTopK(h, 1); l != nil {
					return l
				}
			}
			return m.Unembed(h)
		}
		for _, synthetic := range []bool{false, true} {
			caches := m.NewCaches()
			layers := cache.Layers(caches)
			pos := 0
			for pos < ctxLen {
				n := min(2048, ctxLen-pos)
				mlx.Scoped(func() { mlx.Eval(forward(layers, pos, toks[pos:pos+n])) })
				pos += n
			}
			cursor := pos
			for _, rows := range rowList {
				var ds []time.Duration
				for it := 0; it < 28; it++ {
					ids := make([]int32, rows)
					if synthetic {
						for i := range ids {
							ids[i] = int32(2000 + (it*7+i)%3000)
						}
					} else {
						copy(ids, toks[cursor:cursor+rows])
					}
					before := pos
					if rows > 1 {
						scheduleSpeculation(caches, before+1, rows-1)
					}
					st := time.Now()
					mlx.Scoped(func() { mlx.Eval(forward(layers, before, ids).Argmax(-1, false)) })
					ds = append(ds, time.Since(st))
					if rows > 1 {
						commitSpeculation(caches, 0, rows-1, before+1)
					}
					// keep one row: the text advances one token per step, so
					// the context stays real text.
					pos = before + 1
					cursor++
				}
				fmt.Printf("synthetic=%v rows=%2d verify step median %.2f ms\n", synthetic, rows, median(ds[6:]).Seconds()*1e3)
				if rows >= 5 {
					ids := make([]int32, rows)
					if synthetic {
						for i := range ids {
							ids[i] = int32(2000 + i%3000)
						}
					} else {
						copy(ids, toks[cursor:cursor+rows])
					}
					before := pos
					scheduleSpeculation(caches, before+1, rows-1)
					mlx.Scoped(func() {
						mlx.KCaptureOn, mlx.KCaptured = true, nil
						out := forward(layers, before, ids).Argmax(-1, false)
						mlx.KCaptureOn = false
						mlx.Eval(out)
						uniq, visits, multi := 0, 0, 0
						var dump [][]int32
						for _, c := range mlx.KCaptured {
							if c.Name() == "inkling2_nvfp4_matrix_gate_up" {
								u := map[int32]int{}
								ids := c.Input(3).AsType(mlx.DTypeInt32).Ints()
								dump = append(dump, ids)
								for _, v := range ids {
									u[v]++
								}
								uniq += len(u)
								for _, n := range u {
									if n > 4 {
										multi++
									}
								}
								visits++
							}
						}
						if path := os.Getenv("REALROWS_DUMP"); path != "" && !synthetic {
							b, _ := json.Marshal(dump)
							os.WriteFile(fmt.Sprintf("%s.%d.json", path, rows), b, 0o644)
						}
						if visits > 0 {
							fmt.Printf("   visits %d, unique experts/visit %.1f, experts with >4 routes/visit %.2f\n", visits, float64(uniq)/float64(visits), float64(multi)/float64(visits))
						}
						mlx.KCaptured = nil
					})
					commitSpeculation(caches, 0, rows-1, before+1)
					pos = before + 1
				}
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
