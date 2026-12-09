package mlxrunner

// Local numerics probe (not for upstream): teacher-forces a text through a
// reference model and a variant (env AGREE_VARIANT=K=V applied at load) and
// reports top-1 agreement and mean KL(ref||var) of the next-token
// distribution at one-row decode shape.
//   AGREE_MODEL=... AGREE_VARIANT=INK_Q8ATTN=1 AGREE_TEXTS=a.txt,b.txt go test ./mlxrunner -run TestAgree -v

import (
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model/inkling2"
	"github.com/ollama/ollama/mlxrunner/model/qwen4_exp"
)

func TestAgree(t *testing.T) {
	name := os.Getenv("AGREE_MODEL")
	if name == "" {
		t.Skip("AGREE_MODEL not set")
	}
	var variants [][]string
	for _, kv := range strings.Split(os.Getenv("AGREE_VARIANT"), ";") {
		if p := strings.SplitN(kv, "=", 2); len(p) == 2 {
			variants = append(variants, p)
		}
	}
	variant := []string{}
	if len(variants) > 0 {
		variant = variants[0]
	}
	rowsVar := 1
	prefill := 0
	fmt.Sscan(os.Getenv("AGREE_PREFILL"), &prefill)
	if os.Getenv("AGREE_VARROWS") != "" {
		fmt.Sscan(os.Getenv("AGREE_VARROWS"), &rowsVar)
	}
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		load := func(set bool) (*Runner, error) {
			for _, v := range variants {
				if set {
					os.Setenv(v[0], v[1])
				} else {
					os.Unsetenv(v[0])
				}
			}
			r := &Runner{}
			w, err := r.loadModel(name)
			if err != nil {
				return nil, err
			}
			mlx.Eval(w...)
			return r, nil
		}
		ref, err := load(false)
		if err != nil {
			return err
		}
		var vr *Runner
		approx := os.Getenv("AGREE_APPROX")
		relUltra := os.Getenv("AGREE_RELULTRA") != ""
		qwenFuse := os.Getenv("AGREE_QWENFUSE") != ""
		if approx != "" || relUltra || qwenFuse {
			vr = ref
		} else if vr, err = load(true); err != nil {
			return err
		}
		for _, v := range variants {
			os.Unsetenv(v[0])
		}
		_ = variant
		for _, path := range strings.Split(os.Getenv("AGREE_TEXTS"), ",") {
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			ids := ref.Tokenizer.Encode(string(data), true)
			maxTok := 700
			fmt.Sscan(os.Getenv("AGREE_MAXTOK"), &maxTok)
			if len(ids) > maxTok {
				ids = ids[:maxTok]
			}
			// log-softmax per position for each model, rows-at-a-time chunks
			run := func(r *Runner, rows int) [][]float32 {
				layers := cache.Layers(r.Model.NewCaches())
				var out [][]float32
				pos := 0
				base := 0
				for base < prefill {
					n := min(2048, prefill-base)
					pre := make([]int32, n)
					for i := range pre {
						pre[i] = int32(1000 + (base+i)%5000)
					}
					mlx.Scoped(func() {
						b := &batch.Batch{InputIDs: mlx.FromValues(pre, 1, n), SeqOffsets: []int32{int32(base)}, SeqQueryLens: []int32{int32(n)}}
						h, _ := r.Model.Forward(b, layers)
						mlx.Eval(h)
					})
					base += n
				}
				for pos < len(ids) {
					n := min(rows, len(ids)-pos)
					if pos == 0 {
						n = 32 // short prefill, then decode-shape steps
					}
					mlx.Scoped(func() {
						b := &batch.Batch{
							InputIDs:     mlx.FromValues(ids[pos:pos+n], 1, n),
							SeqOffsets:   []int32{int32(base + pos)},
							SeqQueryLens: []int32{int32(n)},
						}
						h, _ := r.Model.Forward(b, layers)
						l := r.Model.Unembed(h).AsType(mlx.DTypeFloat32)
						lp := l.Subtract(l.LogsumexpAxis(-1, true))
						lp = lp.Reshape(n, lp.Dim(-1))
						mlx.Eval(lp)
						v := lp.Floats()
						V := lp.Dim(-1)
						for i := 0; i < n; i++ {
							out = append(out, append([]float32(nil), v[i*V:(i+1)*V]...))
						}
					})
					pos += n
				}
				return out
			}
			inkling2.ApproxHeadMargin = 0
			inkling2.RelUltra = false
			if qwenFuse {
				qwen4_exp.SetFuseFromEnv("all")
			}
			a := run(ref, 1)
			if qwenFuse {
				qwen4_exp.SetFuseFromEnv(os.Getenv("AGREE_QWENFUSE_OFF"))
			}
			inkling2.RelUltra = relUltra
			if approx != "" {
				var mg float64
				fmt.Sscan(approx, &mg)
				inkling2.ApproxHeadMargin = float32(mg)
			}
			b := run(vr, rowsVar)
			inkling2.ApproxHeadMargin = 0
			inkling2.RelUltra = false
			agree, kl, cnt := 0, 0.0, 0
			for i := 32; i < len(a)-1; i++ {
				ai, bi := argmax32(a[i]), argmax32(b[i])
				if ai == bi {
					agree++
				}
				k := 0.0
				for j := range a[i] {
					pa := math.Exp(float64(a[i][j]))
					if pa > 1e-9 {
						k += pa * (float64(a[i][j]) - float64(b[i][j]))
					}
				}
				kl += k
				cnt++
			}
			fmt.Printf("%s: %d positions, top1 agree %.4f, mean KL %.5f\n", path, cnt, float64(agree)/float64(cnt), kl/float64(cnt))
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func argmax32(v []float32) int {
	b := 0
	for i := range v {
		if v[i] > v[b] {
			b = i
		}
	}
	return b
}
