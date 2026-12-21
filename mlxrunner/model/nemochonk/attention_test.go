package nemochonk

import (
	"encoding/json"
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Past the top-k, attention must not build tensors over every query and key:
// the dense path's [L, K] mask and selection arrays, and on backends that
// cannot fuse the mask, [H, L, K] FP32 scores (1 GiB here). With 256 queries
// over 32,768 keys, the indexed kernel stays under the bound and the dense
// path, even where Metal fuses the mask, goes over it.
func TestSparseAttentionPeakMemory(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const (
			dim, H, D, Hi, Di = 128, 32, 64, 1, 32
			L, K              = 256, 32768
		)
		var cfg Config
		if err := json.Unmarshal([]byte(`{"dsa": {"topk": 64, "n_heads": 1, "head_dim": 32, "norm_eps": 1e-6}}`), &cfg); err != nil {
			t.Fatal(err)
		}
		cfg.HeadDim, cfg.NumHeads = D, H

		r := rand.New(rand.NewSource(1))
		normal := func(dims ...int) *mlx.Array {
			n := 1
			for _, d := range dims {
				n *= d
			}
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(r.NormFloat64()) * 0.1
			}
			return mlx.FromValues(v, dims...).AsType(mlx.DTypeBFloat16)
		}
		a := &sparseMQA{
			IndexQNorm:   &nn.LayerNorm{Weight: mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, dim), 1), Bias: mlx.Zeros(mlx.DTypeFloat32, dim), Eps: 1e-6},
			IndexWQ:      nn.NewLinear(normal(Hi*Di, dim), nil),
			IndexWK:      nn.NewLinear(normal(Di, dim), nil),
			IndexWeights: nn.NewLinear(normal(Hi, dim), nil),
		}
		x := normal(1, L, dim)
		q := normal(1, H, L, D)
		k := normal(1, 1, K, D)
		stored := normal(1, 1, K, D+Di) // values, then the index keys
		b := &batch.Batch{
			InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, L),
			SeqOffsets:   []int32{K - L},
			SeqQueryLens: []int32{L},
		}
		mlx.Eval(a.IndexQNorm.Weight, a.IndexQNorm.Bias, x, q, k, stored)

		before := mlx.ActiveMemory()
		peak := mlx.MeasurePeakMemory(func() {
			out := a.attend(b, q, x, nn.NewKVHistory(k, stored, nil), 0.125, &cfg)
			mlx.Eval(out)
		})
		if grew := peak - before; grew > 192<<20 {
			t.Errorf("sparse attention grew memory by %d MiB, want under 192 MiB", grew>>20)
		}
	})
}

// Past the top-k, a padded batch gives padded queries zero output, as the
// dense path does, and each request's real queries the output they get alone.
func TestSparseAttentionPadding(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const (
			dim, H, D, Hi, Di = 32, 4, 16, 2, 8
			L, short          = 10, 7
		)
		var cfg Config
		if err := json.Unmarshal([]byte(`{"dsa": {"topk": 4, "n_heads": 2, "head_dim": 8, "norm_eps": 1e-6}}`), &cfg); err != nil {
			t.Fatal(err)
		}
		cfg.HeadDim, cfg.NumHeads = D, H

		r := rand.New(rand.NewSource(1))
		normal := func(dims ...int) *mlx.Array {
			n := 1
			for _, d := range dims {
				n *= d
			}
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(r.NormFloat64())
			}
			return mlx.FromValues(v, dims...).AsType(mlx.DTypeBFloat16)
		}
		a := &sparseMQA{
			IndexQNorm:   &nn.LayerNorm{Weight: mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, dim), 1), Bias: mlx.Zeros(mlx.DTypeFloat32, dim), Eps: 1e-6},
			IndexWQ:      nn.NewLinear(normal(Hi*Di, dim), nil),
			IndexWK:      nn.NewLinear(normal(Di, dim), nil),
			IndexWeights: nn.NewLinear(normal(Hi, dim), nil),
		}
		x, q, k, stored := normal(2, L, dim), normal(2, H, L, D), normal(2, 1, L, D), normal(2, 1, L, D+Di)
		padded := a.attend(&batch.Batch{
			InputIDs:     mlx.Zeros(mlx.DTypeInt32, 2, L),
			SeqOffsets:   []int32{0, 0},
			SeqQueryLens: []int32{L, short},
		}, q, x, nn.NewKVHistory(k, stored, nil), 0.25, &cfg).AsType(mlx.DTypeFloat32)

		for row, n := range []int{L, short} {
			sl := func(a *mlx.Array, axis int) *mlx.Array {
				start, stop := make([]int32, a.NumDims()), make([]int32, a.NumDims())
				for d := range stop {
					stop[d] = int32(a.Dim(d))
				}
				start[0], stop[0], stop[axis] = int32(row), int32(row+1), int32(n)
				return mlx.SliceStartStop(a, start, stop)
			}
			alone := a.attend(&batch.Batch{
				InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, n),
				SeqOffsets:   []int32{0},
				SeqQueryLens: []int32{int32(n)},
			}, sl(q, 2), sl(x, 1), nn.NewKVHistory(sl(k, 2), sl(stored, 2), nil), 0.25, &cfg).AsType(mlx.DTypeFloat32)
			got := sl(padded, 2)
			mlx.Eval(alone, got)
			want := alone.Floats()
			for i, v := range got.Floats() {
				if d := v - want[i]; d > 1e-3 || d < -1e-3 {
					t.Fatalf("row %d: real query output %d is %v, %v alone", row, i, v, want[i])
				}
			}
		}

		tail := mlx.SliceStartStop(padded, []int32{1, 0, short, 0}, []int32{2, H, L, D})
		mlx.Eval(tail)
		for i, v := range tail.Floats() {
			if v != 0 {
				t.Fatalf("padded query output %d is %v, want 0", i, v)
			}
		}
	})
}

// Past the top-k, each query attends, as plain causal attention would, to the
// causal keys with the highest index scores sum_h w_h relu(q_h . k_s). The
// reference here computes that directly in float64.
func TestSparseAttentionMatchesReference(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const (
			dim, H, D, Hi, Di = 16, 2, 8, 2, 4
			L, K, topK        = 6, 12, 4
			offset            = K - L
			scale             = 0.35
		)
		var cfg Config
		if err := json.Unmarshal([]byte(`{"dsa": {"topk": 4, "n_heads": 2, "head_dim": 4, "norm_eps": 1e-6}}`), &cfg); err != nil {
			t.Fatal(err)
		}
		cfg.HeadDim, cfg.NumHeads = D, H

		r := rand.New(rand.NewSource(4))
		normal := func(dims ...int) (*mlx.Array, []float64) {
			n := 1
			for _, d := range dims {
				n *= d
			}
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(r.NormFloat64())
			}
			a := mlx.FromValues(v, dims...).AsType(mlx.DTypeBFloat16)
			rounded := a.AsType(mlx.DTypeFloat32)
			mlx.Eval(a, rounded)
			out := make([]float64, n)
			for i, f := range rounded.Floats() {
				out[i] = float64(f)
			}
			return a, out
		}
		wq, wqF := normal(Hi*Di, dim)
		ww, wwF := normal(Hi, dim)
		x, xF := normal(1, L, dim)
		q, qF := normal(1, H, L, D)
		k, kF := normal(1, 1, K, D)
		stored, sF := normal(1, 1, K, D+Di) // values, then the index keys
		a := &sparseMQA{
			IndexQNorm:   &nn.LayerNorm{Weight: mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, dim), 1), Bias: mlx.Zeros(mlx.DTypeFloat32, dim), Eps: 1e-6},
			IndexWQ:      nn.NewLinear(wq, nil),
			IndexWK:      nn.NewLinear(wq, nil), // only marks the layer as indexed
			IndexWeights: nn.NewLinear(ww, nil),
		}
		got := a.attend(&batch.Batch{
			InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, L),
			SeqOffsets:   []int32{offset},
			SeqQueryLens: []int32{L},
		}, q, x, nn.NewKVHistory(k, stored, nil), scale, &cfg).AsType(mlx.DTypeFloat32)
		mlx.Eval(got)
		gotF := got.Floats()

		dot := func(a, b []float64) float64 {
			s := 0.0
			for i := range a {
				s += a[i] * b[i]
			}
			return s
		}
		worst := 0.0
		for i := range L {
			xi := xF[i*dim : (i+1)*dim]
			mean, sq := 0.0, 0.0
			for _, v := range xi {
				mean += v / dim
			}
			for _, v := range xi {
				sq += (v - mean) * (v - mean) / dim
			}
			normed := make([]float64, dim)
			for j, v := range xi {
				normed[j] = (v - mean) / math.Sqrt(sq+1e-6)
			}

			// Index scores over the causal keys, then the top-k.
			pos := offset + i
			causal := make([]int, pos+1)
			scores := make([]float64, K)
			for s := range causal {
				causal[s] = s
				for h := range Hi {
					qh := make([]float64, Di)
					for d := range Di {
						qh[d] = dot(normed, wqF[(h*Di+d)*dim:(h*Di+d+1)*dim])
					}
					w := dot(xi, wwF[h*dim:(h+1)*dim]) / math.Sqrt(Hi*Di)
					scores[s] += w * max(0, dot(qh, sF[s*(D+Di)+D:(s+1)*(D+Di)]))
				}
			}
			sort.Slice(causal, func(a, b int) bool { return scores[causal[a]] > scores[causal[b]] })
			selected := causal[:min(topK, len(causal))]
			if len(causal) > topK && scores[causal[topK-1]]-scores[causal[topK]] < 0.05 {
				t.Fatalf("query %d: top-k margin %.4f is too small for this fixture", i, scores[causal[topK-1]]-scores[causal[topK]])
			}

			for h := range H {
				qh := qF[(h*L+i)*D : (h*L+i+1)*D]
				logits := make([]float64, len(selected))
				peak := math.Inf(-1)
				for j, s := range selected {
					logits[j] = scale * dot(qh, kF[s*D:(s+1)*D])
					peak = max(peak, logits[j])
				}
				sum := 0.0
				for j := range logits {
					logits[j] = math.Exp(logits[j] - peak)
					sum += logits[j]
				}
				for d := range D {
					want := 0.0
					for j, s := range selected {
						want += logits[j] / sum * sF[s*(D+Di)+d]
					}
					worst = max(worst, math.Abs(float64(gotF[(h*L+i)*D+d])-want))
				}
			}
		}
		if worst > 0.05 {
			t.Errorf("sparse attention differs from the reference by %.4f", worst)
		}
	})
}
