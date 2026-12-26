package inkling2

import (
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// q8TestAttention returns a global attention layer over the given hidden
// width, with real stacked projection and output weights a test can quantize.
func q8TestAttention(rng *rand.Rand, hidden int) (a selfAttention, stacked *mlx.Array, qRows, kvRows int) {
	const heads, kvHeads, headDim, relative, distances, taps = 24, 8, 128, 16, 1024, 4
	const width, kvWidth = heads * headDim, kvHeads * headDim
	qRows, kvRows = 2*width+heads*relative+heads, kvWidth+kvHeads*taps
	stacked = draftTestValues(rng, 0.05, qRows+2*kvRows, hidden)
	rows := func(start, end int) *nn.Linear {
		return nn.NewLinear(stacked.Slice(mlx.Slice(start, end), mlx.Slice()), nil)
	}
	a = selfAttention{
		Projection:         nn.NewLinear(stacked, nil),
		QueryRows:          rows(0, qRows),
		KeyRows:            rows(qRows, qRows+kvRows),
		ValueRows:          rows(qRows+kvRows, qRows+2*kvRows),
		Output:             nn.NewLinear(draftTestValues(rng, 0.02, hidden, width), nil),
		PositionProjection: draftTestValues(rng, 0.1, relative, distances),
		QueryScale:         draftTestValues(rng, 1, heads, headDim),
		RelativeScale:      draftTestValues(rng, 1, heads, relative),
		KeyConv:            shortConv{Weight: draftTestValues(rng, 0.5, taps, kvWidth), heads: kvHeads},
		ValueConv:          shortConv{Weight: draftTestValues(rng, 0.5, taps, kvWidth), heads: kvHeads},
		headDim:            headDim, heads: heads, kvHeads: kvHeads,
		rmsEpsilon: 1e-6, qkClip: 22.6, relativeClip: 8,
	}
	return a, stacked, qRows, kvRows
}

// q8TestCaches returns fresh target caches for one layer visit.
func q8TestCaches(a selfAttention, hidden int) []cache.Cache {
	kvWidth := a.kvHeads * a.headDim
	conv := func(width int) cache.Cache { return cache.NewRecurrentCache(3, int32(width), 1, 1, 1) }
	return []cache.Cache{cache.NewKVCache(), conv(kvWidth), conv(kvWidth), conv(hidden), conv(hidden)}
}

// newQ8Linear quantizes a BF16 weight as the 8-bit packages are made: MLX's
// affine quantization with group 64.
func newQ8Linear(w *mlx.Array) *q8Linear {
	q, scales, biases := mlx.Quantize(w, q8Group, 8, "affine")
	return &q8Linear{Weight: q, Scales: scales, Biases: biases}
}

// requireSameQ8 fails unless two 8-bit weights match bit for bit.
func requireSameQ8(t *mlxtest.T, name string, got, want *q8Linear) {
	t.Helper()
	if got == nil {
		t.Fatalf("%s: no 8-bit weight", name)
	}
	requireIdentical(t, name+" scales", got.Scales, want.Scales)
	requireIdentical(t, name+" biases", got.Biases, want.Biases)
	if got.Weight.DType() != want.Weight.DType() || !slices.Equal(got.Weight.Dims(), want.Weight.Dims()) {
		t.Fatalf("%s weight: %v %v, want %v %v", name, got.Weight.DType(), got.Weight.Dims(), want.Weight.DType(), want.Weight.Dims())
	}
	// Packed words exceed FP32's exact integers, so compare their bits as is.
	mismatched := got.Weight.BitwiseXor(want.Weight).Reshape(-1).AsType(mlx.DTypeBool).AsType(mlx.DTypeInt32).SumAxis(0, false)
	mlx.Eval(mismatched)
	if n := mismatched.Int(); n != 0 {
		t.Fatalf("%s weight: %d packed words differ", name, n)
	}
}

// An 8-bit package carries each attention projection quantized on its own.
// The loader's stack of them must equal, bit for bit, the 8-bit weight of the
// stacked BF16 rows that load-time quantization made. A BF16 package runs its
// BF16 weights, and a layer mixing the two is refused.
func TestAttentionReadsPrequantizedQ8(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		mlx.Scoped(func() {
			rng := rand.New(rand.NewPCG(79, 83))
			c := textConfig{HiddenSize: 256, HeadDim: 64, Heads: 4, KVHeads: 2, RelativeDim: 4, RelativeRange: 8, ConvTaps: 4}
			projections := []struct {
				name string
				rows int
			}{
				{"wq_du.weight", 256},
				{"wr_du.weight", 16},
				{"gate_attn.weight", 256},
				{"attn_sink_proj.weight", 4},
				{"wk_dv.weight", 128},
				{"k_sconv.weight_proj", 8},
				{"wv_dv.weight", 128},
				{"v_sconv.weight_proj", 8},
			}
			bf16 := map[string]*mlx.Array{
				"wo_ud.weight":         draftTestValues(rng, 0.02, 256, 256),
				"rel_logits_proj.proj": draftTestValues(rng, 0.1, 4, 8),
				"q_l2_clip_scale":      draftTestValues(rng, 1, 4, 64),
				"rel_l2_clip_scale":    draftTestValues(rng, 1, 4, 4),
				"k_sconv.static_w":     draftTestValues(rng, 0.5, 4, 128),
				"v_sconv.static_w":     draftTestValues(rng, 0.5, 4, 128),
			}
			var rows []*mlx.Array
			quantize := []string{"wo_ud.weight"}
			for _, p := range projections {
				bf16[p.name] = draftTestValues(rng, 0.05, p.rows, c.HiddenSize)
				rows = append(rows, bf16[p.name])
				quantize = append(quantize, p.name)
			}
			load := func(names ...string) (selfAttention, error) {
				tensors := maps.Clone(bf16)
				for _, name := range names {
					q8 := newQ8Linear(bf16[name])
					tensors[name], tensors[name+"_scale"], tensors[name+"_qbias"] = q8.Weight, q8.Scales, q8.Biases
				}
				r := weightReader{tensors: tensors}
				return r.attention(c, "", false), r.err
			}

			a, err := load(quantize...)
			if err != nil {
				t.Fatal(err)
			}
			requireSameQ8(t, "projection", a.ProjectionQ8, newQ8Linear(mlx.Concatenate(rows, 0)))
			requireSameQ8(t, "output", a.OutputQ8, newQ8Linear(bf16["wo_ud.weight"]))

			exact, err := load()
			if err != nil || exact.ProjectionQ8 != nil || exact.OutputQ8 != nil {
				t.Fatalf("BF16 package: err %v, 8-bit projection %t, 8-bit output %t", err, exact.ProjectionQ8 != nil, exact.OutputQ8 != nil)
			}
			requireIdentical(t, "BF16 projection", exact.Projection.Weight, mlx.Concatenate(rows, 0))

			if _, err := load("wk_dv.weight"); err == nil {
				t.Fatal("a layer mixing 8-bit and BF16 projections loaded")
			}
		})
	})
}

// An 8-bit package's output weight is a shape-only zero stand-in, so every
// fallback that can see it must take the 8-bit product: a shape the fused q8
// launch rejects still returns real projected attention, not zeros.
func TestAttentionResidualQ8Fallback(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		rng := rand.New(rand.NewPCG(61, 67))
		mlx.Scoped(func() {
			const hidden = 256 // below the fused launch 1024-column floor
			a, _, _, _ := q8TestAttention(rng, hidden)
			a.OutputQ8 = newQ8Linear(a.Output.Weight)
			a.Output = nn.NewLinear(shapeOnly(a.Output.Weight.Dim(0), a.Output.Weight.Dim(1)), nil)
			norm := draftTestValues(rng, 0.1, hidden).AsType(mlx.DTypeFloat32)
			l := decoderLayer{
				Attention:       a,
				AttentionNorm:   []*mlx.Array{norm, norm, norm},
				AttentionOutput: shortConv{Weight: draftTestValues(rng, 0.5, 4, hidden)},
			}
			cfg := textConfig{NormEps: 1e-6}
			state := residualStream{partial: draftTestValues(rng, 1, 1, 1, hidden)}
			b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 1), SeqOffsets: []int32{11}, SeqQueryLens: []int32{1}}
			gatedCaches, fallbackCaches := q8TestCaches(a, hidden), q8TestCaches(a, hidden)
			defer closeCaches(gatedCaches)
			defer closeCaches(fallbackCaches)
			gated := l.attention(state, nil, b, layerCaches(gatedCaches), cfg, true)
			_, attention, ok := l.attentionResidual(state, nil, b, layerCaches(fallbackCaches), true, cfg)
			if ok || attention == nil {
				t.Fatalf("the fused launch ran or declined without a product: ok %t attention %v", ok, attention)
			}
			want := projectTargetQ8(l.Attention.Output, l.Attention.OutputQ8, gated)
			requireIdentical(t, "q8 fallback", attention, want)
			maximum := 0.0
			for _, v := range gated.AsType(mlx.DTypeFloat32).Floats() {
				maximum = max(maximum, math.Abs(float64(v)))
			}
			if maximum == 0 {
				t.Fatal("the gated attention is all zeros, so the comparison cannot bite")
			}
		})
	})
}

// layerCaches adapts fresh caches to a decoder layer visit.
func layerCaches(caches []cache.Cache) [numVisitCaches]cache.Layer {
	var out [numVisitCaches]cache.Layer
	for i, c := range caches {
		out[i] = c
	}
	return out
}

// The 8-bit attention weights must keep the whole forward within a small
// relative drift of the BF16 weights they come from, both at the
// short shapes the q8 kernels serve and at a hidden width they reject,
// where the per-tile quantized matmul takes over.
func TestAttentionQ8TracksBF16(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		for _, hidden := range []int{256, 192} {
			rng := rand.New(rand.NewPCG(71, 73))
			mlx.Scoped(func() {
				bf16, stacked, qRows, kvRows := q8TestAttention(rng, hidden)
				q8 := bf16
				all := newQ8Linear(stacked)
				q8.ProjectionQ8 = all
				shape := shapeOnly(stacked.Dim(0), stacked.Dim(1))
				q8.Projection = nn.NewLinear(shape, nil)
				q8.QueryRows = nn.NewLinear(shape.Slice(mlx.Slice(0, qRows), mlx.Slice()), nil)
				q8.KeyRows = nn.NewLinear(shape.Slice(mlx.Slice(qRows, qRows+kvRows), mlx.Slice()), nil)
				q8.ValueRows = nn.NewLinear(shape.Slice(mlx.Slice(qRows+kvRows, qRows+2*kvRows), mlx.Slice()), nil)
				q8.QueryRowsQ8, q8.KeyRowsQ8, q8.ValueRowsQ8 = all.slice(0, qRows), all.slice(qRows, qRows+kvRows), all.slice(qRows+kvRows, qRows+2*kvRows)
				q8.OutputQ8 = newQ8Linear(bf16.Output.Weight)
				q8.Output = nn.NewLinear(shapeOnly(q8.Output.Weight.Dim(0), q8.Output.Weight.Dim(1)), nil)
				wantCaches, gotCaches := q8TestCaches(bf16, hidden), q8TestCaches(bf16, hidden)
				defer closeCaches(wantCaches)
				defer closeCaches(gotCaches)
				for _, step := range [][2]int{{0, 8}, {8, 3}, {11, 1}} {
					offset, tokens := step[0], step[1]
					b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, tokens), SeqOffsets: []int32{int32(offset)}, SeqQueryLens: []int32{int32(tokens)}}
					qp, kp, vp := draftTestValues(rng, 1, 1, tokens, hidden), draftTestValues(rng, 1, 1, tokens, hidden), draftTestValues(rng, 1, 1, tokens, hidden)
					want := bf16.forward(qp, kp, vp, b, wantCaches[0], wantCaches[1], wantCaches[2], false)
					got := q8.forward(qp, kp, vp, b, gotCaches[0], gotCaches[1], gotCaches[2], false)
					if want == nil || got == nil {
						t.Fatalf("hidden %d tokens %d: a forward declined", hidden, tokens)
					}
					requireDrift(t, fmt.Sprintf("hidden %d, %d tokens at %d", hidden, tokens, offset), got, want, 3e-2)
				}
			})
		}
	})
}
