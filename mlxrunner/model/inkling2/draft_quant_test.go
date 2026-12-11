package inkling2

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/sample"
)

func draftTestValues(rng *rand.Rand, scale float64, shape ...int) *mlx.Array {
	size := 1
	for _, d := range shape {
		size *= d
	}
	data := make([]float32, size)
	for i := range data {
		data[i] = float32(rng.NormFloat64() * scale)
	}
	return mlx.FromValues(data, shape...).AsType(mlx.DTypeBFloat16)
}

func requireDrift(t *mlxtest.T, name string, got, want *mlx.Array, maxRelativeL2 float64) {
	t.Helper()
	if !slices.Equal(got.Dims(), want.Dims()) {
		t.Fatalf("%s: shape %v, want %v", name, got.Dims(), want.Dims())
	}
	var diffSq, wantSq float64
	g, w := got.AsType(mlx.DTypeFloat32).Flatten(0, -1).Floats(), want.AsType(mlx.DTypeFloat32).Flatten(0, -1).Floats()
	for i := range w {
		d := float64(g[i]) - float64(w[i])
		diffSq += d * d
		wantSq += float64(w[i]) * float64(w[i])
	}
	relative := math.Sqrt(diffSq / wantSq)
	t.Logf("%s: relative L2 drift %.2e", name, relative)
	if !(relative <= maxRelativeL2) {
		t.Errorf("%s: relative L2 drift %.2e exceeds %.0e", name, relative, maxRelativeL2)
	}
}

// requireIdentical requires nonempty, finite arrays with the same bits.
func requireIdentical(t *mlxtest.T, name string, got, want *mlx.Array) {
	t.Helper()
	if err := identicalDraftArrays(got, want); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
}

func identicalDraftArrays(got, want *mlx.Array) error {
	if got.DType() != want.DType() || !slices.Equal(got.Dims(), want.Dims()) {
		return fmt.Errorf("%v %v, want %v %v", got.DType(), got.Dims(), want.DType(), want.Dims())
	}
	if got.Size() == 0 {
		return fmt.Errorf("empty arrays")
	}
	g := mlx.Contiguous(got.AsType(mlx.DTypeFloat32), false).Floats()
	w := mlx.Contiguous(want.AsType(mlx.DTypeFloat32), false).Floats()
	for i := range w {
		if math.IsNaN(float64(g[i])) || math.IsInf(float64(g[i]), 0) || math.IsNaN(float64(w[i])) || math.IsInf(float64(w[i]), 0) {
			return fmt.Errorf("non-finite value %d: got %g, want %g", i, g[i], w[i])
		}
		if math.Float32bits(g[i]) != math.Float32bits(w[i]) {
			return fmt.Errorf("value %d is %g, want %g", i, g[i], w[i])
		}
	}
	return nil
}

func TestIdenticalDraftArraysRejectInvalidComparisons(t *testing.T) {
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for _, tc := range []struct {
		name      string
		got, want []float32
		valid     bool
	}{
		{"equal", []float32{1, 2}, []float32{1, 2}, true},
		{"unequal", []float32{1, 2}, []float32{1, 3}, false},
		{"empty", nil, nil, false},
		{"actual nan", []float32{nan}, []float32{1}, false},
		{"expected nan", []float32{1}, []float32{nan}, false},
		{"matching nan", []float32{nan}, []float32{nan}, false},
		{"matching infinity", []float32{inf}, []float32{inf}, false},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			mlx.Scoped(func() {
				array := func(values []float32) *mlx.Array {
					if len(values) == 0 {
						return mlx.Zeros(mlx.DTypeFloat32, 0)
					}
					return mlx.FromValues(values, len(values))
				}
				if err := identicalDraftArrays(array(tc.got), array(tc.want)); (err == nil) != tc.valid {
					t.Fatalf("comparison error = %v, want valid %t", err, tc.valid)
				}
			})
		})
	}
}

// requireClose fails unless max|got-want| is within fraction of max|want|.
func requireClose(t *mlxtest.T, name string, got, want *mlx.Array, fraction float64) {
	t.Helper()
	if err := requireRelative(name, got, want, fraction); err != nil {
		t.Fatal(err)
	}
}

// Stacked projections split back into the stock product of each weight. BF16
// weights differ only in FP32 reduction order. Quantized weights match the
// FP32 product of their dequantized values within the BF16 roundings of the
// result and, in tiled kernels, of the dequantized weights. 8-bit weights also
// stay within their quantization error of the BF16 product.
func TestDraftProjectionMatchesStock(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			rng := rand.New(rand.NewPCG(7, 23))
			const width = 512
			weights := []*mlx.Array{draftTestValues(rng, 0.03, 384, width), draftTestValues(rng, 0.03, 128, width), draftTestValues(rng, 0.03, 128, width)}
			for _, rows := range []int{1, 3, 8, 24} {
				x := draftTestValues(rng, 1, 1, rows, width)
				for _, bits := range []int{0, 8, draftVocabularyBits} {
					p := newDraftProjection(bits, weights...)
					if (p.Scales != nil) != (bits > 0) || p.bits != bits {
						t.Fatalf("%d bits: projection holds %d-bit weights, quantized %t", bits, p.bits, p.Scales != nil)
					}
					got := p.forward(x)
					var dequantized *mlx.Array
					if bits > 0 {
						dequantized = mlx.Dequantize(p.Weight, p.Scales.AsType(mlx.DTypeFloat32), p.Biases.AsType(mlx.DTypeFloat32), draftGroupSize, bits, "affine", nil)
					}
					start := 0
					for i, w := range weights {
						name := fmt.Sprintf("%d rows, %d bits, projection %d", rows, bits, i)
						stock := x.Matmul(w.Transpose(1, 0))
						if dequantized == nil {
							requireDrift(t, name, got[i], stock, 4e-3)
							continue
						}
						rowsOf := dequantized.Slice(mlx.Slice(start, start+w.Dim(0)), mlx.Slice())
						start += w.Dim(0)
						requireDrift(t, name, got[i], x.AsType(mlx.DTypeFloat32).Matmul(rowsOf.Transpose(1, 0)), 6e-3)
						if bits == 8 {
							requireDrift(t, name+" against BF16", got[i], stock, 2e-2)
						}
					}
				}
			}
		})
	})
}

// Affine groups cannot tile an input width that is not a multiple of
// draftGroupSize, so such a projection keeps its BF16 weights.
func TestDraftProjectionKeepsUntiledWidths(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			rng := rand.New(rand.NewPCG(13, 17))
			const width = draftGroupSize + 32
			weights := []*mlx.Array{draftTestValues(rng, 0.03, 64, width), draftTestValues(rng, 0.03, 32, width)}
			p := newDraftProjection(draftBits, weights...)
			if p.Scales != nil || p.Biases != nil || p.bits != 0 {
				t.Fatalf("width %d: projection holds %d-bit weights, quantized %t", width, p.bits, p.Scales != nil)
			}
			x := draftTestValues(rng, 1, 1, 3, width)
			got := p.forward(x)
			for i, w := range weights {
				requireDrift(t, fmt.Sprintf("projection %d", i), got[i], x.Matmul(w.Transpose(1, 0)), 4e-3)
			}
		})
	})
}

// One product with the tap weights forms every mixture of the per-mixture
// weighted sums up to FP32 summation order.
func TestDraftMixesMatchWeightedSums(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			rng := rand.New(rand.NewPCG(3, 41))
			const width, taps, layers, rows = 256, 4, 3, 3
			d := &draft{
				config:        draftConfig{Width: width, Taps: make([]int, taps), Epsilon: 1e-6},
				Fuse:          mlx.SoftmaxAxis(draftTestValues(rng, 1, layers+1, taps).AsType(mlx.DTypeFloat32), -1, true).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32),
				RecurrentNorm: mlx.AddScalar(draftTestValues(rng, 0.1, width).AsType(mlx.DTypeFloat32), 1),
				Layers:        make([]draftLayer, layers),
			}
			for i := range d.Layers {
				d.Layers[i].ContextNorm = mlx.AddScalar(draftTestValues(rng, 0.1, width).AsType(mlx.DTypeFloat32), 1)
			}
			features := draftTestValues(rng, 2, 1, rows, taps*width)
			got := d.mixes(features)
			x := features.Reshape(1, rows, taps, width).AsType(mlx.DTypeFloat32)
			var norms []*mlx.Array
			for _, l := range d.Layers {
				norms = append(norms, l.ContextNorm)
			}
			for i, norm := range append(norms, d.RecurrentNorm) {
				weights := d.Fuse.Slice(mlx.Slice(i, i+1), mlx.Slice()).Reshape(1, 1, taps, 1)
				want := modelRMS(mlx.Sum(mlx.Mul(x, weights), 2, false), norm, 1e-6)
				requireDrift(t, fmt.Sprintf("mixture %d", i), got[i], want, 4e-3)
			}
		})
	})
}

// The compiled residual sum, recurrent gate and score correction keep the
// rounding of the separate ops they replace.
func TestDraftCompiledStepsMatchEager(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.EnableCompile()
		mlx.Scoped(func() {
			rng := rand.New(rand.NewPCG(11, 5))
			tolerance := 0.0
			if mlx.CUDAIsAvailable() {
				// CUDA compilation can reorder Sigmoid/Tanh's accumulation,
				// changing the result by one BF16 ULP. Metal stays bit-exact.
				tolerance = 5e-3
			}
			same := func(name string, got, want *mlx.Array) {
				t.Helper()
				if got == nil || want == nil {
					t.Fatalf("%s: missing compiled or eager result", name)
				}
				if want.Size() == 0 || !slices.Equal(got.Dims(), want.Dims()) {
					t.Fatalf("%s: got shape %v, want nonempty shape %v", name, got.Dims(), want.Dims())
				}
				if err := requireAbsolute(name, got.Flatten(0, -1), want.Flatten(0, -1), tolerance); err != nil {
					t.Fatal(err)
				}
			}
			for _, dtype := range []mlx.DType{mlx.DTypeBFloat16, mlx.DTypeFloat32} {
				residual := draftTestValues(rng, 2.5, 1, 8, 512).AsType(dtype)
				update := draftTestValues(rng, 0.7, 1, 8, 512)
				want := residual.AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32).Add(update.AsType(mlx.DTypeFloat32))
				same(fmt.Sprintf("residual sum from %v", dtype), draftResidualSum(residual, update), want)
			}
			state := mlx.Zeros(mlx.DTypeBFloat16, 1, 256)
			for step := range 3 {
				gates := draftTestValues(rng, 3, 1, 768)
				got := compiledGatedState(gates, state)
				wantNext, wantLatent := gatedState(gates, state)
				same(fmt.Sprintf("state %d", step), got[0], wantNext)
				same(fmt.Sprintf("latent %d", step), got[1], wantLatent)
				state = wantNext
			}
			correct := compiledCorrection(30, 0)
			for _, scale := range []float64{4, 40} {
				base := draftTestValues(rng, scale, 1, 4096)
				folded := draftTestValues(rng, scale/4, 1, 4096)
				bias := draftTestValues(rng, scale/8, 4096)
				same(fmt.Sprintf("corrected scores at %v", scale), correct(base, folded, bias), correctScores(base, folded, bias, 30))
			}
		})
	})
}

// draftTestTensors returns a small MTP head under the published tensor names.
func draftTestTensors(rng *rand.Rand, c draftConfig, vocab int) map[string]*mlx.Array {
	norm := func(width int) *mlx.Array {
		return mlx.AddScalar(draftTestValues(rng, 0.1, width).AsType(mlx.DTypeFloat32), 1).AsType(mlx.DTypeBFloat16)
	}
	t := map[string]*mlx.Array{}
	p := "draft."
	t[p+"fuse_weight"] = draftTestValues(rng, 1, c.NumLayers+1, len(c.Taps))
	t[p+"mask_embed"] = draftTestValues(rng, 1, c.Width)
	t[p+"norm.weight"] = norm(c.Width)
	m := p + "markov_head."
	t[m+"dflare_norm.weight"] = norm(c.Width)
	t[m+"markov_w1.weight"] = draftTestValues(rng, 0.5, vocab, c.StateWidth)
	t[m+"rnn_proj.weight"] = draftTestValues(rng, 0.05, 3*c.StateWidth, 2*(c.StateWidth+c.Width))
	t[m+"rnn_proj.bias"] = draftTestValues(rng, 0.1, 3*c.StateWidth)
	t[m+"hidden_out.weight"] = draftTestValues(rng, 0.1, c.Width, c.StateWidth)
	t[m+"hidden_out.bias"] = draftTestValues(rng, 0.1, c.Width)
	kv := c.KVHeads * c.HeadDim
	for i := range c.NumLayers {
		l := fmt.Sprintf("%slayers.%d.", p, i)
		a := l + "self_attn."
		t[l+"input_layernorm.weight"] = norm(c.Width)
		t[l+"post_attention_layernorm.weight"] = norm(c.Width)
		t[l+"dflare_norm.weight"] = norm(c.Width)
		t[a+"q_norm.weight"] = norm(c.HeadDim)
		t[a+"k_norm.weight"] = norm(c.HeadDim)
		t[a+"k_norm_ctx.weight"] = norm(c.HeadDim)
		t[a+"q_proj.weight"] = draftTestValues(rng, 0.08, c.Heads*c.HeadDim, c.Width)
		t[a+"k_proj.weight"] = draftTestValues(rng, 0.08, kv, c.Width)
		t[a+"v_proj.weight"] = draftTestValues(rng, 0.08, kv, c.Width)
		t[a+"k_proj_ctx.weight"] = draftTestValues(rng, 0.08, kv, c.Width)
		t[a+"v_proj_ctx.weight"] = draftTestValues(rng, 0.08, kv, c.Width)
		t[a+"o_proj.weight"] = draftTestValues(rng, 0.08, c.Width, c.Heads*c.HeadDim)
		t[l+"mlp.gate_proj.weight"] = draftTestValues(rng, 0.08, c.FFWidth, c.Width)
		t[l+"mlp.up_proj.weight"] = draftTestValues(rng, 0.08, c.FFWidth, c.Width)
		t[l+"mlp.down_proj.weight"] = draftTestValues(rng, 0.06, c.Width, c.FFWidth)
	}
	return t
}

// A head loaded with the shipped weight widths proposes from scores close to
// the BF16 head's, and every weight it reads is an exported array that the
// runner collects and keeps alive. The 4-bit vocabulary head alone moves the
// scores several times further than the 8-bit projections, so the BF16
// reference reads the same 4-bit vocabulary values: the scores then measure
// the 8-bit drift and the quantized head's product.
func TestDraftQuantizedHeadTracksBF16(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("the draft quantizes its weights on Metal only")
		}
		mlx.Scoped(func() {
			rng := rand.New(rand.NewPCG(29, 3))
			const vocab = 1024
			c := draftConfig{
				Width: 256, NumLayers: 2, Heads: 4, KVHeads: 2, HeadDim: 64, FFWidth: 512,
				LocalLayers: []int{0}, Window: 16, RopeTheta: 1e6, Epsilon: 1e-6, Block: 8,
				StateWidth: 64, HeadType: "rnn_hidden", Taps: []int{1, 2},
			}
			target := &targetModel{
				config:    textConfig{HiddenSize: c.Width, VocabSize: vocab, UnpaddedVocab: vocab, NormEps: 1e-6, LogitCap: 30},
				Embed:     nn.NewEmbedding(draftTestValues(rng, 1, vocab, c.Width)),
				EmbedNorm: mlx.AddScalar(draftTestValues(rng, 0.1, c.Width).AsType(mlx.DTypeFloat32), 1),
				Output:    nn.NewLinear(draftTestValues(rng, 0.1, vocab, c.Width), nil),
			}
			tensors := draftTestTensors(rng, c, vocab)
			load := func(bits, vocabularyBits int) *draft {
				d := &draft{config: c, target: target, prefix: "draft."}
				if err := d.loadWeights(tensors, bits, vocabularyBits); err != nil {
					t.Fatal(err)
				}
				mlx.Eval(mlx.Collect(d)...)
				return d
			}
			quantized, reference := load(draftBits, draftVocabularyBits), load(0, 0)
			vocabulary := quantized.Vocabulary
			if vocabulary == nil || vocabulary.Scales == nil || vocabulary.bits != draftVocabularyBits ||
				quantized.Folded.Scales == nil || quantized.Folded.bits != draftBits || quantized.Layers[0].GateUp.bits != draftBits {
				t.Fatal("the draft did not load the shipped weight widths")
			}
			if reference.Vocabulary != nil {
				t.Fatal("the BF16 draft copied the target's vocabulary head")
			}
			reference.Vocabulary = newDraftProjection(0, mlx.Dequantize(vocabulary.Weight, vocabulary.Scales, vocabulary.Biases, draftGroupSize, vocabulary.bits, "affine", nil))
			collected := mlx.Collect(quantized)
			for _, p := range []*draftProjection{quantized.Vocabulary, quantized.Folded, quantized.Layers[1].QKV, quantized.Layers[1].ContextKV, quantized.Layers[1].Down} {
				for _, a := range []*mlx.Array{p.Weight, p.Scales, p.Biases} {
					if !slices.Contains(collected, a) {
						t.Fatal("a quantized draft weight is not collected")
					}
				}
			}

			proposal := func(d *draft) (hidden, scores *mlx.Array) {
				states := d.NewCaches()
				defer func() {
					for _, s := range states {
						s.Free()
					}
				}()
				width := len(c.Taps) * c.Width
				d.Forward(&batch.Batch{SeqOffsets: []int32{0}, Hidden: draftTestValues(rand.New(rand.NewPCG(1, 1)), 1, 1, 40, width)}, nil, cache.Layers(states))
				b := &batch.Batch{
					InputIDs: mlx.FromValues([]int32{17, 0, 0, 0, 0, 0, 0, 0}, 1, 8), SeqOffsets: []int32{40}, SeqQueryLens: []int32{8},
					Hidden: draftTestValues(rand.New(rand.NewPCG(2, 2)), 1, 1, 3, width),
				}
				h, _ := d.Forward(b, nil, cache.Layers(states))
				rows := h.Slice(mlx.Slice(), mlx.Slice(1, 8), mlx.Slice())
				logits := d.Unembed(rows)
				i := 0
				d.Select(rows.Slice(mlx.Slice(), mlx.Slice(0, 3), mlx.Slice()), logits.Slice(mlx.Slice(), mlx.Slice(0, 3), mlx.Slice()), mlx.FromValues([]int32{17}, 1),
					func(ids, s *mlx.Array) (*mlx.Array, *mlx.Array) {
						// Feed both heads the same proposals so their scores stay comparable.
						if i == 0 {
							scores = s
						} else {
							scores = mlx.Concatenate([]*mlx.Array{scores, s}, 0)
						}
						i++
						return mlx.FromValues([]int32{int32(100 * i)}, 1), s
					})
				mlx.Eval(rows, scores)
				return rows, scores
			}
			// Compare whole score rows; the proposal restriction masks a tail that
			// differs between the heads.
			for _, d := range []*draft{quantized, reference} {
				d.correct = compiledCorrection(d.target.config.LogitCap, 0)
			}
			gotHidden, gotScores := proposal(quantized)
			wantHidden, wantScores := proposal(reference)
			requireDrift(t, "block hidden", gotHidden, wantHidden, 3e-2)
			requireDrift(t, "proposal scores", gotScores, wantScores, 3e-2)
		})
	})
}

func TestDraftBatchIndependentContexts(t *testing.T) {
	for _, bits := range []int{0, draftBits} {
		mlxtest.RunSubtest(t, fmt.Sprintf("bits=%d", bits), func(t *mlxtest.T) {
			mlx.Scoped(func() {
				rng := rand.New(rand.NewPCG(37, 11))
				const vocab = 256
				c := draftConfig{
					Width: 128, NumLayers: 2, Heads: 4, KVHeads: 2, HeadDim: 32, FFWidth: 256,
					LocalLayers: []int{0}, Window: 16, RopeTheta: 1e6, Epsilon: 1e-6, Block: 8,
					StateWidth: 64, HeadType: "rnn_hidden", Taps: []int{1, 2},
				}
				target := &targetModel{
					config:    textConfig{HiddenSize: c.Width, VocabSize: vocab, UnpaddedVocab: vocab, NormEps: 1e-6, LogitCap: 30},
					Embed:     nn.NewEmbedding(draftTestValues(rng, 1, vocab, c.Width)),
					EmbedNorm: mlx.AddScalar(draftTestValues(rng, 0.1, c.Width).AsType(mlx.DTypeFloat32), 1),
					Output:    nn.NewLinear(draftTestValues(rng, 0.1, vocab, c.Width), nil),
				}
				d := &draft{config: c, target: target, prefix: "draft."}
				vocabularyBits := 0
				if bits > 0 {
					vocabularyBits = draftVocabularyBits
				}
				if err := d.loadWeights(draftTestTensors(rng, c, vocab), bits, vocabularyBits); err != nil {
					t.Fatal(err)
				}
				// Isolate selection from ForwardBatch rounding by feeding the same
				// computed hiddens and logits to the row and shared selectors.
				for _, rows := range []int{4, 8} {
					serialSampler, sharedSampler := sample.New(vocab), sample.New(vocab)
					defer serialSampler.Free()
					defer sharedSampler.Free()
					anchors, slotIDs := make([]int32, rows), make([]int, rows)
					for i := range rows {
						anchors[i], slotIDs[i] = int32(i+1), 19-2*i
						opts := sample.Options{
							Temperature: []float32{0, 0.7, 1.2}[i%3], UseSeed: true, Seed: 91 + 37*i,
							TopK: 13 + i, TopP: 0.85, MinP: 0.04, RepeatLastN: 16, RepeatPenalty: 1.1 + float32(i)*0.01,
							PresencePenalty: 0.1, FrequencyPenalty: 0.1,
						}
						history := []int32{int32(i + 1), int32(i + 3), int32(i + 1)}
						serialSampler.Add(slotIDs[i], opts, history)
						sharedSampler.Add(slotIDs[i], opts, history)
					}
					for round := range 4 {
						h := draftTestValues(rand.New(rand.NewPCG(uint64(rows), uint64(round+1))), 0.2, rows, 3, 2*c.Width)
						logits := d.Unembed(h)
						sharedTokens, _, sharedProbs := d.SelectBatch(h, logits, mlx.FromValues(anchors, rows),
							func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
								tokens, probs := make([]*mlx.Array, rows), make([]*mlx.Array, rows)
								for i := range rows {
									row := mlx.Slice(i, i+1)
									token, dist := sharedSampler.SampleCandidates(slotIDs[i], ids.Slice(row, mlx.Slice()), scores.Slice(row, mlx.Slice()))
									tokens[i], probs[i] = token, dist.Probs
								}
								return mlx.Concatenate(tokens, 0), mlx.Concatenate(probs, 0)
							})
						for i := range rows {
							label := fmt.Sprintf("seeded selector rows%d round%d slot%d", rows, round, slotIDs[i])
							row := mlx.Slice(i, i+1)
							serialTokens, _, serialProbs := d.Select(h.Slice(row, mlx.Slice(), mlx.Slice()), logits.Slice(row, mlx.Slice(), mlx.Slice()), mlx.FromValues(anchors[i:i+1], 1),
								func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
									token, dist := serialSampler.SampleCandidates(slotIDs[i], ids, scores)
									return token, dist.Probs
								})
							requireIdentical(t, label+" tokens", sharedTokens.Slice(row, mlx.Slice()), serialTokens)
							requireIdentical(t, label+" probabilities", sharedProbs.Slice(row, mlx.Slice(), mlx.Slice()), serialProbs)
							// Proposal draws must leave history untouched and advance only
							// their own seeded stream before the next target draw.
							targetLogits := draftTestValues(rand.New(rand.NewPCG(uint64(i+1), uint64(round+7))), 1, 1, vocab)
							serialDist := serialSampler.Distribution(slotIDs[i], targetLogits, nil)
							sharedDist := sharedSampler.Distribution(slotIDs[i], targetLogits, nil)
							requireIdentical(t, label+" target distribution", sharedDist.Probs, serialDist.Probs)
							if serialDist.IDs != nil {
								requireIdentical(t, label+" target support", sharedDist.IDs, serialDist.IDs)
							}
							serialNext := serialSampler.Sample([]int{slotIDs[i]}, targetLogits)
							sharedNext := sharedSampler.Sample([]int{slotIDs[i]}, targetLogits)
							requireIdentical(t, label+" next target token", sharedNext.Token, serialNext.Token)
						}
					}
				}
				features := func(row, count, round int) *mlx.Array {
					if count == 0 {
						return nil
					}
					return draftTestValues(rand.New(rand.NewPCG(uint64(row+1), uint64(round+1))), 1, 1, count, len(c.Taps)*c.Width)
				}
				const rows = 3
				serial, together := make([][]cache.Cache, rows), make([][]cache.Cache, rows)
				for i, seed := range []int{0, 3, 19} {
					serial[i], together[i] = d.NewCaches(), d.NewCaches()
					for _, states := range [][]cache.Cache{serial[i], together[i]} {
						for _, state := range states {
							defer state.Free()
						}
						if seed > 0 {
							d.Forward(&batch.Batch{SeqOffsets: []int32{0}, Hidden: features(i, seed, 0)}, nil, cache.Layers(states))
						}
					}
				}
				for round, counts := range [][]int{{2, 0, 1}, {0, 3, 2}, {1, 2, 0}, {0, 0, 0}} {
					inputs := make([]*batch.Batch, rows)
					want := make([]*mlx.Array, rows)
					for i, count := range counts {
						offset := serial[i][0].Offset()
						inputs[i] = &batch.Batch{
							InputIDs:   mlx.FromValues([]int32{int32(i + 1), 0, 0, 0, 0, 0, 0, 0}, 1, 8),
							SeqOffsets: []int32{int32(offset)}, SeqQueryLens: []int32{8}, Hidden: features(i, count, round+1),
						}
						for _, states := range [][]cache.Cache{serial[i], together[i]} {
							for _, state := range states {
								state.PrepareSnapshots([]int{offset + count})
							}
						}
						want[i], _ = d.Forward(inputs[i], nil, cache.Layers(serial[i]))
					}
					got := d.ForwardBatch(inputs, together)
					logits := d.Unembed(got.Slice(mlx.Slice(), mlx.Slice(1, 4), mlx.Slice()))
					choose := func(_ *mlx.Array, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
						return scores.Argmax(-1, false).AsType(mlx.DTypeInt32), mlx.SoftmaxAxis(scores.AsType(mlx.DTypeFloat32), -1, true)
					}
					allAnchors := mlx.FromValues([]int32{1, 2, 3}, rows)
					allTokens, _, allProbabilities := d.SelectBatch(got.Slice(mlx.Slice(), mlx.Slice(1, 4), mlx.Slice()), logits, allAnchors, choose)
					for i := range rows {
						label := fmt.Sprintf("round %d row %d", round, i)
						row := got.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())
						// Serial and batched projections can select different matrix kernels.
						// Allow BF16 rounding in computed hiddens; committed features must match exactly.
						requireDrift(t, label+" hidden", row.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, c.Width)), want[i].Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, c.Width)), 1e-2)
						requireIdentical(t, label+" last committed feature", row.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(c.Width, mlx.End)), want[i].Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(c.Width, mlx.End)))
						// Compare selectors using identical hiddens and logits so forward
						// rounding cannot change their conditional distributions.
						short := row.Slice(mlx.Slice(), mlx.Slice(1, 4), mlx.Slice())
						anchor := inputs[i].InputIDs.Slice(mlx.Slice(), mlx.Slice(0, 1)).Squeeze(1)
						tokens, _, probabilities := d.Select(short, logits.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()), anchor, choose)
						requireIdentical(t, label+" shared selector tokens", allTokens.Slice(mlx.Slice(i, i+1), mlx.Slice()), tokens)
						requireIdentical(t, label+" shared selector probabilities", allProbabilities.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()), probabilities)
						for layer := range serial[i] {
							a, b := together[i][layer], serial[i][layer]
							if a.Offset() != b.Offset() {
								t.Fatalf("%s layer %d offset=%d want=%d", label, layer, a.Offset(), b.Offset())
							}
							for state, value := range a.State() {
								requireDrift(t, fmt.Sprintf("%s layer %d state %d", label, layer, state), value, b.State()[state], 1e-2)
							}
							boundary := int(inputs[i].SeqOffsets[0]) + counts[i]
							for _, state := range []cache.Cache{a, b} {
								snapshots := state.TakeSnapshots()
								if len(snapshots) != 1 {
									t.Fatalf("%s layer %d snapshots=%d want=1", label, layer, len(snapshots))
								}
								if !state.Restore(nil, boundary) && !state.Restore(snapshots[0], boundary) {
									t.Fatalf("%s layer %d failed rollback to %d", label, layer, boundary)
								}
								if snapshots[0] != nil {
									snapshots[0].Close()
								}
							}
							for state, value := range a.State() {
								requireIdentical(t, fmt.Sprintf("%s restored layer %d state %d", label, layer, state), value, b.State()[state])
							}
						}
					}
				}
			})
		})
	}
}
