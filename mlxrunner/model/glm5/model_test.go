package glm5

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The cache tests compare float32 results across prefill and decode shapes.
// MLX caches this setting on the first matmul, so set it before any test runs.
func TestMain(m *testing.M) {
	if err := os.Setenv("MLX_ENABLE_TF32", "0"); err != nil {
		panic(err)
	}
	os.Exit(m.Run())
}

func TestGLMSparseIndexCausalityAndPooling(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			identity := nn.NewLinear(mlx.FromValues([]float32{1}, 1, 1), nil)
			x := mlx.FromValues([]float32{1, 1, 1, 1, 1}, 1, 5, 1)
			positions := mlx.FromValues([]int32{0}, 1)
			cfg := &textConfig{IndexHeads: 1, IndexWidth: 1, IndexTopK: 2}
			indexer := &sparseIndexer{Query: identity, Mix: identity, pool: 1}
			keys := mlx.FromValues([]float32{4, 1, 2, 5, 3}, 1, 1, 5, 1)
			plain := indexer.selectKeys(x, x, keys, positions, cfg, false).mask
			wantPlain := []int32{
				1, 0, 0, 0, 0,
				1, 1, 0, 0, 0,
				1, 0, 1, 0, 0,
				1, 0, 0, 1, 0,
				1, 0, 0, 1, 0,
			}
			if got := plain.Equal(mlx.FromValue(float32(0))).AsType(mlx.DTypeInt32).Ints(); !slices.Equal(got, wantPlain) {
				t.Errorf("token mask = %v, want %v", got, wantPlain)
			}
			last := x.Slice(mlx.Slice(), mlx.Slice(4, 5), mlx.Slice())
			offset := mlx.FromValues([]int32{4}, 1)
			chosen := indexer.selectKeys(last, last, keys, offset, cfg, true)
			if got, want := chosen.keyIndices.Ints(), []int32{0, 3}; !slices.Equal(got, want) {
				t.Errorf("gathered token indices = %v, want %v", got, want)
			}

			indexer.pool = 2
			indexer.PoolPosition = mlx.Zeros(mlx.DTypeFloat32, 2, 1)
			packed := mlx.FromValues([]float32{4, 0, 1, 0, 2, 0, 5, 0, 3, 0}, 1, 1, 5, 2)
			pooled := indexer.selectKeys(x, x, packed, positions, cfg, false).mask
			wantPooled := []int32{
				1, 0, 0, 0, 0,
				1, 1, 0, 0, 0,
				1, 1, 1, 0, 0,
				0, 0, 1, 1, 0,
				0, 0, 1, 1, 1,
			}
			if got := pooled.Equal(mlx.FromValue(float32(0))).AsType(mlx.DTypeInt32).Ints(); !slices.Equal(got, wantPooled) {
				t.Errorf("pooled mask = %v, want %v", got, wantPooled)
			}
			chosen = indexer.selectKeys(last, last, packed, offset, cfg, true)
			if got, want := chosen.keyIndices.Ints(), []int32{2, 3, 4}; !slices.Equal(got, want) {
				t.Errorf("gathered pooled indices = %v, want %v", got, want)
			}
		})
	})
}

func TestGLMKimiDeltaScanDecayAndSnapshots(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			q := mlx.FromValues([]float32{1, 1, 1, 1}, 1, 2, 1, 2)
			k := mlx.FromValues([]float32{1, 0, 0, 1}, 1, 2, 1, 2)
			v := mlx.FromValues([]float32{4, 2, 8, 6}, 1, 2, 1, 2)
			decay := mlx.FromValues([]float32{1, 1, .25, .5}, 1, 2, 1, 2)
			beta := mlx.FromValues([]float32{.5, .5}, 1, 2, 1)
			state := mlx.Zeros(mlx.DTypeFloat32, 1, 1, 2, 2)
			out, boundaries := kimiDeltaScan(q, k, v, decay, beta, state, []int{1})
			mlx.Eval(out, boundaries[0], boundaries[1])
			if got, want := out.Floats(), []float32{2, 1, 4.5, 3.25}; !slices.Equal(got, want) {
				t.Errorf("Kimi Delta output = %v, want %v", got, want)
			}
			if got, want := boundaries[0].Floats(), []float32{2, 1, 0, 0}; !slices.Equal(got, want) {
				t.Errorf("Kimi Delta first snapshot = %v, want %v", got, want)
			}
			if got, want := boundaries[1].Floats(), []float32{.5, .25, 4, 3}; !slices.Equal(got, want) {
				t.Errorf("Kimi Delta final state = %v, want %v", got, want)
			}
		})
	})
}

func TestGLMKimiDeltaTiledPrefillSnapshots(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const length = 143
			q := mlx.FromValues(slices.Repeat([]float32{.5, .75}, length), 1, length, 1, 2)
			k := mlx.FromValues(slices.Repeat([]float32{.25, .5}, length), 1, length, 1, 2)
			v := mlx.FromValues(slices.Repeat([]float32{6, 2}, length), 1, length, 1, 2)
			decay := mlx.FromValues(slices.Repeat([]float32{.94, .8}, length), 1, length, 1, 2)
			beta := mlx.FromValues(slices.Repeat([]float32{.5}, length), 1, length, 1)
			state := mlx.Zeros(mlx.DTypeFloat32, 1, 1, 2, 2)
			splits := []int{3, 127, 128, 129, 137}
			out, states := kimiDeltaScan(q, k, v, decay, beta, state, splits)
			wantOut, wantStates := kimiDeltaTile(q, k, v, decay, beta, state, 0, length, splits)
			if len(states) != len(wantStates) {
				t.Fatalf("tiled scan returned %d states, want %d", len(states), len(wantStates))
			}
			if !slices.Equal(out.Floats(), wantOut.Floats()) {
				t.Error("tiled scan changed the output")
			}
			for i, want := range wantStates {
				if !slices.Equal(states[i].Floats(), want.Floats()) {
					t.Errorf("tiled scan changed state %d", i)
				}
			}
		})
	})
}

func TestGLMKimiDeltaMetalMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		mlx.Scoped(func() {
			const rows, length, heads, width = 2, 147, 2, 128
			input := func(phase, bias, scale float64, shape ...int) *mlx.Array {
				size := 1
				for _, dim := range shape {
					size *= dim
				}
				values := make([]float32, size)
				for i := range values {
					values[i] = float32(bias + scale*math.Sin(phase*float64(i+1)))
				}
				return mlx.FromValues(values, shape...)
			}
			q := input(.13, 0, .06, rows, length, heads, width)
			k := input(.37, 0, .11, rows, length, heads, width)
			v := input(.41, 0, .2, rows, length, heads, width)
			decay := input(.51, .8, .15, rows, length, heads, width)
			beta := input(.73, .65, .2, rows, length, heads)
			state := input(.19, 0, .09, rows, heads, width, width)
			splits := []int{1, 83, 128}
			out, states, ran := kimiDeltaMetalScan(q, k, v, decay, beta, state, splits)
			if !ran {
				t.Fatal("channelwise Metal recurrence fell back")
			}
			wantOut, wantStates := kimiDeltaScan(q, k, v, decay, beta, state, splits)
			if len(states) != len(wantStates) {
				t.Fatalf("Metal scan returned %d states, want %d", len(states), len(wantStates))
			}
			states = append([]*mlx.Array{out}, states...)
			wantStates = append([]*mlx.Array{wantOut}, wantStates...)
			for i, want := range wantStates {
				// MLX's graph matmuls and the FP32 SIMD reduction round differently.
				if delta := mlx.Flatten(states[i].Subtract(want).Abs()).MaxAxis(0, false).Floats()[0]; !(delta <= 4e-5) {
					t.Errorf("Metal scan output %d max error = %g", i, delta)
				}
			}
		})
	})
}

func TestGLMFlashImageCanvas(t *testing.T) {
	t.Run("invalid head geometry", func(t *testing.T) {
		cfg := visionConfig{Layers: 1, Heads: math.MaxInt/2 + 1, Hidden: 8}
		if err := cfg.validate(8, 1, 2); err == nil {
			t.Fatal("accepted an invalid vision head count")
		}
	})
	p := imageProcessor{Patch: 14, Merge: 2, Frames: 2, Min: 16, Max: 8000}
	for _, tc := range []struct{ width, height, wantW, wantH, fitW, fitH int }{
		{112, 112, 112, 112, 112, 112},
		{200, 100, 224, 112, 200, 100},
		{16, 16, 112, 112, 112, 112},
		{224, 112, 224, 112, 224, 112},
	} {
		w, h, fitW, fitH := p.canvas(tc.width, tc.height)
		if w != tc.wantW || h != tc.wantH || fitW != tc.fitW || fitH != tc.fitH {
			t.Errorf("canvas for %dx%d = %dx%d with %dx%d content, want %dx%d with %dx%d content", tc.width, tc.height, w, h, fitW, fitH, tc.wantW, tc.wantH, tc.fitW, tc.fitH)
		}
	}
	w, h, fitW, fitH := p.canvas(9000, 5000)
	if w%28 != 0 || h%28 != 0 || w*h/(28*28) > p.Max || math.Abs(float64(fitW)/float64(fitH)-1.8) > .01 {
		t.Errorf("large image canvas = %dx%d with %dx%d content", w, h, fitW, fitH)
	}
}

func TestGLMSparseAttentionChunkedCache(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const heads, content, rotary, rank, length = 2, 2, 2, 3, 5
			cfg := &textConfig{
				Heads: heads, ContentWidth: content, RotaryWidth: rotary, KVRank: rank, ValueWidth: 2,
				IndexHeads: 1, IndexWidth: 4, IndexTopK: 2, RotaryInterleave: true, IndexerInterleave: true,
			}
			cfg.Rope.Theta = 10000
			frequencies := glmRotaryFrequencies(rotary, cfg.Rope.Theta)
			arr := func(rows, cols int, phase float64) *mlx.Array {
				data := make([]float32, rows*cols)
				for i := range data {
					data[i] = float32(math.Sin((float64(i)+1)*phase) + .4)
				}
				return mlx.FromValues(data, rows, cols)
			}
			attn := &sparseAttention{
				QueryDown: nn.NewLinear(arr(4, 4, .3), nil), QueryUp: nn.NewLinear(arr(heads*(content+rotary), 4, .7), nil),
				KVDown: nn.NewLinear(arr(rank+rotary, 4, .23), nil), Out: nn.NewLinear(arr(4, 4, .56), nil),
				QueryNorm: nn.NewRMSNorm(arr(1, 4, .2).Reshape(4), 1e-6), KVNorm: nn.NewRMSNorm(arr(1, rank, .41).Reshape(rank), 1e-6),
				EmbedQuery:        nn.NewMultiLinear(arr(heads*rank, content, .82).Reshape(heads, rank, content)),
				ExpandValues:      nn.NewMultiLinear(arr(heads*2, rank, .5).Reshape(heads, 2, rank)),
				RotaryFrequencies: frequencies,
				Indexer: &sparseIndexer{
					Query: nn.NewLinear(arr(4, 4, .57), nil), Key: nn.NewLinear(arr(4, 4, .9), nil), Mix: nn.NewLinear(arr(1, 4, .4), nil),
					KeyNorm: &nn.LayerNorm{Weight: arr(1, 4, .25).Reshape(4), Bias: arr(1, 4, .43).Reshape(4), Eps: 1e-6}, pool: 1,
					RotaryFrequencies: frequencies,
				},
			}

			x := arr(length, 4, .33).Reshape(1, length, 4)
			input := func(start, n int) (*batch.Batch, *mlx.Array) {
				positions := []int32{int32(start)}
				return &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, n), SeqOffsets: positions, SeqQueryLens: []int32{int32(n)}}, mlx.FromValues(positions, 1)
			}
			b, pos := input(0, length)
			full, fullSelection := attn.forward(x, b, nil, pos, cfg, nil)
			mlx.Eval(full)
			if len(fullSelection) != 1 || fullSelection[0].mask == nil {
				t.Fatal("sparse threshold was not crossed")
			}
			first, second := cache.NewKVCache(), cache.NewKVCache()
			defer first.Free()
			defer second.Free()
			b, pos = input(0, 2)
			out, _ := attn.forward(x.Slice(mlx.Slice(), mlx.Slice(0, 2), mlx.Slice()), b, first, pos, cfg, nil)
			mlx.Eval(append(first.State(), out)...)
			b, pos = input(2, 3)
			suffix := x.Slice(mlx.Slice(), mlx.Slice(2, 5), mlx.Slice())
			out, selections := attn.forward(suffix, b, first, pos, cfg, nil)
			checkOutput := func(label string, output, expected *mlx.Array) {
				t.Helper()
				got, want := output.Floats(), expected.Floats()
				if len(got) != len(want) {
					t.Fatalf("%s has %d values, want %d", label, len(got), len(want))
				}
				for i, value := range got {
					if math.IsNaN(float64(value)) || math.Abs(float64(value-want[i])) > 1e-4 {
						t.Fatalf("%s[%d] = %g, want %g", label, i, value, want[i])
					}
				}
			}
			want := full.Slice(mlx.Slice(), mlx.Slice(2, 5), mlx.Slice())
			checkOutput("cached suffix", out, want)

			short, shortPos := input(0, 3)
			shortResult, _ := attn.forward(x.Slice(mlx.Slice(), mlx.Slice(0, 3), mlx.Slice()), short, nil, shortPos, cfg, nil)
			ragged := &batch.Batch{
				InputIDs: mlx.Zeros(mlx.DTypeInt32, 2, length), SeqOffsets: []int32{0, 0}, SeqQueryLens: []int32{3, length},
			}
			padded, _ := attn.forward(mlx.Concatenate([]*mlx.Array{x, x}, 0), ragged, nil, mlx.FromValues(ragged.SeqOffsets, 2), cfg, nil)
			checkOutput("padded row", padded.Slice(mlx.Slice(0, 1), mlx.Slice(0, 3), mlx.Slice()), shortResult)
			checkOutput("full row", padded.Slice(mlx.Slice(1, 2), mlx.Slice(), mlx.Slice()), full)

			shared := *attn
			shared.Indexer = nil
			b0, pos0 := input(0, 2)
			out, _ = shared.forward(x.Slice(mlx.Slice(), mlx.Slice(0, 2), mlx.Slice()), b0, second, pos0, cfg, nil)
			mlx.Eval(append(second.State(), out)...)
			checkpoint := second.SnapshotData(nil)
			for _, tensor := range checkpoint.Arrays {
				if tensor.NumBytes() == 0 {
					t.Fatal("shared-index layer produced an empty checkpoint tensor")
				}
			}
			restored := cache.NewKVCache()
			defer restored.Free()
			if !restored.RestoreData(checkpoint, 2) {
				t.Fatal("could not restore the shared-index layer")
			}
			got, _ := shared.forward(suffix, b, restored, pos, cfg, selections)
			checkOutput("restored shared index suffix", got, want)
			out, _ = shared.forward(suffix, b, second, pos, cfg, selections)
			checkOutput("shared index suffix", out, want)

			// At decode each row has its own history and selection. Use different
			// offsets above the Metal gather threshold for both rows.
			lengths := []int{8, 13}
			owners := make([][]cache.Cache, len(lengths))
			var next, expected []*mlx.Array
			var offsets []int32
			for row, n := range lengths {
				seq := arr(n, 4, .29+float64(row)*.08).Reshape(1, n, 4)
				fullBatch, fullPos := input(0, n)
				output, _ := attn.forward(seq, fullBatch, nil, fullPos, cfg, nil)
				expected = append(expected, output.Slice(mlx.Slice(), mlx.Slice(n-1, n), mlx.Slice()))
				next = append(next, seq.Slice(mlx.Slice(), mlx.Slice(n-1, n), mlx.Slice()))
				offsets = append(offsets, int32(n-1))

				primary, follower := cache.NewKVCache(), cache.NewKVCache()
				defer primary.Free()
				defer follower.Free()
				prev := seq.Slice(mlx.Slice(), mlx.Slice(0, n-1), mlx.Slice())
				prefill, prefillPos := input(0, n-1)
				firstOut, picks := attn.forward(prev, prefill, primary, prefillPos, cfg, nil)
				sharedOut, _ := shared.forward(prev, prefill, follower, prefillPos, cfg, picks)
				mlx.Eval(append(primary.State(), firstOut)...)
				mlx.Eval(append(follower.State(), sharedOut)...)
				owners[row] = []cache.Cache{primary, follower}
			}
			batched, err := cache.Batch(owners)
			if err != nil {
				t.Fatal(err)
			}
			decode := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 2, 1), SeqOffsets: offsets, SeqQueryLens: []int32{1, 1}}
			pos = mlx.FromValues(offsets, 2)
			decodeInput := mlx.Concatenate(next, 0)
			out, selections = attn.forward(decodeInput, decode, batched[0].(cache.Attention), pos, cfg, nil)
			if mlx.MetalIsAvailable() {
				wantIndices := [][]int32{{0, 5}, {0, 12}}
				for row, pick := range selections {
					if pick.keyIndices == nil || pick.keyIndices.Size() != cfg.IndexTopK {
						t.Fatalf("row %d did not gather %d keys", row, cfg.IndexTopK)
					}
					if got := pick.keyIndices.Ints(); !slices.Equal(got, wantIndices[row]) {
						t.Fatalf("row %d gathered keys %v, want %v", row, got, wantIndices[row])
					}
				}
			}
			want = mlx.Concatenate(expected, 0)
			checkOutput("batched decode", out, want)
			out, _ = shared.forward(decodeInput, decode, batched[1].(cache.Attention), pos, cfg, selections)
			checkOutput("shared index batched decode", out, want)
		})
	})
}

func TestGLMFlashSwiGLUClampPreservesBF16(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			gate := mlx.FromValues([]float32{12, -2, -1.5625}, 3).AsType(mlx.DTypeBFloat16)
			up := mlx.FromValues([]float32{-20, 15, 3.890625}, 3).AsType(mlx.DTypeBFloat16)
			out := swiglu(gate, up, 10)
			if got := out.DType(); got != mlx.DTypeBFloat16 {
				t.Fatalf("clamped activation has dtype %v, want BF16", got)
			}
			want := []float32{-100, -2.375, -1.0546875}
			if got := out.AsType(mlx.DTypeFloat32).Floats(); !slices.Equal(got, want) {
				t.Fatalf("clamped activation = %v, want %v", got, want)
			}
		})
	})
}

func TestGLMMixesExpertsInCheckpointOrder(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			outputs := mlx.FromValues([]float32{512, -512, 1}, 1, 3, 1).AsType(mlx.DTypeBFloat16)
			routes := mlx.FromValues([]float32{1, 1, 1}, 1, 3)
			indices := mlx.FromValues([]int32{2, 0, 1}, 1, 3)
			got := mixExperts(outputs, routes, indices, outputs.DType())
			if got.DType() != mlx.DTypeBFloat16 || got.AsType(mlx.DTypeFloat32).Float() != 0 {
				t.Fatalf("expert mixture = %v (%v), want BF16 zero", got.AsType(mlx.DTypeFloat32).Floats(), got.DType())
			}
		})
	})
}

func TestGLMSparseIndexBFloat16Rounding(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			indexer := &sparseIndexer{
				pool: 4,
				KeyNorm: &nn.LayerNorm{
					Weight: mlx.FromValues([]float32{.625, 1.6, .13, -.89, 1.32, .41, -.5, .71}, 8).AsType(mlx.DTypeBFloat16),
					Bias:   mlx.FromValues([]float32{.05, -.32, .02, .61, -.15, .37, .03, -.4}, 8).AsType(mlx.DTypeBFloat16),
					Eps:    1e-6,
				},
				PoolPosition: mlx.Zeros(mlx.DTypeBFloat16, 4, 4),
			}
			x := mlx.FromValues([]float32{.2, -.7, 1.4, -2.1, 2.3, -.3, .6, 1.1}, 1, 8).AsType(mlx.DTypeBFloat16)
			keys := mlx.FromValues([]float32{1024, 1, -8, 2, 1, 1024, 1, 3, -1024, -1024, 8, -2, 1, 1, 1, -1}, 1, 1, 4, 4).AsType(mlx.DTypeBFloat16)
			gates := mlx.FromValues([]float32{0, 0, .2, .2, 0, 0, -.7, .1, 0, 0, .6, -1.2, 0, 0, 0, 1.4}, 1, 1, 4, 4).AsType(mlx.DTypeBFloat16)

			// Independent Torch CPU values for the publisher's operation order.
			wantKey := []float32{-.0052490234375, -1.59375, .130859375, 2.296875, 1.8984375, .171875, -.0830078125, .038818359375}
			wantPooled := []float32{.5, .5, 1.390625, .16796875}
			for _, pool := range []int{1, 4} {
				indexer.pool = pool
				if got := indexer.normalizeKey(x).AsType(mlx.DTypeFloat32).Floats(); !slices.Equal(got, wantKey) {
					t.Errorf("pool %d normalized key = %v, want %v", pool, got, wantKey)
				}
			}
			if got := indexer.poolKeys(keys, gates).AsType(mlx.DTypeFloat32).Floats(); !slices.Equal(got, wantPooled) {
				t.Errorf("pooled keys = %v, want %v", got, wantPooled)
			}
		})
	})
}

func TestGLMRotaryBFloat16Rounding(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			x := mlx.FromValues([]float32{
				.43, .25, -.91, 1.42, 2, -2,
				-1.3, .52, .71, -.89, 3, -3,
				.75, -.625, 1.75, .375, 4, -4,
				-.27, 1.41, -1.32, -.83, 5, -5,
			}, 2, 1, 2, 6).AsType(mlx.DTypeBFloat16)
			offsets := mlx.FromValues([]int32{31, 143}, 2)
			// Torch CPU, with BF16 trig values and independently rounded products.
			want := []float32{
				.494140625, .0546875, -.92578125, 1.4140625, 2, -2,
				-1.375, -.28125, .72265625, -.8828125, 3, -3,
				-.58203125, -.78515625, 1.734375, .462890625, 4, -4,
				.453125, 1.359375, -1.28125, -.89453125, 5, -5,
			}
			got := rotateGLM(x, offsets, glmRotaryFrequencies(4, 8000000), 4, true, 8000000).AsType(mlx.DTypeFloat32).Floats()
			if !slices.Equal(got, want) {
				t.Fatalf("interleaved GLM RoPE = %v, want %v", got, want)
			}
		})
	})
}

func TestGLMRotaryFrequencyRounding(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const width = 64
			const evenChannel = 12
			// Captured with publisher GLM-5.3 BF16 revision abf42e6c0e53.
			// A value of one in the even channel exposes the original
			// cosine and sine directly after the BF16 rotation.
			cases := []struct {
				position int32
				channel  int
				want     float32
			}{
				{181, evenChannel + 1, .232421875},
				{495, evenChannel + 1, .0020751953125},
				{526, evenChannel, -.00537109375},
				{588, evenChannel, .011962890625},
			}
			values := make([]float32, len(cases)*width)
			positions := make([]int32, len(cases))
			for i, c := range cases {
				values[i*width+evenChannel] = 1
				positions[i] = c.position
			}
			x := mlx.FromValues(values, len(cases), 1, 1, width).AsType(mlx.DTypeBFloat16)
			offsets := mlx.FromValues(positions, len(positions))
			frequencies := glmRotaryFrequencies(width, 8000000)
			got := rotateGLM(x, offsets, frequencies, width, true, 8000000).AsType(mlx.DTypeFloat32).Floats()
			for i, c := range cases {
				if actual := got[i*width+c.channel]; actual != c.want {
					t.Errorf("position %d channel %d = %g, want %g", c.position, c.channel, actual, c.want)
				}
			}
		})
	})
}
