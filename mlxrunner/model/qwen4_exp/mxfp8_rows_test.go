package qwen4_exp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The row kernel matches the stock quantized matmul within bf16 rounding at
// every verify row count and channel grouping.
func TestMXFP8RowsMatchesQuantizedMatmul(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(7, 11))
		for _, c := range []struct{ outputs, inputs int }{
			{1030, 2048},
			{2048, 4096},
			{3, 512},
		} {
			w := randomMXFP8(random, c.outputs, c.inputs)
			for _, rows := range []int{1, 3, 5, 8} {
				values := make([]float32, rows*c.inputs)
				for i := range values {
					values[i] = float32(random.NormFloat64())
				}
				x := mlx.FromValues(values, rows, c.inputs).AsType(mlx.DTypeBFloat16)
				want := mlx.QuantizedMatmul(x, w.w, w.scales, nil, true, 32, 8, "mxfp8", nil)
				for _, g := range [][2]int{{1, 2}, {4, 2}, {2, 4}} {
					got := mxfp8Rows(x, w.w, w.scales, g[0], g[1])
					if got == nil {
						t.Fatalf("%dx%d rows %d: kernel declined a supported shape", c.outputs, c.inputs, rows)
					}
					requireBF16Close(t, fmt.Sprintf("rows %dx%d rows %d group %v", c.outputs, c.inputs, rows, g), got, want)
				}
			}
		}
	})
}

// The kernels decode the E8M0 edge scales as the stock quantized matmul does:
// the smallest (2^-127), the largest finite weights produce (2^119), and NaN.
func TestMXFP8EdgeCodesMatchQuantizedMatmul(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const outputs, inputs = 16, 512
		random := rand.New(rand.NewPCG(3, 5))
		for _, c := range []struct {
			name  string
			scale uint8
			code  func() uint8 // an E4M3 code
			nan   bool
		}{
			{"smallest scale", 0x00, func() uint8 { return uint8(random.IntN(0x7f)) | uint8(random.IntN(2))<<7 }, false},
			{"largest finite scale", 0xf6, func() uint8 { return uint8(random.IntN(0x10)) | uint8(random.IntN(2))<<7 }, false},
			{"nan scale", 0xff, func() uint8 { return uint8(random.IntN(0x7f)) }, true},
		} {
			codes := make([]uint8, outputs*inputs)
			for i := range codes {
				codes[i] = c.code()
			}
			packed := make([]uint32, outputs*inputs/4)
			for i := range packed {
				packed[i] = uint32(codes[4*i]) | uint32(codes[4*i+1])<<8 | uint32(codes[4*i+2])<<16 | uint32(codes[4*i+3])<<24
			}
			scales := make([]uint8, outputs*inputs/32)
			for i := range scales {
				scales[i] = c.scale
			}
			w := mxfp8Weight{mlx.FromValues(packed, outputs, inputs/4), mlx.FromValues(scales, outputs, inputs/32)}
			for _, rows := range []int{1, 32} {
				values := make([]float32, rows*inputs)
				for i := range values {
					values[i] = float32(random.NormFloat64())
				}
				x := mlx.FromValues(values, rows, inputs).AsType(mlx.DTypeBFloat16)
				want := stockMXFP8(x, w)
				for kernel, got := range map[string]*mlx.Array{
					"mma":  mmaMXFP8(x, w),
					"rows": mxfp8Rows(x, w.w, w.scales, 1, 2),
				} {
					label := fmt.Sprintf("%s %s rows %d", c.name, kernel, rows)
					if got == nil {
						if kernel == "rows" && rows > 8 {
							continue
						}
						t.Fatalf("%s: kernel declined", label)
					}
					if !c.nan {
						requireBF16Close(t, label, got, want)
						continue
					}
					g := got.AsType(mlx.DTypeFloat32)
					mlx.Eval(g)
					for i, v := range g.Floats() {
						if !math.IsNaN(float64(v)) {
							t.Fatalf("%s: output %d = %v, want NaN", label, i, v)
						}
					}
				}
			}
		}
	})
}

// TestMXFP8MultiRowsMatchesQuantizedMatmul checks the multi-output rows kernel
// against the stock quantized matmul at the model's real projection shapes
// and every verify row count: the attention layer's query, key, value and
// indexer projections in four separate buffers, the GDN layer's qkv and z
// projections with the beta/alpha pair merged into one buffer, and the
// short lists the slot table's zero entries cover.
func TestMXFP8MultiRowsMatchesQuantizedMatmul(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(7, 11))
		const hidden = 2048
		for _, c := range []struct {
			name         string
			outs         []int
			mergeLastTwo bool
		}{
			{"attention", []int{16 * 256 * 2, 2 * 256, 2 * 256, 5 * 128}, false},
			{"gdn", []int{2*16*128 + 32*128, 32 * 128, 32, 32}, true},
			{"pair", []int{512, 512}, false},
			{"single", []int{1030}, false},
		} {
			ws := make([]mxfp8Weight, len(c.outs))
			for i, out := range c.outs {
				ws[i] = randomMXFP8(random, out, hidden)
			}
			for _, rows := range []int{1, 3, 4, 5, 8} {
				values := make([]float32, rows*hidden)
				for i := range values {
					values[i] = float32(random.NormFloat64())
				}
				x := mlx.FromValues(values, rows, hidden).AsType(mlx.DTypeBFloat16)
				slots := make([]mxfp8RowsSlot, len(ws))
				wants := make([]*mlx.Array, len(ws))
				for i, w := range ws {
					wants[i] = mlx.QuantizedMatmul(x, w.w, w.scales, nil, true, 32, 8, "mxfp8", nil)
					slots[i] = mxfp8RowsSlot{Weight: w.w, Scales: w.scales, Out: i}
				}
				if c.mergeLastTwo {
					slots[len(slots)-1].Out = slots[len(slots)-2].Out
					slots[len(slots)-1].Column = c.outs[len(c.outs)-2]
					wants[len(wants)-2] = mlx.Concatenate([]*mlx.Array{wants[len(wants)-2], wants[len(wants)-1]}, -1)
					wants = wants[:len(wants)-1]
				}
				outs := mxfp8MultiRows(x, slots, mxfp8RowsChannels, mxfp8RowsSimdgroups)
				if outs == nil {
					t.Fatalf("%s rows %d: kernel declined a supported shape", c.name, rows)
				}
				if len(outs) != len(wants) {
					t.Fatalf("%s rows %d: %d buffers, want %d", c.name, rows, len(outs), len(wants))
				}
				for i := range wants {
					requireBF16Match(t, fmt.Sprintf("%s rows %d buffer %d", c.name, rows, i), outs[i], wants[i])
				}
			}
		}
		// A single-weight launch runs the one-weight kernel's exact arithmetic.
		w := randomMXFP8(random, 1030, hidden)
		values := make([]float32, 4*hidden)
		for i := range values {
			values[i] = float32(random.NormFloat64())
		}
		x := mlx.FromValues(values, 4, hidden).AsType(mlx.DTypeBFloat16)
		outs := mxfp8MultiRows(x, []mxfp8RowsSlot{{Weight: w.w, Scales: w.scales, Out: 0}}, mxfp8RowsChannels, mxfp8RowsSimdgroups)
		want := mxfp8Rows(x, w.w, w.scales, mxfp8RowsChannels, mxfp8RowsSimdgroups)
		if outs == nil || want == nil {
			t.Fatal("kernel declined a supported shape")
		}
		if f := requireBF16Match(t, "single weight exact", outs[0], want); f != 1 {
			t.Fatalf("single-weight launch not bit-identical to the rows kernel: %f", f)
		}
	})
}

// TestMultiOutputProjectionsMatchStock checks the attention and GDN projection
// wrappers against the stock per-weight path at the model's dimensions, and
// their per-weight fallback when a projection's weight is neither MXFP8 nor
// unquantized BF16, as a biased linear is not.
func TestMultiOutputProjectionsMatchStock(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(17, 5))
		const hidden = 2048
		qw := randomMXFP8(random, 16*256*2, hidden)
		kw := randomMXFP8(random, 2*256, hidden)
		vw := randomMXFP8(random, 2*256, hidden)
		iw := randomMXFP8(random, 5*128, hidden)
		qkvw := randomMXFP8(random, 2*16*128+32*128, hidden)
		zw := randomMXFP8(random, 32*128, hidden)
		bw := randomMXFP8(random, 32, hidden)
		aw := randomMXFP8(random, 32, hidden)
		attention := &fullAttention{
			QProj:   qw.linear(),
			KProj:   kw.linear(),
			VProj:   vw.linear(),
			Indexer: &attentionIndexer{QKProj: iw.linear()},
		}
		gdn := &linearAttention{
			QKV: qkvw.linear(),
			Z:   zw.linear(),
			B:   bw.linear(),
			A:   aw.linear(),
		}
		biasedValues := make([]float32, 5*128*hidden)
		for i := range biasedValues {
			biasedValues[i] = float32(random.NormFloat64()) * 0.02
		}
		biased := func(outputs int) *nn.Linear {
			weight := mlx.FromValues(biasedValues[:outputs*hidden], outputs, hidden).AsType(mlx.DTypeBFloat16)
			bias := make([]float32, outputs)
			for i := range bias {
				bias[i] = float32(random.NormFloat64()) * 0.1
			}
			return nn.NewLinear(weight, mlx.FromValues(bias, outputs).AsType(mlx.DTypeBFloat16))
		}
		biasedIndexer, biasedA := biased(5*128), biased(32)
		for _, rows := range []int{1, 3, 4, 5, 8} {
			values := make([]float32, rows*hidden)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			x := mlx.FromValues(values, 1, rows, hidden).AsType(mlx.DTypeBFloat16)
			qg, k, v, index := attention.project(x)
			requireBF16Match(t, fmt.Sprintf("attention q rows %d", rows), qg, stockMXFP8(x, qw))
			requireBF16Match(t, fmt.Sprintf("attention k rows %d", rows), k, stockMXFP8(x, kw))
			requireBF16Match(t, fmt.Sprintf("attention v rows %d", rows), v, stockMXFP8(x, vw))
			requireBF16Match(t, fmt.Sprintf("attention index rows %d", rows), index, stockMXFP8(x, iw))

			qkv, z, ba := gdn.project(x)
			requireBF16Match(t, fmt.Sprintf("gdn qkv rows %d", rows), qkv, stockMXFP8(x, qkvw))
			requireBF16Match(t, fmt.Sprintf("gdn z rows %d", rows), z, stockMXFP8(x, zw))
			wantBA := mlx.Concatenate([]*mlx.Array{stockMXFP8(x, bw), stockMXFP8(x, aw)}, -1)
			requireBF16Match(t, fmt.Sprintf("gdn ba rows %d", rows), ba, wantBA)
			if got := ba.Dims(); len(got) != 3 || got[2] != 64 {
				t.Fatalf("gdn ba rows %d: shape %v, want [1 %d 64]", rows, got, rows)
			}

			// A weight the kernels cannot take sends the whole layer back to
			// the per-weight path.
			attention.Indexer.QKProj = biasedIndexer
			_, _, _, index = attention.project(x)
			requireBF16Match(t, fmt.Sprintf("attention biased index rows %d", rows), index, biasedIndexer.Forward(x))
			attention.Indexer.QKProj = iw.linear()

			gdn.A = biasedA
			_, _, ba = gdn.project(x)
			wantBiasedBA := mlx.Concatenate([]*mlx.Array{stockMXFP8(x, bw), biasedA.Forward(x)}, -1)
			requireBF16Match(t, fmt.Sprintf("gdn biased ba rows %d", rows), ba, wantBiasedBA)
			gdn.A = aw.linear()
		}
	})
}

// TestMultiRowsLaunchesSurviveScopes reproduces the runner's call shape: each
// forward's graph is built inside a function scope, and the BF16 slots' dummy
// scales must not die with the scope that first created it. A scope-freed
// array fails the launch's input vector and disables the kernel for the rest
// of the process, so the launch after the first scope is the one that counts.
func TestMultiRowsLaunchesSurviveScopes(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(29, 4))
		const hidden = 2048
		plain := func(outputs int) *nn.Linear { return nn.NewLinear(randomBF16(random, -6, outputs, hidden), nil) }
		attention := &fullAttention{
			QProj:   plain(16 * 256 * 2),
			KProj:   plain(2 * 256),
			VProj:   plain(2 * 256),
			Indexer: &attentionIndexer{QKProj: plain(5 * 128)},
		}
		qkvw := randomMXFP8(random, 2*16*128+32*128, hidden)
		zw := randomMXFP8(random, 32*128, hidden)
		gdn := &linearAttention{
			QKV: qkvw.linear(),
			Z:   zw.linear(),
			B:   plain(32),
			A:   plain(32),
		}
		for _, rows := range []int{2, 3, 4, 5, 6, 7, 8} {
			values := make([]float32, rows*hidden)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			for attempt := range 2 {
				mlx.Scoped(func() {
					x := mlx.FromValues(values, 1, rows, hidden).AsType(mlx.DTypeBFloat16)
					qg, k, v, index := attention.project(x)
					if qg == nil || k == nil || v == nil || index == nil {
						t.Fatalf("rows %d attempt %d: attention launch declined", rows, attempt)
					}
					qkv, z, ba := gdn.project(x)
					if qkv == nil || z == nil || ba == nil {
						t.Fatalf("rows %d attempt %d: GDN launch declined", rows, attempt)
					}
				})
			}
			// The fused path must still run after the scopes: a failed launch
			// disables the kernel for the process, and every wrapper silently
			// falls back, so only a direct launch tells.
			x := mlx.FromValues(values, 1, rows, hidden).AsType(mlx.DTypeBFloat16)
			pointers := []*mxfp8RowsSlot{
				rowsSlot(attention.QProj, 0, 0), rowsSlot(attention.KProj, 1, 0),
				rowsSlot(attention.VProj, 2, 0), rowsSlot(attention.Indexer.QKProj, 3, 0),
			}
			slots := make([]mxfp8RowsSlot, len(pointers))
			for i, s := range pointers {
				if s == nil {
					t.Fatalf("rows %d: layer not eligible for the rows launch", rows)
				}
				slots[i] = *s
			}
			if outs := mxfp8MultiProject(x, slots); outs == nil {
				t.Fatalf("rows %d: the rows launch declined after scoped launches", rows)
			}
		}
	})
}

// TestPackageLayoutProjectionsMatchStock runs the projection wrappers over
// layers built exactly as model.NewLinearFactory builds them for the package's
// mixed layout: q, k, v, the indexer, b, a and the shared expert gate left
// unquantized, qkv, z and the shared expert quantized. The rows launch must
// take the factory's weights and match the stock per-weight path.
func TestPackageLayoutProjectionsMatchStock(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(23, 9))
		const hidden = 2048
		plain := func(outputs int) *mlx.Array { return randomBF16(random, -6, outputs, hidden) }
		tensors := map[string]*mlx.Array{}
		qkvw := randomMXFP8(random, 2*16*128+32*128, hidden)
		zw := randomMXFP8(random, 32*128, hidden)
		for name, w := range map[string]mxfp8Weight{
			"qkv": qkvw,
			"z":   zw,
		} {
			tensors[name+".weight"] = w.w
			tensors[name+".weight_scale"] = w.scales
		}
		for name, outputs := range map[string]int{
			"q":     16 * 256 * 2,
			"k":     2 * 256,
			"v":     2 * 256,
			"index": 5 * 128,
			"b":     32,
			"a":     32,
		} {
			tensors[name+".weight"] = plain(outputs)
		}
		linears := model.NewLinearFactory(tensors, 32, 8, "mxfp8", nil)
		attention := &fullAttention{
			QProj:   linears.Make("q"),
			KProj:   linears.Make("k"),
			VProj:   linears.Make("v"),
			Indexer: &attentionIndexer{QKProj: linears.Make("index")},
		}
		gdn := &linearAttention{
			QKV: linears.Make("qkv"),
			Z:   linears.Make("z"),
			B:   linears.Make("b"),
			A:   linears.Make("a"),
		}
		for _, rows := range []int{1, 3, 4, 5, 8} {
			values := make([]float32, rows*hidden)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			x := mlx.FromValues(values, 1, rows, hidden).AsType(mlx.DTypeBFloat16)
			// The factory's layers must be eligible and the launch must take
			// them: the model's q/k/v/indexer and b/a are unquantized.
			pointers := []*mxfp8RowsSlot{
				rowsSlot(attention.QProj, 0, 0), rowsSlot(attention.KProj, 1, 0),
				rowsSlot(attention.VProj, 2, 0), rowsSlot(attention.Indexer.QKProj, 3, 0),
			}
			slots := make([]mxfp8RowsSlot, len(pointers))
			for i, s := range pointers {
				if s == nil {
					t.Fatal("factory-built attention layer not eligible for the rows launch")
				}
				slots[i] = *s
			}
			if outs := mxfp8MultiProject(x, slots); outs == nil {
				t.Fatalf("rows %d: launch declined the factory-built attention weights", rows)
			}

			qg, k, v, index := attention.project(x)
			requireBF16Match(t, fmt.Sprintf("package attention q rows %d", rows), qg, attention.QProj.Forward(x))
			requireBF16Match(t, fmt.Sprintf("package attention k rows %d", rows), k, attention.KProj.Forward(x))
			requireBF16Match(t, fmt.Sprintf("package attention v rows %d", rows), v, attention.VProj.Forward(x))
			requireBF16Match(t, fmt.Sprintf("package attention index rows %d", rows), index, attention.Indexer.QKProj.Forward(x))

			qkv, z, ba := gdn.project(x)
			requireBF16Match(t, fmt.Sprintf("package gdn qkv rows %d", rows), qkv, stockMXFP8(x, qkvw))
			requireBF16Match(t, fmt.Sprintf("package gdn z rows %d", rows), z, stockMXFP8(x, zw))
			wantBA := mlx.Concatenate([]*mlx.Array{gdn.B.Forward(x), gdn.A.Forward(x)}, -1)
			requireBF16Match(t, fmt.Sprintf("package gdn ba rows %d", rows), ba, wantBA)
			if got := ba.Dims(); len(got) != 3 || got[2] != 64 {
				t.Fatalf("package gdn ba rows %d: shape %v, want [1 %d 64]", rows, got, rows)
			}
		}
	})
}

// BenchmarkMXFP8Rows times one verify-size projection per launch in chains of
// distinct weights, stock against the row kernel, on the target's big shapes.
func BenchmarkMXFP8Rows(b *testing.B) {
	shapes := []struct {
		name            string
		outputs, inputs int
	}{
		{"q16384x2048", 16384, 2048},
		{"qkv8448x2048", 8448, 2048},
		{"z4096x2048", 4096, 2048},
		{"out2048x4096", 2048, 4096},
	}
	const chain = 16
	for _, s := range shapes {
		var ws []mxfp8Weight
		xs := map[int]*mlx.Array{}
		if err := mlxtest.Worker(b).Do(b.Context(), func() error {
			random := rand.New(rand.NewPCG(uint64(s.outputs), uint64(s.inputs)))
			for range chain {
				ws = append(ws, randomMXFP8(random, s.outputs, s.inputs))
			}
			for _, rows := range []int{1, 3, 4, 5, 8} {
				values := make([]float32, rows*s.inputs)
				for i := range values {
					values[i] = float32(random.NormFloat64())
				}
				xs[rows] = mlx.FromValues(values, rows, s.inputs).AsType(mlx.DTypeBFloat16)
				mlx.Eval(xs[rows])
			}
			return nil
		}); err != nil {
			b.Fatal(err)
		}
		for _, impl := range []struct {
			name string
			mm   func(*mlx.Array, mxfp8Weight) *mlx.Array
		}{
			{"stock", stockMXFP8},
			{"rows4x2", func(x *mlx.Array, w mxfp8Weight) *mlx.Array { return mxfp8Rows(x, w.w, w.scales, 4, 2) }},
			{"rows2x4", func(x *mlx.Array, w mxfp8Weight) *mlx.Array { return mxfp8Rows(x, w.w, w.scales, 2, 4) }},
			{"rows1x4", func(x *mlx.Array, w mxfp8Weight) *mlx.Array { return mxfp8Rows(x, w.w, w.scales, 1, 4) }},
		} {
			for _, rows := range []int{1, 3, 4, 5, 8} {
				b.Run(fmt.Sprintf("%s/%drows/%s", s.name, rows, impl.name), func(b *testing.B) {
					if err := mlxtest.Worker(b).Do(b.Context(), func() error {
						for b.Loop() {
							mlx.Scoped(func() {
								outs := make([]*mlx.Array, chain)
								for i := range chain {
									outs[i] = impl.mm(xs[rows], ws[i])
								}
								mlx.Eval(outs...)
							})
						}
						return nil
					}); err != nil {
						b.Fatal(err)
					}
					us := float64(b.Elapsed().Microseconds()) / float64(b.N) / chain
					bytes := float64(s.outputs * s.inputs * 33 / 32)
					b.ReportMetric(us, "us/proj")
					b.ReportMetric(bytes/us/1e3, "GB/s")
				})
			}
		}
	}
}

// TestMXFP8RowsDeclinesToStock checks the row kernel's width predicate: an
// inputs axis the launch cannot stream must make it decline, and the
// production entry must keep the stock matmul, byte for byte.
func TestMXFP8RowsDeclinesToStock(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(41, 3))
		// 1280-wide inputs quantize legally in 32-byte groups but do not
		// divide the row kernel's 512-byte stream.
		w := randomMXFP8(random, 1024, 1280)
		values := make([]float32, 2*1280)
		for i := range values {
			values[i] = float32(random.NormFloat64())
		}
		x := mlx.FromValues(values, 2, 1280).AsType(mlx.DTypeBFloat16)
		if got := mxfp8Rows(x, w.w, w.scales, mxfp8RowsChannels, mxfp8RowsSimdgroups); got != nil {
			t.Fatal("row kernel took a width that is not a multiple of 512")
		}
		if f := requireBF16Match(t, "declined projection", mxfp8Project(w.linear(), x), stockMXFP8(x, w)); f != 1 {
			t.Fatalf("mxfp8Project did not keep the stock matmul: %.1f%% bit-identical", 100*f)
		}
	})
}
