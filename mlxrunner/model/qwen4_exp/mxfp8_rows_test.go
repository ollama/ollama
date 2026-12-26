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

// A contiguous BF16 slice may start two bytes into a buffer. MLX's qmv_wide
// can misread that offset too, so use an aligned copy for the reference.
func TestMXFP8OffsetInput(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const inputs, outputs = 512, 16
		random := rand.New(rand.NewPCG(27, 12))
		w := randomMXFP8(random, outputs, inputs)
		gate := randomMXFP8(random, 1, inputs)
		for _, rows := range []int{1, 2} {
			values := combinePattern(1+rows*inputs, 37, 0.05)
			view := mlx.FromValues(values, len(values)).AsType(mlx.DTypeBFloat16).Slice(mlx.Slice(1, mlx.End)).Reshape(rows, inputs)
			plain := mlx.FromValues(values[1:], rows, inputs).AsType(mlx.DTypeBFloat16)
			label := fmt.Sprintf("%d rows", rows)
			requireBF16Identical(t, label+" input", view, plain)
			want := stockMXFP8(plain, w)
			requireBF16Identical(t, label+" project", mxfp8Project(w.linear(), view), want)
			requireBF16Identical(t, label+" direct", mxfp8Rows(view, w.w, w.scales, 2, 4), want)
			raw, _ := mxfp8ProjectSiLU(w.linear(), view, 4, outputs)
			requireBF16Identical(t, label+" down", raw, want)
			outs := mxfp8MultiRows(view, []mxfp8RowsSlot{{Weight: w.w, Scales: w.scales}}, 2, 4)
			if len(outs) != 1 {
				t.Fatalf("%s multi declined", label)
			}
			requireBF16Identical(t, label+" multi", outs[0], want)
			mid, logit := mxfp8SharedExpert(view, w.linear(), w.linear(), gate.linear())
			requireBF16Identical(t, label+" shared", mid, mlx.SwiGLU(want, want))
			requireBF16Identical(t, label+" gate", logit, stockMXFP8(plain, gate))
		}
	})
}

// The row kernel matches stock BF16 results across supported layouts.
// Matrix shapes must decline even when the row kernel could read them.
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
			for _, rows := range []int{1, 2, 3, 4, 5, 8} {
				values := make([]float32, rows*c.inputs)
				for i := range values {
					values[i] = float32(random.NormFloat64())
				}
				x := mlx.FromValues(values, rows, c.inputs).AsType(mlx.DTypeBFloat16)
				want := mlx.QuantizedMatmul(x, w.w, w.scales, nil, true, 32, 8, "mxfp8", nil)
				for _, g := range [][2]int{{1, 2}, {4, 2}, {1, 4}, {2, 4}} {
					got := mxfp8Rows(x, w.w, w.scales, g[0], g[1])
					if rows == 8 && c.outputs == 2048 {
						if got != nil {
							t.Fatal("row kernel took a matrix route")
						}
						continue
					}
					if got == nil {
						t.Fatalf("%dx%d rows %d: kernel declined a supported shape", c.outputs, c.inputs, rows)
					}
					requireBF16Identical(t, fmt.Sprintf("rows %dx%d rows %d group %v", c.outputs, c.inputs, rows, g), got, want)
				}
			}
		}
	})
}

func TestMXFP8BlockCancellation(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const rows, inputs, outputs = 2, 1024, 1024
		values := make([]float32, rows*inputs)
		for r := range rows {
			for j := range 4 {
				values[r*inputs+j] = 1
				values[r*inputs+4+j] = -1
				values[r*inputs+28+j] = -1
			}
		}
		x := mlx.FromValues(values, rows, inputs).AsType(mlx.DTypeBFloat16)
		// Four +448 and four -448 products cancel before scaling by 2^127.
		// Alternate adjacent dots with dots at opposite ends of the block.
		codes := make([]uint32, outputs*inputs/4)
		scales := make([]uint8, outputs*inputs/32)
		for i := range outputs {
			codes[i*inputs/4] = 0x7e7e7e7e
			codes[i*inputs/4+1+6*(i%2)] = 0x7e7e7e7e
			scales[i*inputs/32] = 254
		}
		w := mxfp8Weight{mlx.FromValues(codes, outputs, inputs/4), mlx.FromValues(scales, outputs, inputs/32)}
		first := mxfp8Weight{w.w.Slice(mlx.Slice(0), mlx.Slice()), w.scales.Slice(mlx.Slice(0), mlx.Slice())}
		single := mxfp8Rows(x, w.w, w.scales, mxfp8RowsChannels, mxfp8RowsSimdgroups)
		multi := mxfp8MultiRows(x, []mxfp8RowsSlot{{Weight: w.w, Scales: w.scales}}, mxfp8RowsChannels, mxfp8RowsSimdgroups)
		mid, logit := mxfp8SharedExpert(x, w.linear(), w.linear(), first.linear())
		if single == nil || multi == nil || mid == nil || logit == nil {
			t.Fatal("a row kernel declined the cancellation fixture")
		}
		want := stockMXFP8(x, w)
		wantMid := mlx.SwiGLU(want, want)
		for _, c := range []struct {
			name      string
			got, want *mlx.Array
		}{
			{"rows", single, want},
			{"project", mxfp8Project(w.linear(), x), want},
			{"multi", multi[0], want},
			{"shared SwiGLU", mid, wantMid},
			{"shared gate", logit, stockMXFP8(x, first)},
		} {
			gv, wv := bf16Floats(t, c.name, c.got, c.want)
			for i := range wv {
				if wv[i] != 0 || gv[i] != wv[i] {
					t.Errorf("%s[%d] = %v, stock = %v, want 0", c.name, i, gv[i], wv[i])
					break
				}
			}
		}
	})
}

// Imported weights can contain NaNs. Isolate every code in each byte of
// a packed word, with the other bytes zero, to catch cross-lane carries.
func TestMXFP8ImportedCodes(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const inputs, outputs = 512, 2048
		codes := make([]uint32, outputs*inputs/4)
		scales := make([]uint8, outputs*inputs/32)
		for i := range outputs {
			lane := i / 256
			codes[i*inputs/4+lane/4] = uint32(i%256) << (8 * (lane % 4))
			scales[i*inputs/32] = 127
		}
		w := mxfp8Weight{mlx.FromValues(codes, outputs, inputs/4), mlx.FromValues(scales, outputs, inputs/32)}
		for _, rows := range []int{1, 2} {
			x := mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, rows, inputs), 1)
			want := stockMXFP8(x, w)
			label := fmt.Sprintf("%d rows", rows)
			stock := requireScaleResult(t, label+" project", mxfp8Project(w.linear(), x), want)
			if stock[0x7e] != 448 || !math.IsNaN(float64(stock[0x7f])) || !math.IsNaN(float64(stock[0xff])) {
				t.Fatalf("%s: stock codes 0x7e, 0x7f, 0xff gave %v, %v, %v", label, stock[0x7e], stock[0x7f], stock[0xff])
			}
			requireScaleResult(t, label+" direct", mxfp8Rows(x, w.w, w.scales, 1, 2), want)
			raw, _ := mxfp8ProjectSiLU(w.linear(), x, 4, outputs)
			requireScaleResult(t, label+" packed", raw, want)
		}
	})
}

// Every E8M0 scale times every E4M3 code against its exact value: each
// output repeats one pair across the inputs, and rows of 2^-120, 1 and 2^100
// make its sums exact from the smallest scales to the largest, where only
// the 2^-120 row's are finite. Neighboring outputs take neighboring scales,
// so a tile's lanes apply different powers of two. For finite codes, scale
// 0 (2^-127) gives zero as it does in MLX's kernels. Skip underflows whose
// result depends on the order of the sums.
func TestMXFP8DecodesEveryCode(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const inputs, outputs = 512, 256 * 256
		exps := []int{-120, 0, 100}
		codes := make([]float64, 256)
		for c := range codes {
			v := float64(c&7) / 8
			if e := c >> 3 & 15; e > 0 {
				v = math.Ldexp(1+v, e-7)
			} else {
				v = math.Ldexp(v, -6)
			}
			if c&0x80 != 0 {
				v = -v
			}
			codes[c] = v
		}
		packed := make([]uint32, outputs*inputs/4)
		scales := make([]uint8, outputs*inputs/32)
		for o := range outputs {
			for i := range inputs / 4 {
				packed[o*inputs/4+i] = uint32(o/256) * 0x01010101
			}
			for i := range inputs / 32 {
				scales[o*inputs/32+i] = uint8(o % 256)
			}
		}
		w := mxfp8Weight{mlx.FromValues(packed, outputs, inputs/4), mlx.FromValues(scales, outputs, inputs/32)}
		for _, rows := range []int{1, 3, 32} {
			xs := make([]float32, rows*inputs)
			for i := range xs {
				xs[i] = float32(math.Ldexp(1, exps[i/inputs%3]))
			}
			x := mlx.FromValues(xs, rows, inputs).AsType(mlx.DTypeBFloat16)
			if rows == 32 {
				requireBF16Identical(t, "matrix fallback", mxfp8Project(w.linear(), x), stockMXFP8(x, w))
				continue
			}
			got := mxfp8Rows(x, w.w, w.scales, 1, 2)
			if got == nil {
				t.Fatalf("rows %d: kernel declined", rows)
			}
			got = got.AsType(mlx.DTypeFloat32)
			mlx.Eval(got)
			for i, g := range got.Floats() {
				s, c, e := i%256, i%outputs/256, exps[i/outputs%3]
				v := codes[c]
				var want float64
				switch {
				case s == 0xff || c&0x7f == 0x7f:
					want = math.NaN()
				case s == 0:
				case v != 0 && (math.Abs(math.Ldexp(v, e)) < 0x1p-126 || math.Abs(math.Ldexp(v, s-127+e)) < 0x1p-126):
					continue
				default:
					want = float64(float32(math.Ldexp(inputs*v, s-127+e)))
				}
				if float64(g) != want && !(math.IsNaN(float64(g)) && math.IsNaN(want)) {
					t.Fatalf("rows %d: scale %#02x code %#02x activation 2^%d = %v, want %v", rows, s, c, e, g, want)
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
				if rows == 8 && c.outs[0] == 8192 {
					if outs != nil {
						t.Fatalf("%s: multi launch accepted a matrix route", c.name)
					}
					continue
				}
				if outs == nil {
					t.Fatalf("%s rows %d: kernel declined a supported shape", c.name, rows)
				}
				if len(outs) != len(wants) {
					t.Fatalf("%s rows %d: %d buffers, want %d", c.name, rows, len(outs), len(wants))
				}
				for i := range wants {
					requireBF16Identical(t, fmt.Sprintf("%s rows %d buffer %d", c.name, rows, i), outs[i], wants[i])
				}
			}
		}
	})
}

// Compare the attention and GDN wrappers with ordinary linear layers,
// including a biased projection that must fall back.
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
		// Both one-row launches must succeed inside each forward scope.
		for attempt := range 2 {
			mlx.Scoped(func() {
				x := randomBF16(random, -2, 1, 1, hidden)
				attn := projectMulti(x, [4]*mxfp8RowsSlot{
					rowsSlot(attention.QProj, 0, 0), rowsSlot(attention.KProj, 1, 0),
					rowsSlot(attention.VProj, 2, 0), rowsSlot(attention.Indexer.QKProj, 3, 0),
				})
				linear := projectMulti(x, [4]*mxfp8RowsSlot{
					rowsSlot(gdn.QKV, 0, 0), rowsSlot(gdn.Z, 1, 0),
					rowsSlot(gdn.B, 2, 0), rowsSlot(gdn.A, 2, 32),
				})
				if len(attn) != 4 || len(linear) != 3 {
					t.Fatalf("scope %d returned %d attention and %d GDN outputs", attempt, len(attn), len(linear))
				}
				for i, w := range []mxfp8Weight{qw, kw, vw, iw} {
					requireBF16Identical(t, "attention", attn[i], stockMXFP8(x, w))
				}
				requireBF16Identical(t, "QKV", linear[0], stockMXFP8(x, qkvw))
				requireBF16Identical(t, "Z", linear[1], stockMXFP8(x, zw))
				requireBF16Identical(t, "BA", linear[2], mlx.Concatenate([]*mlx.Array{stockMXFP8(x, bw), stockMXFP8(x, aw)}, -1))
			})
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
			requireBF16Close(t, fmt.Sprintf("attention q rows %d", rows), qg, stockMXFP8(x, qw))
			requireBF16Close(t, fmt.Sprintf("attention k rows %d", rows), k, stockMXFP8(x, kw))
			requireBF16Close(t, fmt.Sprintf("attention v rows %d", rows), v, stockMXFP8(x, vw))
			requireBF16Close(t, fmt.Sprintf("attention index rows %d", rows), index, stockMXFP8(x, iw))

			qkv, z, ba := gdn.project(x)
			requireBF16Close(t, fmt.Sprintf("gdn qkv rows %d", rows), qkv, stockMXFP8(x, qkvw))
			requireBF16Close(t, fmt.Sprintf("gdn z rows %d", rows), z, stockMXFP8(x, zw))
			wantBA := mlx.Concatenate([]*mlx.Array{stockMXFP8(x, bw), stockMXFP8(x, aw)}, -1)
			requireBF16Close(t, fmt.Sprintf("gdn ba rows %d", rows), ba, wantBA)
			if got := ba.Dims(); len(got) != 3 || got[2] != 64 {
				t.Fatalf("gdn ba rows %d: shape %v, want [1 %d 64]", rows, got, rows)
			}

			// A weight the kernels cannot take sends the whole layer back to
			// the per-weight path.
			attention.Indexer.QKProj = biasedIndexer
			_, _, _, index = attention.project(x)
			requireBF16Close(t, fmt.Sprintf("attention biased index rows %d", rows), index, biasedIndexer.Forward(x))
			attention.Indexer.QKProj = iw.linear()

			gdn.A = biasedA
			_, _, ba = gdn.project(x)
			wantBiasedBA := mlx.Concatenate([]*mlx.Array{stockMXFP8(x, bw), biasedA.Forward(x)}, -1)
			requireBF16Close(t, fmt.Sprintf("gdn biased ba rows %d", rows), ba, wantBiasedBA)
			gdn.A = aw.linear()
		}
	})
}

// The published model uses plain BF16 for attention and the GDN beta
// and alpha weights. A one-row MXFP8 reduction changes the sum of plain
// products near cancellation. Preserve each original linear in that case.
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
		for _, item := range []struct {
			name    string
			outputs int
		}{
			{"q", 8192}, {"k", 512}, {"v", 512}, {"index", 640}, {"b", 32}, {"a", 32},
		} {
			tensors[item.name+".weight"] = plain(item.outputs)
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
			qg, k, v, index := attention.project(x)
			requireBF16Identical(t, fmt.Sprintf("package attention q rows %d", rows), qg, attention.QProj.Forward(x))
			requireBF16Identical(t, fmt.Sprintf("package attention k rows %d", rows), k, attention.KProj.Forward(x))
			requireBF16Identical(t, fmt.Sprintf("package attention v rows %d", rows), v, attention.VProj.Forward(x))
			requireBF16Identical(t, fmt.Sprintf("package attention index rows %d", rows), index, attention.Indexer.QKProj.Forward(x))

			qkv, z, ba := gdn.project(x)
			requireBF16Identical(t, fmt.Sprintf("package gdn qkv rows %d", rows), qkv, stockMXFP8(x, qkvw))
			requireBF16Identical(t, fmt.Sprintf("package gdn z rows %d", rows), z, stockMXFP8(x, zw))
			wantBA := mlx.Concatenate([]*mlx.Array{gdn.B.Forward(x), gdn.A.Forward(x)}, -1)
			requireBF16Identical(t, fmt.Sprintf("package gdn ba rows %d", rows), ba, wantBA)
			if got := ba.Dims(); len(got) != 3 || got[2] != 64 {
				t.Fatalf("package gdn ba rows %d: shape %v, want [1 %d 64]", rows, got, rows)
			}
		}
	})
}

// Stock BF16 GEMV puts columns 0 and 4 on separate lanes, so the
// small term at 5 rounds away before cancellation. An eight-value
// MXFP8 sub-dot would cancel the large terms first and return one.
func TestPlainBF16ProjectionOrder(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const inputs = 2048
		row := make([]float32, inputs)
		row[0], row[4], row[5] = 0x1p26, -0x1p26, 1
		weight := mlx.FromValues(row, 1, inputs).AsType(mlx.DTypeBFloat16)
		layer := nn.NewLinear(mlx.Tile(weight, []int32{512, 1}), nil)
		x := mlx.Zeros(mlx.DTypeBFloat16, 1, 1, inputs).Add(mlx.NewScalarArray(float32(1)).AsType(mlx.DTypeBFloat16))
		attention := &fullAttention{QProj: layer, KProj: layer, VProj: layer, Indexer: &attentionIndexer{QKProj: layer}}
		q, k, v, index := attention.project(x)
		want := layer.Forward(x)
		for i, got := range []*mlx.Array{q, k, v, index} {
			stock := requireScaleResult(t, fmt.Sprintf("plain attention %d", i), got, want)
			if stock[0] != 0 {
				t.Fatalf("stock cancellation = %g, want 0", stock[0])
			}
		}
		w := randomMXFP8(rand.New(rand.NewPCG(13, 19)), 512, inputs)
		gate := nn.NewLinear(weight, nil)
		gdn := &linearAttention{QKV: w.linear(), Z: w.linear(), B: gate, A: gate}
		_, _, ba := gdn.project(x)
		wantGate := gate.Forward(x)
		requireBF16Identical(t, "plain BA", ba, mlx.Concatenate([]*mlx.Array{wantGate, wantGate}, -1))
		down := randomMXFP8(rand.New(rand.NewPCG(1, 3)), inputs, 512)
		m := &sparseMoE{
			Shared:     &denseMLP{GateProj: w.linear(), UpProj: w.linear(), DownProj: down.linear()},
			SharedGate: gate,
		}
		_, actual := m.sharedExpert(x)
		requireBF16Identical(t, "plain shared gate", actual, wantGate)
	})
}

// BenchmarkMXFP8Rows times one verify-size projection per launch in chains of
// distinct weights, stock against the row kernel, on the target's big shapes.
func BenchmarkMXFP8Rows(b *testing.B) {
	worker := mlxtest.Worker(b)
	if !mlx.MetalIsAvailable() {
		b.Skip("Metal unavailable")
	}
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
	rowCounts := []int{1, 2, 3, 4, 5}
	for _, s := range shapes {
		var ws []mxfp8Weight
		xs := map[int]*mlx.Array{}
		if err := worker.Do(b.Context(), func() error {
			random := rand.New(rand.NewPCG(uint64(s.outputs), uint64(s.inputs)))
			for range chain {
				ws = append(ws, randomMXFP8(random, s.outputs, s.inputs))
			}
			for _, rows := range rowCounts {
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
			for _, rows := range rowCounts {
				b.Run(fmt.Sprintf("%s/%drows/%s", s.name, rows, impl.name), func(b *testing.B) {
					if err := worker.Do(b.Context(), func() error {
						var err error
						run := func() {
							var outs [chain]*mlx.Array
							for i, w := range ws {
								outs[i] = impl.mm(xs[rows], w)
								if outs[i] == nil {
									err = fmt.Errorf("projection %d declined", i)
									return
								}
							}
							mlx.Eval(outs[:]...)
						}
						// Compile and verify all launches before starting the timer.
						mlx.Scoped(run)
						if err != nil {
							return err
						}
						for b.Loop() {
							mlx.Scoped(run)
							if err != nil {
								return err
							}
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
		// 1248-wide inputs quantize legally in 32-byte groups but do not
		// divide the row kernel's 256-input stride.
		w := randomMXFP8(random, 1024, 1248)
		values := make([]float32, 2*1248)
		for i := range values {
			values[i] = float32(random.NormFloat64())
		}
		x := mlx.FromValues(values, 2, 1248).AsType(mlx.DTypeBFloat16)
		if got := mxfp8Rows(x, w.w, w.scales, mxfp8RowsChannels, mxfp8RowsSimdgroups); got != nil {
			t.Fatal("row kernel took a width that is not a multiple of 256")
		}
		requireBF16Identical(t, "declined projection", mxfp8Project(w.linear(), x), stockMXFP8(x, w))
	})
}

// requireScaleResult compares the exact results of the scale-order fixtures,
// including NaNs from opposing infinities. A declined launch is a failure.
func requireScaleResult(t *mlxtest.T, name string, got, want *mlx.Array) []float32 {
	t.Helper()
	if got == nil {
		t.Fatalf("%s declined", name)
	}
	gv, wv := bf16Floats(t, name, got, want)
	for i, v := range wv {
		if math.Float32bits(gv[i]) != math.Float32bits(v) && !(math.IsNaN(float64(gv[i])) && math.IsNaN(float64(v))) {
			t.Errorf("%s[%d] = %v, stock %v", name, i, gv[i], v)
			break
		}
	}
	return wv
}

// In qmv_fast, eight codes share one scaled dot. Opposing groups of eight
// overflow separately, while four positives and four negatives cancel first.
func TestMXFP8SingleRowScale(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		for _, shape := range []struct{ inputs, outputs int }{{256, 1}, {512, 32}} {
			inputs, outputs := shape.inputs, shape.outputs
			x := mlx.Zeros(mlx.DTypeBFloat16, 1, inputs).Add(mlx.NewScalarArray(float32(1)).AsType(mlx.DTypeBFloat16))
			w := extremeMXFP8(inputs, outputs)
			want := stockMXFP8(x, w)
			raw, silu := mxfp8ProjectSiLU(w.linear(), x, 4, outputs)
			stock := requireScaleResult(t, "project", mxfp8Project(w.linear(), x), want)
			for i, v := range stock {
				if i%2 == 0 && !math.IsNaN(float64(v)) || i%2 != 0 && v != 0 {
					t.Fatalf("K=%d: stock[%d] = %v, expected alternating NaN and zero", inputs, i, v)
				}
			}
			requireScaleResult(t, "raw", raw, want)
			requireScaleResult(t, "SiLU", silu, hyperConnectionSiLU(want, mlx.NewScalarArray(float32(4)).AsType(mlx.DTypeBFloat16)))
			if inputs == 256 {
				continue
			}
			requireScaleResult(t, "rows", mxfp8Rows(x, w.w, w.scales, mxfp8RowsChannels, mxfp8RowsSimdgroups), want)
			var slots [4]*mxfp8RowsSlot
			for i := range slots {
				slots[i] = rowsSlot(w.linear(), i, 0)
			}
			multi := projectMulti(x, slots)
			if len(multi) != 4 {
				t.Fatal("one-row multi projection declined")
			}
			for i, out := range multi {
				requireScaleResult(t, fmt.Sprintf("multi %d", i), out, want)
			}
			gate := extremeMXFP8(inputs, 1)
			mid, logit := mxfp8SharedExpert(x, w.linear(), w.linear(), gate.linear())
			requireScaleResult(t, "shared SwiGLU", mid, mlx.SwiGLU(want, want))
			requireScaleResult(t, "shared gate", logit, stockMXFP8(x, gate))
			normed := x.Slice(mlx.Slice(), mlx.Slice(0, outputs))
			mix := hcMix(normed, mxfp8Project(w.linear(), x), 4, 8)
			count := mlx.NewScalarArray(float32(4)).AsType(mlx.DTypeBFloat16)
			ref := hyperConnectionMix(normed.Reshape(1, 1, 4, 8), want.Reshape(1, 1, 4, 8), count)
			requireScaleResult(t, "up mix", mix, ref)
		}
	})
}

// Alternate eight and four products of each sign at the largest finite scale.
func extremeMXFP8(inputs, outputs int) mxfp8Weight {
	codes := make([]uint32, outputs*inputs/4)
	scales := make([]uint8, outputs*inputs/32)
	for i := range outputs {
		offset := i * inputs / 4
		words := 2 - i%2
		for j := range words {
			codes[offset+j] = 0x7e7e7e7e
			codes[offset+j+words] = 0xfefefefe
		}
		scales[i*inputs/32] = 254
	}
	return mxfp8Weight{mlx.FromValues(codes, outputs, inputs/4), mlx.FromValues(scales, outputs, inputs/32)}
}

// With six rows Metal v3 on a Max selects qmv_mma. Metal v4 can still
// select qmv_wide here, then switch to a pre-scaled split-K at eight rows.
func TestMXFP8MatrixScale(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const inputs, outputs = 512, 8192
		codes := make([]uint32, outputs*inputs/4)
		scales := make([]uint8, outputs*inputs/32)
		// The smallest normal E4M3 code times 2^-126 flushes before the
		// activation can bring it back into range on a pre-scaled route.
		codes[0], scales[0] = 0x08, 1
		tiny := mxfp8Weight{mlx.FromValues(codes, outputs, inputs/4), mlx.FromValues(scales, outputs, inputs/32)}
		cancel := extremeMXFP8(inputs, outputs)
		for _, rows := range []int{5, 6, 8} {
			x := mlx.Zeros(mlx.DTypeBFloat16, rows, inputs).Add(mlx.NewScalarArray(float32(1)).AsType(mlx.DTypeBFloat16))
			for _, c := range []struct {
				name string
				w    mxfp8Weight
				x    *mlx.Array
				wide float32
			}{
				{"cancellation", cancel, x, 0},
				{"underflow", tiny, mlx.Mul(x, mlx.NewScalarArray(float32(0x1p127)).AsType(mlx.DTypeBFloat16)), 0.03125},
			} {
				got := mxfp8Project(c.w.linear(), c.x)
				want := stockMXFP8(c.x, c.w)
				stock := requireScaleResult(t, fmt.Sprintf("%s rows %d", c.name, rows), got, want)
				t.Logf("rows %d %s: stock %v", rows, c.name, stock[0])
				if rows == 5 && stock[0] != c.wide {
					t.Fatalf("unexpected qmv_wide result for %s: %v", c.name, stock[0])
				}
			}
			single := mxfp8Rows(x, cancel.w, cancel.scales, 2, 4)
			multi := mxfp8MultiRows(x, []mxfp8RowsSlot{{Weight: cancel.w, Scales: cancel.scales}}, 2, 4)
			mid, _ := mxfp8SharedExpert(x, cancel.linear(), cancel.linear(), nil)
			raw, act := mxfp8ProjectSiLU(cancel.linear(), x, 4, 256)
			for name, accepted := range map[string]bool{
				"rows": single != nil, "multi": multi != nil, "shared": mid != nil,
				"raw": raw != nil, "SiLU": act != nil,
			} {
				if accepted != (rows == 5) {
					t.Errorf("rows %d %s accepted = %t", rows, name, accepted)
				}
			}
		}
	})
}

// Two individually overflowing products in different blocks still need
// different treatment depending on whether they share a qmv_wide lane.
// In qmv_fast even two products on the same lane round before addition.
func TestMXFP8ScaleAcrossBlocks(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const inputs, outputs = 1024, 8
		codes := make([]uint32, inputs*outputs/4)
		scales := make([]uint8, inputs*outputs/32)
		for i := range outputs {
			// 32 lands in the next block, 256 revisits a qmv_fast lane,
			// and 512 revisits a qmv_wide lane.
			distance := []int{32, 256, 512}[i%3]
			codes[i*inputs/4], codes[(i*inputs+distance)/4] = 0x7e7e7e7e, 0xfefefefe
			scales[i*inputs/32], scales[(i*inputs+distance)/32] = 254, 254
		}
		w := mxfp8Weight{mlx.FromValues(codes, outputs, inputs/4), mlx.FromValues(scales, outputs, inputs/32)}
		for _, rows := range []int{1, 2} {
			x := mlx.Zeros(mlx.DTypeBFloat16, rows, inputs).Add(mlx.NewScalarArray(float32(1)).AsType(mlx.DTypeBFloat16))
			want := stockMXFP8(x, w)
			requireScaleResult(t, "project", mxfp8Project(w.linear(), x), want)
			requireScaleResult(t, "rows", mxfp8Rows(x, w.w, w.scales, 2, 4), want)
			mid, _ := mxfp8SharedExpert(x, w.linear(), w.linear(), nil)
			requireScaleResult(t, "shared", mid, mlx.SwiGLU(want, want))
		}
	})
}
