package qwen4_exp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// The flattened input keeps its leading dimensions, including on fallback.
func TestMXFP8Projection(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(3, 5))
		for _, c := range []struct{ n, k int }{{260, 8192}, {8192, 256}, {2048, 512}, {512, 2048}, {1, 2048}, {1, 128}} {
			w := randomMXFP8(random, c.n, c.k)
			for _, rows := range []int{1, 2, 5, 6, 8, 9, 32} {
				x := randomBF16(random, -2, 1, rows, c.k)
				y := mxfp8Project(w.linear(), x)
				if y.NumDims() != 3 || y.Dim(0) != 1 || y.Dim(1) != rows || y.Dim(2) != c.n {
					t.Fatalf("projection returned %v, want [1 %d %d]", y.Dims(), rows, c.n)
				}
				requireBF16Identical(t, fmt.Sprintf("%dx%d rows %d", c.n, c.k, rows), y, stockMXFP8(x, w))
			}
		}
	})
}

func TestMXFP8FusedWeightLayouts(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const inputs, streams, hidden = 512, 4, 8
		const outputs = streams * hidden
		x := mlx.Zeros(mlx.DTypeBFloat16, 1, inputs)
		w := randomMXFP8(rand.New(rand.NewPCG(7, 19)), outputs, inputs)
		for name, bad := range map[string]mxfp8Weight{
			"code dtype":  {w.w.AsType(mlx.DTypeUint8), w.scales},
			"scale dtype": {w.w, w.scales.AsType(mlx.DTypeFloat32)},
			"scale rank":  {w.w, w.scales.Reshape(outputs, inputs/32, 1)},
		} {
			if raw, _ := mxfp8ProjectSiLU(bad.linear(), x, 4, outputs); raw != nil {
				t.Errorf("packed projection accepted invalid %s", name)
			}
			if mid, _ := mxfp8SharedExpert(x, bad.linear(), w.linear(), nil); mid != nil {
				t.Errorf("shared expert accepted invalid %s", name)
			}
		}
	})
}

func TestMXFP8MixedScales(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		// The first block contributes 2^126 * 1 * 2^-126. The next has
		// zero codes, but its scale used to flush the first block to zero.
		const inputs, outputs = 512, 1024
		values := make([]float32, inputs)
		values[0] = 0x1p126
		x := mlx.FromValues(values, 1, inputs).AsType(mlx.DTypeBFloat16)
		codes := make([]uint32, outputs*inputs/4)
		scales := make([]uint8, outputs*inputs/32)
		for i := range outputs {
			codes[i*inputs/4] = 0x38
			scales[i*inputs/32] = 1
			scales[i*inputs/32+1] = 254
		}
		w := mxfp8Weight{mlx.FromValues(codes, outputs, inputs/4), mlx.FromValues(scales, outputs, inputs/32)}
		direct := mxfp8Rows(x, w.w, w.scales, 1, 2)
		if direct == nil {
			t.Fatal("row projection declined")
		}
		want := stockMXFP8(x, w)
		for name, got := range map[string]*mlx.Array{"project": mxfp8Project(w.linear(), x), "rows": direct} {
			gv, wv := bf16Floats(t, name, got, want)
			for i := range wv {
				if wv[i] != 1 || gv[i] != wv[i] {
					t.Errorf("%s[%d] = %v, stock = %v, want 1", name, i, gv[i], wv[i])
					break
				}
			}
		}
	})
}

func TestMXFP8SiLUMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(9, 13))
		// The connection's packed down projection: the mix-down head, then
		// the per-stream inject logits that stay raw.
		const outputs, inputs, siluWidth = 260, 8192, 256
		const count = 4
		w := randomMXFP8(random, outputs, inputs)
		countArr := mlx.NewScalarArray(count).AsType(mlx.DTypeBFloat16)
		gen, size := mlx.AppleGPU(mlx.KernelArchitecture())
		for _, rows := range []int{1, 2, 4, 5, 6, 8, 9, 16, 24, 32} {
			values := make([]float32, rows*inputs)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			x := mlx.FromValues(values, 1, rows, inputs).AsType(mlx.DTypeBFloat16)
			want := stockMXFP8(x, w)
			wantSilu := hyperConnectionSiLU(want.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, siluWidth)), countArr)
			raw, silu := mxfp8ProjectSiLU(w.linear(), x, count, siluWidth)
			if rows > 8 || rows > 5 && gen < 15 && size != 'd' {
				if raw != nil || silu != nil {
					t.Fatalf("rows %d: fused down+silu accepted a matrix route", rows)
				}
				requireBF16Identical(t, "down fallback", mxfp8Project(w.linear(), x), want)
				continue
			}
			if raw == nil {
				t.Fatalf("rows %d: fused down+silu declined a supported shape", rows)
			}
			label := fmt.Sprintf("silu %dx%d rows %d", outputs, inputs, rows)
			requireBF16Identical(t, label+" raw", raw, want)
			requireBF16Identical(t, label, silu, wantSilu)
		}
		// The graph stores the stream count in the projection dtype.
		x := mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 1, inputs), 1)
		_, silu := mxfp8ProjectSiLU(w.linear(), x, 257, siluWidth)
		down := stockMXFP8(x, w).Slice(mlx.Slice(), mlx.Slice(0, siluWidth))
		requireBF16Identical(t, "rounded count", silu, hyperConnectionSiLU(down, mlx.NewScalarArray(float32(257)).AsType(mlx.DTypeBFloat16)))
	})
}

// TestMXFP8ProjectSiLUDeclines checks the fused down+silu entry's shape
// predicates: wide weights and deep forwards return nils, leaving the caller
// on the projection-plus-compiled-silu graph.
func TestMXFP8ProjectSiLUDeclines(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(47, 7))
		rows := func(shape ...int) *mlx.Array {
			n := 1
			for _, d := range shape {
				n *= d
			}
			values := make([]float32, n)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			return mlx.FromValues(values, shape...).AsType(mlx.DTypeBFloat16)
		}
		for _, c := range []struct {
			name      string
			w         mxfp8Weight
			x         *mlx.Array
			siluWidth int
		}{
			{"wide weight", randomMXFP8(random, 1024, 1024), rows(1, 2, 1024), 256},
			{"nine rows", randomMXFP8(random, 64, 256), rows(1, 9, 256), 8},
			{"rank four", randomMXFP8(random, 64, 256), rows(1, 1, 2, 256), 8},
			{"excess scratch", randomMXFP8(random, 8, 8448), rows(1, 1, 8448), 8},
			{"head too wide", randomMXFP8(random, 64, 256), rows(1, 1, 256), 65},
		} {
			raw, silu := mxfp8ProjectSiLU(c.w.linear(), c.x, 4, c.siluWidth)
			if raw != nil || silu != nil {
				t.Fatalf("%s: fused down+silu took a shape it must decline", c.name)
			}
		}
	})
}

// One-row widths on either side of qmv_fast use different dot sizes.
// Two groups of four cancel only when scaled together.
func TestMXFP8SingleRowWidths(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		for _, k := range []int{64, 96, 128, 256} {
			x := mlx.Zeros(mlx.DTypeBFloat16, 1, k).Add(mlx.NewScalarArray(float32(1)).AsType(mlx.DTypeBFloat16))
			w := extremeMXFP8(k, 8)
			stock := stockMXFP8(x, w)
			name := fmt.Sprintf("K=%d", k)
			requireScaleResult(t, name, mxfp8Project(w.linear(), x), stock)
			direct := mxfp8Rows(x, w.w, w.scales, 1, 2)
			if k != 256 {
				if direct != nil {
					t.Fatalf("accepted unsupported width %d", k)
				}
				continue
			}
			requireScaleResult(t, name, direct, stock)
		}
	})
}

// Quantize finite BF16 rows so the fixtures exercise the same encoding as a
// checkpoint. Every output sees the same cancellation, including the tails.
func repeatedMXFP8(row []float32, outputs int) mxfp8Weight {
	data := mlx.FromValues(row, 1, len(row)).AsType(mlx.DTypeBFloat16)
	w, sc, _ := mlx.Quantize(mlx.Tile(data, []int32{int32(outputs), 1}), 32, 8, "mxfp8")
	return mxfp8Weight{w, sc}
}

// Inside one eight-value dot, splitting at four loses the small term
// after cancellation. Rounding each product separately instead of using
// fused multiply-add turns the last product into an opposing infinity.
func TestMXFP8WithinDot(t *testing.T) {
	for _, c := range []struct {
		name string
		x, w [3]float32
		want float32
	}{
		{"cancellation", [3]float32{4, 4, 1.0 / 32}, [3]float32{-256, 256, 1.0 / 512}, 1.0 / 256},
		{"overflow", [3]float32{0x1p127, 0x1p127, 0x1p127}, [3]float32{1, 1, -1}, float32(math.Inf(1))},
	} {
		t.Run(c.name, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				if !mlx.MetalIsAvailable() {
					t.Skip("Metal unavailable")
				}
				const inputs, outputs = 2048, 512
				values := make([]float32, inputs)
				gate := make([]float32, inputs)
				for i := 0; i < inputs; i += 32 {
					values[i], values[i+4], values[i+5] = c.x[0], c.x[1], c.x[2]
					gate[i], gate[i+4], gate[i+5] = c.w[0], c.w[1], c.w[2]
				}
				x := mlx.FromValues(values, 1, inputs).AsType(mlx.DTypeBFloat16)
				w := repeatedMXFP8(gate, outputs)
				want := stockMXFP8(x, w)
				var slots [4]*mxfp8RowsSlot
				for i := range slots {
					slots[i] = rowsSlot(w.linear(), i, 0)
				}
				multi := projectMulti(x, slots)
				if len(multi) != 4 {
					t.Fatal("multi projection declined")
				}
				for i, y := range multi {
					requireScaleResult(t, fmt.Sprintf("multi %d", i), y, want)
				}
				mid, _ := mxfp8SharedExpert(x, w.linear(), w.linear(), nil)
				requireScaleResult(t, "shared", mid, mlx.SwiGLU(want, want))
				raw, _ := mxfp8ProjectSiLU(w.linear(), x, 4, 256)
				requireScaleResult(t, "packed", raw, want)
				requireScaleResult(t, "rows", mxfp8Rows(x, w.w, w.scales, 2, 4), want)
				stock := requireScaleResult(t, "project", mxfp8Project(w.linear(), x), want)
				if stock[0] != c.want {
					t.Fatalf("stock %g, want %g", stock[0], c.want)
				}
			})
		})
	}
}

// Three nonzero blocks distinguish reduction trees that agree on every
// two-term cancellation. The first ordering changes a finite answer. The
// second can overflow before the opposite sign reaches the accumulator.
func TestMXFP8ReductionOrder(t *testing.T) {
	for _, shape := range []struct{ k, n int }{{256, 8192}, {8192, 260}, {2048, 512}} {
		for _, rows := range []int{1, 2} {
			t.Run(fmt.Sprintf("K%d_N%d_rows%d", shape.k, shape.n, rows), func(t *testing.T) {
				mlxtest.Run(t, func(t *mlxtest.T) {
					if !mlx.MetalIsAvailable() {
						t.Skip("Metal unavailable")
					}
					k, n := shape.k, shape.n
					i, j := 32, 64
					if rows == 1 {
						i, j = 128, 160
						if k == 2048 {
							i, j = 32, 256
						}
					}
					count := mlx.NewScalarArray(float32(4)).AsType(mlx.DTypeBFloat16)
					for _, c := range []struct {
						name       string
						x, a, b, c float32
					}{
						{"overflow", 2, 0x1p126, 0x1p126, -0x1p126},
						{"cancellation", 1, 0x1p26, -0x1p26, 1},
					} {
						data := make([]float32, k)
						data[0], data[i], data[j] = c.a, c.b, c.c
						w := repeatedMXFP8(data, n)
						x := mlx.Zeros(mlx.DTypeBFloat16, 1, rows, k).Add(mlx.NewScalarArray(c.x).AsType(mlx.DTypeBFloat16))
						want := stockMXFP8(x, w)
						switch k {
						case 256:
							streams := mlx.Zeros(mlx.DTypeBFloat16, 1, rows, n).Add(mlx.NewScalarArray(float32(1)).AsType(mlx.DTypeBFloat16))
							mix := hyperConnectionMix(streams.Reshape(1, rows, 4, 2048), want.Reshape(1, rows, 4, 2048), count)
							requireScaleResult(t, c.name+" mix", hcMix(streams, mxfp8Project(w.linear(), x), 4, 2048), mix)
						case 8192:
							raw, act := mxfp8ProjectSiLU(w.linear(), x, 4, 256)
							head := want.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 256))
							requireScaleResult(t, c.name+" silu", act, hyperConnectionSiLU(head, count))
							requireScaleResult(t, c.name+" raw", raw, want)
						}
						requireScaleResult(t, c.name+" project", mxfp8Project(w.linear(), x), want)
					}
				})
			})
		}
	}
}
