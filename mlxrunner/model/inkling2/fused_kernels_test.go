package inkling2

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func requireMetal(t *mlxtest.T) {
	if !mlx.MetalIsAvailable() {
		t.Skip("requires Metal")
	}
}

func TestFusedShortMatmulSoftcap(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		const width, columns, cap = 2304, 40000, 30
		w := patternArray(mlx.DTypeBFloat16, []int{columns, width}, 0, 0.02, 7, 97)
		for _, rows := range []int{1, 4, 8} {
			x := patternArray(mlx.DTypeBFloat16, []int{rows, width}, 0.1, 0.03, 11, 89)
			got := shortMatmulSoftcap(x, w, cap)
			if got == nil || got.DType() != mlx.DTypeFloat32 {
				t.Fatal("kernel did not run in FP32")
			}
			plain := shortMatmul(x.AsType(mlx.DTypeFloat32), w)
			want := mlx.MulScalar(mlx.DivScalar(plain, cap).Tanh(), cap)
			if err := requireRelative(fmt.Sprintf("rows %d", rows), got, want, 1e-5); err != nil {
				t.Fatal(err)
			}
		}
	})
}

func TestFusedShortMatmulRows(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		// Eight rows in one launch match each row computed alone, for narrow
		// and wide products; nine rows are declined.
		for _, columns := range []int{128, 2304} {
			for _, weightType := range []mlx.DType{mlx.DTypeFloat32, mlx.DTypeBFloat16} {
				const rows, width = 8, 2304
				w := patternArray(weightType, []int{columns, width}, 0, 0.01, 7, 97)
				x := patternArray(mlx.DTypeBFloat16, []int{rows, width}, 0.1, 0.02, 11, 89)
				if shortMatmul(patternArray(mlx.DTypeBFloat16, []int{rows + 1, width}, 0, 0.01, 3, 7), w) != nil {
					t.Fatal("selected the short product for nine rows")
				}
				all := shortMatmul(x, w).AsType(mlx.DTypeFloat32)
				for m := range rows {
					alone := shortMatmul(x.Slice(mlx.Slice(m, m+1), mlx.Slice()), w).AsType(mlx.DTypeFloat32)
					if err := requireExact("row", alone, all.Slice(mlx.Slice(m, m+1), mlx.Slice())); err != nil {
						t.Fatalf("%d columns %v: %v", columns, weightType, err)
					}
				}
			}
		}
	})
}

// shortConvolutionGraph is shortConvolution with fixed taps in graph ops: the
// FP32 tap products summed oldest first, plus the input, times scale.
func shortConvolutionGraph(state, x, weight *mlx.Array, scale float32) (y, next *mlx.Array) {
	tokens, taps := x.Dim(1), weight.Dim(0)
	window := mlx.Concatenate([]*mlx.Array{state, x}, 1)
	var sum *mlx.Array
	for i := range taps {
		lagged := window.Slice(mlx.Slice(), mlx.Slice(i, i+tokens), mlx.Slice()).AsType(mlx.DTypeFloat32)
		product := mlx.Mul(lagged, weight.Slice(mlx.Slice(i, i+1), mlx.Slice()).AsType(mlx.DTypeFloat32))
		if sum == nil {
			sum = product
		} else {
			sum = mlx.Add(sum, product)
		}
	}
	y = mlx.MulScalar(mlx.Add(sum, x.AsType(mlx.DTypeFloat32)), scale).AsType(x.DType())
	return y, mlx.Contiguous(window.Slice(mlx.Slice(), mlx.Slice(tokens, tokens+taps-1), mlx.Slice()), false)
}

// Decode reads x and the residual as column views of wider products. Both
// kernel variants must match their contiguous copies and the graph
// convolution followed by an FP32 residual add, bit for bit.
func TestFusedShortConvolutionAdd(t *testing.T) {
	const channels, taps, pad, scale = 2304, 4, 32, 0.4472136
	for _, tc := range []struct {
		rows, tokens int
		strided      bool
	}{
		{1, 1, false},
		{2, 4, true},
		{1, 17, false},
	} {
		t.Run(fmt.Sprintf("%d_positions", tc.rows*tc.tokens), func(t *testing.T) {
			withMLXThread(t, func(t *mlxtest.T) {
				requireMetal(t)
				if strided := shortConvolutionConfig(tc.rows, tc.tokens) == shortConvolutionStrided; strided != tc.strided {
					t.Fatalf("strided variant selected: %t, want %t", strided, tc.strided)
				}
				columns := func(dtype mlx.DType, bias, step float32, stride, modulus int) *mlx.Array {
					wide := patternArray(dtype, []int{tc.rows, tc.tokens, channels + 2*pad}, bias, step, stride, modulus)
					return wide.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(pad, pad+channels))
				}
				state := patternArray(mlx.DTypeBFloat16, []int{tc.rows, taps - 1, channels}, 0, 0.02, 5, 101)
				weight := patternArray(mlx.DTypeBFloat16, []int{taps, channels}, 0.1, 0.01, 3, 107)
				x := columns(mlx.DTypeBFloat16, 0.01, 0.03, 7, 103)
				y, next := shortConvolutionGraph(state, x, weight, scale)
				gotY, gotNext := shortConvolution(state, x, weight, nil, 0, scale)
				if gotY == nil {
					t.Fatal("convolution kernel did not run")
				}
				if err := requireExact("convolution", gotY, y); err != nil {
					t.Fatal(err)
				}
				if err := requireExact("convolution state", gotNext, next); err != nil {
					t.Fatal(err)
				}
				for _, residualType := range []mlx.DType{mlx.DTypeBFloat16, mlx.DTypeFloat32} {
					residual := columns(residualType, -0.2, 0.05, 13, 109)
					for _, dtype := range []mlx.DType{mlx.DTypeBFloat16, mlx.DTypeFloat32} {
						sum, sumNext := shortConvolutionAdd(state, x, weight, residual, scale, dtype)
						copied, copiedNext := shortConvolutionAdd(state, mlx.Contiguous(x, false), weight, mlx.Contiguous(residual, false), scale, dtype)
						if sum == nil || copied == nil {
							t.Fatal("kernel did not run")
						}
						want := mlx.Add(residual.AsType(mlx.DTypeFloat32), y.AsType(mlx.DTypeFloat32)).AsType(dtype)
						for _, check := range []struct {
							label     string
							got, want *mlx.Array
						}{
							{"sum of views", sum, copied},
							{"state of views", sumNext, copiedNext},
							{"sum", sum, want},
							{"state", sumNext, next},
						} {
							label := fmt.Sprintf("%v residual, %v sum: %s", residualType, dtype, check.label)
							if err := requireExact(label, check.got, check.want); err != nil {
								t.Fatal(err)
							}
						}
					}
				}
			})
		})
	}
}

// controllerGraph computes the looped-layer controller in FP32 graph ops for
// inputs [rows, inputs, width] and messages [rows, 4, width].
func controllerGraph(input, message, down, gates *mlx.Array, inputs, i int) (compressed, out *mlx.Array) {
	rows, width := message.Dim(0), message.Dim(2)
	in := input.Slice(mlx.Slice(), mlx.Slice(min(i, inputs-1), min(i, inputs-1)+1), mlx.Slice()).Reshape(rows, width)
	msg := message.Slice(mlx.Slice(), mlx.Slice(i, i+1), mlx.Slice()).Reshape(rows, width)
	paired := mlx.Concatenate([]*mlx.Array{mlx.RMSNormFn(in, nil, 1e-6), mlx.RMSNormFn(msg, nil, 1e-6)}, -1)
	d := down.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()).Squeeze(0).AsType(mlx.DTypeFloat32)
	compressed = paired.Matmul(d.Transpose(1, 0))
	expansion := compressed.Matmul(gates.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()).Squeeze(0))
	gain := expansion.Slice(mlx.Slice(), mlx.Slice(0, width)).Tanh()
	forget := expansion.Slice(mlx.Slice(), mlx.Slice(width, 2*width)).Tanh()
	out = mlx.Add(mlx.Mul(in, mlx.AddScalar(mlx.MulScalar(forget, -1), 1)), mlx.Mul(msg, gain))
	return compressed, out
}

func TestFusedLoopControllers(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		if c, _ := loopControllerDownConfig(mlx.KernelArchitecture(), 1); c == 0 {
			t.Skip("the controller down kernel does not run on this device")
		}
		const width, rank, count = 2304, 64, 3
		down := patternArray(mlx.DTypeBFloat16, []int{count, rank, 2 * width}, 0, 0.002, 7, 211)
		gates := patternArray(mlx.DTypeFloat32, []int{count, rank, 2 * width}, 0, 0.003, 11, 223)
		norms := patternArray(mlx.DTypeFloat32, []int{count, width}, 1, 0.01, 17, 61)
		stack := patternArray(mlx.DTypeBFloat16, []int{300, width}, 0, 0.01, 19, 227)
		ends := [2]int{120, 210}
		// 12 rows leave the second tile of 8 partly filled.
		for _, rows := range []int{1, 4, 12, 16, 24} {
			for _, inputs := range []int{1, 3} {
				input := patternArray(mlx.DTypeFloat32, []int{rows, inputs, width}, 0.02, 0.05, 13, 229)
				message := patternArray(mlx.DTypeFloat32, []int{rows, 4, width}, -0.03, 0.04, 23, 233)
				compressed := loopControllerDown(input, inputs, message, 0, count, down, 1e-6)
				if compressed == nil {
					t.Fatal("down kernel did not run")
				}
				plain := loopControllerGate(input, inputs, message, 0, compressed, gates)
				scaled, squares := loopControllerGateNorm(input, inputs, message, 0, compressed, gates, norms)
				if plain == nil || scaled == nil {
					t.Fatal("gate kernel did not run")
				}
				projected := groupedShortMatmul(scaled, rows, width, rows*width, ends, stack, nil, nil, squares, 1e-6)
				if projected == nil {
					t.Fatal("grouped product did not run")
				}
				var groups []*mlx.Array
				for i := range count {
					label := fmt.Sprintf("rows %d inputs %d controller %d", rows, inputs, i)
					wantCompressed, wantOut := controllerGraph(input, message, down, gates, inputs, i)
					got := compressed.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()).Squeeze(0)
					// The kernel rounds the compressed values to BF16.
					if err := requireRelative(label+" compressed", got, wantCompressed, 1.0/64); err != nil {
						t.Fatal(err)
					}
					gotOut := plain.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()).Squeeze(0)
					if err := requireRelative(label+" gate", gotOut, wantOut, 1.0/64); err != nil {
						t.Fatal(err)
					}
					normalized := mlx.RMSNormFn(gotOut, norms.Slice(mlx.Slice(i, i+1), mlx.Slice()).Reshape(width), 1e-6)
					bounds := []int{0, ends[0], ends[1], stack.Dim(0)}
					w := stack.Slice(mlx.Slice(bounds[i], bounds[i+1]), mlx.Slice()).AsType(mlx.DTypeFloat32)
					groups = append(groups, normalized.Matmul(w.Transpose(1, 0)))
				}
				want := mlx.Concatenate(groups, 1)
				if err := requireRelative(fmt.Sprintf("rows %d inputs %d projection", rows, inputs), projected, want, 1.0/64); err != nil {
					t.Fatal(err)
				}
			}
		}
	})
}

// Each row of a controller launch matches its one-row launch bit for bit,
// whether the launch spreads its rows (see spreadControllers; 13 rows end in
// a partial tile) or groups them.
func TestLoopControllerRowsMatchAlone(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		const width, rank, count = 2304, 64, 3
		down := patternArray(mlx.DTypeBFloat16, []int{count, rank, 2 * width}, 0, 0.002, 7, 211)
		gates := patternArray(mlx.DTypeFloat32, []int{count, rank, 2 * width}, 0, 0.003, 11, 223)
		norms := patternArray(mlx.DTypeFloat32, []int{count, width}, 1, 0.01, 17, 61)
		rng := rand.New(rand.NewPCG(3, 5))
		for _, rows := range []int{13, 37} {
			input := draftTestValues(rng, 0.05, rows, 1, width).AsType(mlx.DTypeFloat32)
			message := draftTestValues(rng, 0.04, rows, 4, width).AsType(mlx.DTypeFloat32)
			compressed := draftTestValues(rng, 0.2, count, rows, rank).AsType(mlx.DTypeFloat32)
			plain := loopControllerGate(input, 1, message, 1, compressed, gates)
			scaled, squares := loopControllerGateNorm(input, 1, message, 1, compressed, gates, norms)
			if plain == nil || scaled == nil {
				t.Fatal("gate kernel did not run")
			}
			// The down kernel does not run on every device.
			all := loopControllerDown(input, 1, message, 0, count, down, 1e-6)
			for r := range rows {
				row := mlx.Slice(r, r+1)
				in := input.Slice(row, mlx.Slice(), mlx.Slice())
				msg := message.Slice(row, mlx.Slice(), mlx.Slice())
				c := compressed.Slice(mlx.Slice(), row, mlx.Slice())
				label := fmt.Sprintf("rows %d row %d", rows, r)
				requireIdentical(t, label+" gate", plain.Slice(mlx.Slice(), row, mlx.Slice()), loopControllerGate(in, 1, msg, 1, c, gates))
				wantScaled, wantSquares := loopControllerGateNorm(in, 1, msg, 1, c, gates, norms)
				requireIdentical(t, label+" scaled gate", scaled.Slice(mlx.Slice(), row, mlx.Slice()), wantScaled)
				requireIdentical(t, label+" squares", squares.Slice(mlx.Slice(), row, mlx.Slice()), wantSquares)
				if all != nil {
					requireIdentical(t, label+" down", all.Slice(mlx.Slice(), row, mlx.Slice()), loopControllerDown(in, 1, msg, 0, count, down, 1e-6))
				}
			}
		}
	})
}

// The residual mixer returns its queries as a transposed view; the controllers
// read such views in place and match their contiguous copies bit for bit.
func TestFusedLoopControllersReadViews(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		if c, _ := loopControllerDownConfig(mlx.KernelArchitecture(), 1); c == 0 {
			t.Skip("the controller down kernel does not run on this device")
		}
		const width, rank = 2304, 64
		down := patternArray(mlx.DTypeBFloat16, []int{3, rank, 2 * width}, 0, 0.002, 7, 211)
		gates := patternArray(mlx.DTypeFloat32, []int{3, rank, 2 * width}, 0, 0.003, 11, 223)
		norms := patternArray(mlx.DTypeFloat32, []int{3, width}, 1, 0.01, 17, 61)
		// queryMajor returns [lead..., slots, width] as a view of [slots, lead..., width].
		queryMajor := func(lead []int, slots, seed int) *mlx.Array {
			x := patternArray(mlx.DTypeFloat32, append(append([]int{slots}, lead...), width), 0.01, 0.04, seed, 239)
			if len(lead) == 1 {
				return x.Transpose(1, 0, 2)
			}
			return x.Transpose(1, 2, 0, 3)
		}
		for _, lead := range [][]int{{5}, {2, 3}} {
			message := queryMajor(lead, 4, 31)
			for _, tc := range []struct {
				input         *mlx.Array
				inputs, first int
			}{
				{queryMajor(lead, 3, 29), 3, 0},
				{patternArray(mlx.DTypeFloat32, append(slices.Clone(lead), width), 0.01, 0.04, 37, 241), 1, 1},
			} {
				count := tc.inputs
				d, g, n := down.Slice(mlx.Slice(0, count), mlx.Slice(), mlx.Slice()), gates.Slice(mlx.Slice(0, count), mlx.Slice(), mlx.Slice()), norms.Slice(mlx.Slice(0, count), mlx.Slice())
				label := fmt.Sprintf("lead %v inputs %d", lead, tc.inputs)
				view := loopControllerDown(tc.input, tc.inputs, message, tc.first, count, d, 1e-6)
				copied := loopControllerDown(mlx.Contiguous(tc.input, false), tc.inputs, mlx.Contiguous(message, false), tc.first, count, d, 1e-6)
				if view == nil || copied == nil {
					t.Fatalf("%s: down kernel did not run", label)
				}
				if err := requireExact(label+" compressed", view, copied); err != nil {
					t.Fatal(err)
				}
				gotOut, gotSquares := loopControllerGateNorm(tc.input, tc.inputs, message, tc.first, view, g, n)
				wantOut, wantSquares := loopControllerGateNorm(mlx.Contiguous(tc.input, false), tc.inputs, mlx.Contiguous(message, false), tc.first, copied, g, n)
				if gotOut == nil || wantOut == nil {
					t.Fatalf("%s: gate kernel did not run", label)
				}
				if err := requireExact(label+" gated", gotOut, wantOut); err != nil {
					t.Fatal(err)
				}
				if err := requireExact(label+" squares", gotSquares, wantSquares); err != nil {
					t.Fatal(err)
				}
			}
		}
	})
}

// Layouts the fast loads cannot take still match their contiguous copies bit
// for bit.
func TestFusedLoopControllersReadAnyLayout(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		if c, _ := loopControllerDownConfig(mlx.KernelArchitecture(), 1); c == 0 {
			t.Skip("the controller down kernel does not run on this device")
		}
		const width, rank, rows, count = 2304, 64, 6, 2
		down := patternArray(mlx.DTypeBFloat16, []int{count, rank, 2 * width}, 0, 0.002, 7, 211)
		gates := patternArray(mlx.DTypeFloat32, []int{count, rank, 2 * width}, 0, 0.003, 11, 223)
		norms := patternArray(mlx.DTypeFloat32, []int{count, width}, 1, 0.01, 17, 61)
		compressed := patternArray(mlx.DTypeFloat32, []int{count, rows, rank}, 0, 0.05, 5, 37)
		input := patternArray(mlx.DTypeFloat32, []int{rows, width}, 0.02, 0.05, 13, 229)
		message := patternArray(mlx.DTypeFloat32, []int{rows, 4, width}, -0.03, 0.04, 23, 233)
		// stored returns x as a view of a copy transposed by perm, its own inverse.
		stored := func(x *mlx.Array, perm ...int) *mlx.Array {
			return mlx.Contiguous(x.Transpose(perm...), false).Transpose(perm...)
		}
		type operands struct{ input, message, down, gates, norms, compressed *mlx.Array }
		for _, tc := range []struct {
			name string
			view operands
		}{
			{"query_major_message", operands{input, stored(message, 1, 0, 2), down, gates, norms, compressed}},
			{"strided_width", operands{input, stored(message, 0, 2, 1), down, gates, norms, compressed}},
			{"unmerged_rows", operands{input, stored(message.Reshape(2, 3, 4, width), 1, 0, 2, 3), down, gates, norms, compressed}},
			// Rows of 2306 values are not 16-byte aligned for the down kernel's vector loads.
			{"unaligned_input_rows", operands{patternArray(mlx.DTypeFloat32, []int{rows, width + 2}, 0.02, 0.05, 13, 229).Slice(mlx.Slice(), mlx.Slice(0, width)), message, down, gates, norms, compressed}},
			{"strided_weights", operands{input, message, stored(down, 0, 2, 1), stored(gates, 0, 2, 1), stored(norms, 1, 0), stored(compressed, 0, 2, 1)}},
		} {
			v := tc.view
			d := operands{
				mlx.Contiguous(v.input, false), mlx.Contiguous(v.message, false), mlx.Contiguous(v.down, false),
				mlx.Contiguous(v.gates, false), mlx.Contiguous(v.norms, false), mlx.Contiguous(v.compressed, false),
			}
			gotDown := loopControllerDown(v.input, 1, v.message, 0, count, v.down, 1e-6)
			wantDown := loopControllerDown(d.input, 1, d.message, 0, count, d.down, 1e-6)
			gotOut, gotSquares := loopControllerGateNorm(v.input, 1, v.message, 0, v.compressed, v.gates, v.norms)
			wantOut, wantSquares := loopControllerGateNorm(d.input, 1, d.message, 0, d.compressed, d.gates, d.norms)
			gotPlain := loopControllerGate(v.input, 1, v.message, 0, v.compressed, v.gates)
			wantPlain := loopControllerGate(d.input, 1, d.message, 0, d.compressed, d.gates)
			if gotDown == nil || wantDown == nil || gotOut == nil || wantOut == nil || gotPlain == nil || wantPlain == nil {
				t.Fatalf("%s: kernels did not run", tc.name)
			}
			for _, check := range []struct {
				label     string
				got, want *mlx.Array
			}{
				{"down", gotDown, wantDown},
				{"gate", gotOut, wantOut},
				{"squares", gotSquares, wantSquares},
				{"unscaled gate", gotPlain, wantPlain},
			} {
				if err := requireExact(tc.name+" "+check.label, check.got, check.want); err != nil {
					t.Fatal(err)
				}
			}
		}
	})
}

func TestFusedGroupedShortMatmulMatchesShortMatmul(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		const width, rows = 2304, 6
		stack := patternArray(mlx.DTypeBFloat16, []int{3000, width}, 0, 0.01, 19, 227)
		x := patternArray(mlx.DTypeBFloat16, []int{rows, 3, width}, 0.02, 0.05, 13, 229)
		ends := [2]int{1000, 2100}
		got := groupedShortMatmul(x, rows, 3*width, width, ends, stack, nil, nil, nil, 0)
		if got == nil {
			t.Fatal("grouped product did not run")
		}
		bounds := []int{0, ends[0], ends[1], stack.Dim(0)}
		for g := range 3 {
			rowsOf := mlx.Contiguous(x.Slice(mlx.Slice(), mlx.Slice(g, g+1), mlx.Slice()).Reshape(rows, width), false)
			want := shortMatmul(rowsOf, stack.Slice(mlx.Slice(bounds[g], bounds[g+1]), mlx.Slice()))
			if err := requireExact("group", got.Slice(mlx.Slice(), mlx.Slice(bounds[g], bounds[g+1])), want); err != nil {
				t.Fatalf("group %d: %v", g, err)
			}
		}
	})
}

// groupedShortMatmul declines rows its tiles cannot address within x and
// squares that do not match its rows and width.
func TestFusedGroupedShortMatmulRejects(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		const width, rows, columns = 2304, 4, 3000
		weight := mlx.Zeros(mlx.DTypeBFloat16, columns, width)
		type call struct {
			x                            *mlx.Array
			rows, rowStride, groupStride int
			ends                         [2]int
			squares                      *mlx.Array
		}
		valid := call{mlx.Zeros(mlx.DTypeBFloat16, rows, 3, width), rows, 3 * width, width, [2]int{1000, 2100}, mlx.Zeros(mlx.DTypeFloat32, 3, rows, width/128)}
		run := func(c call) *mlx.Array {
			return groupedShortMatmul(c.x, c.rows, c.rowStride, c.groupStride, c.ends, weight, nil, nil, c.squares, 1e-6)
		}
		if mlx.MetalIsAvailable() && run(valid) == nil {
			t.Fatal("valid inputs declined")
		}
		for _, tc := range []struct {
			name   string
			change func(*call)
		}{
			{"negative_row_stride", func(c *call) { c.rowStride = -8 }},
			{"negative_group_stride", func(c *call) { c.groupStride = -8 }},
			{"unaligned_row_stride", func(c *call) { c.rowStride -= 4 }},
			{"unaligned_group_stride", func(c *call) { c.groupStride -= 4 }},
			{"x_too_small", func(c *call) { c.x = mlx.Zeros(mlx.DTypeBFloat16, rows-1, 3, width) }},
			{"ends_out_of_order", func(c *call) { c.ends = [2]int{2100, 1000} }},
			{"ends_past_weight", func(c *call) { c.ends[1] = columns + 1 }},
			{"squares_width", func(c *call) { c.squares = mlx.Zeros(mlx.DTypeFloat32, 3, rows, width/128-1) }},
			{"squares_rows", func(c *call) { c.squares = mlx.Zeros(mlx.DTypeFloat32, 3, rows+1, width/128) }},
		} {
			c := valid
			tc.change(&c)
			if run(c) != nil {
				t.Errorf("%s: accepted", tc.name)
			}
		}
	})
}
