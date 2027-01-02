package mlx

import (
	"fmt"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

type gatedDeltaTestGeometry struct {
	Hk, Dk, Hv, Dv int
}

func (g gatedDeltaTestGeometry) packedDim() int { return 2*g.Hk*g.Dk + g.Hv*g.Dv }

type gatedDeltaTestInputs struct {
	packed, ba, dtBias, aExp, state *Array
}

func gatedDeltaTestInputs36(g gatedDeltaTestGeometry, T int) gatedDeltaTestInputs {
	return gatedDeltaTestInputs{
		packed: patternArray(DTypeBFloat16, []int{1, T, g.packedDim()}, 0.01, 0.003, 37, 257),
		ba:     patternArray(DTypeBFloat16, []int{1, T, 2 * g.Hv}, 0, 0.4, 13, 37),
		dtBias: patternArray(DTypeBFloat16, []int{g.Hv}, -2.5, 0.08, 5, 29),
		aExp:   patternArray(DTypeFloat32, []int{g.Hv}, 0.12, 0.002, 3, 19),
		state:  patternArray(DTypeFloat32, []int{1, g.Hv, g.Dv, g.Dk}, 0, 0.0001, 17, 101),
	}
}

// gatedDeltaReference runs the graph implementation the fused kernels fall
// back to; the test pins the kernels against it bit-for-bit.
func gatedDeltaReference(in gatedDeltaTestInputs, captureAll bool) (y, nextState *Array, interior []*Array) {
	return gatedDeltaGraph(in.packed, in.ba, in.dtBias, in.aExp, in.state, captureAll, false)
}

// Exactness is per compiler pair: the metallib and the runtime JIT round
// metal::exp a float ulp apart, which after bf16 rounding leaves rare
// differing inputs (beta sigmoid at -6.84375); the lattice here avoids them.
func TestGatedDeltaMatchesGraph(t *testing.T) {
	skipHeavy(t)
	withMLXThread(t, func(t *mlxthreadtest.T) {
		testGatedDeltaMatchesGraph(t, DTypeBFloat16, gatedDeltaGraphTol)
	})
}

// Float16 activations (as Prism's Hadamard packs run) take the same kernels
// on Metal.
func TestGatedDeltaFloat16MatchesGraph(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !MetalIsAvailable() {
			t.Skip("float16 runs the fused kernels only on Metal")
		}
		testGatedDeltaMatchesGraph(t, DTypeFloat16, gatedDeltaGraphTolF16)
		if gatedDelta.metalDisabled || gatedDeltaStates.metalDisabled {
			t.Fatal("float16 inputs fell back from the Metal kernels to the graph")
		}
	})
}

func testGatedDeltaMatchesGraph(t *mlxthreadtest.T, dtype DType, tol float64) {
	geometries := []gatedDeltaTestGeometry{
		{Hk: 16, Dk: 128, Hv: 32, Dv: 128},
		{Hk: 4, Dk: 64, Hv: 8, Dv: 32},
	}
	for _, g := range geometries {
		for T := 1; T <= gatedDeltaMaxTokens; T++ {
			for _, B := range []int{1, 3} {
				for _, captureAll := range []bool{false, true} {
					name := fmt.Sprintf("%v_hk%d_dk%d_T%d_B%d_all%v", dtype, g.Hk, g.Dk, T, B, captureAll)
					in := batchGatedDeltaRows(gatedDeltaTestInputs36(g, T), B)
					in.packed, in.ba, in.dtBias = in.packed.AsType(dtype), in.ba.AsType(dtype), in.dtBias.AsType(dtype)
					if _, ok := resolveGatedDeltaDims(in.packed, in.ba, in.dtBias, in.aExp, in.state); !ok {
						t.Fatalf("%s: inputs fell back to the graph path", name)
					}
					refY, refState, refInterior := gatedDeltaReference(in, captureAll)
					y, state, interior := GatedDelta(in.packed, in.ba, in.dtBias, in.aExp, in.state, nil, captureAll)
					if err := requireClose("y", y, refY, tol); err != nil {
						t.Fatalf("%s: %v", name, err)
					}
					if err := requireClose("state", state, refState, tol); err != nil {
						t.Fatalf("%s: %v", name, err)
					}
					if captureAll && len(interior) != len(refInterior) {
						t.Fatalf("%s: interior count = %d, want %d", name, len(interior), len(refInterior))
					}
					for i := range interior {
						if err := requireClose(fmt.Sprintf("interior[%d]", i), interior[i], refInterior[i], tol); err != nil {
							t.Fatalf("%s: %v", name, err)
						}
					}
				}
			}
		}
	}
}

func TestGatedDeltaRecurrenceUsesFastUpdate(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !MetalIsAvailable() {
			t.Skip("requires Metal")
		}

		in := fastGatedDeltaPatternInputs(1, 33, 16, 128, 48, 128, DTypeBFloat16)
		y, state := gatedDeltaRecurrence(in.q, in.k, in.v, in.gates, in.beta, in.state)
		wantY, wantState := fastGatedDeltaUpdate(in.q, in.k, in.v, in.gates, in.beta, in.state, nil)
		if err := requireExact("y", y, wantY); err != nil {
			t.Fatal(err)
		}
		if err := requireExact("state", state, wantState); err != nil {
			t.Fatal(err)
		}
	})
}

// The decay gate is FP32 even when the projection and output are BF16.
// Rounding it to BF16 compounds across the recurrent state.
func TestGatedDeltaDecayPrecision(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		for _, tokens := range []int{1, gatedDeltaMaxTokens + 1} {
			packed := Zeros(DTypeBFloat16, 1, tokens, 80)
			ba := Zeros(DTypeBFloat16, 1, tokens, 2)
			dtBias := Zeros(DTypeBFloat16, 1)
			aExp := FromValues([]float32{0.00434}, 1)
			state := AddScalar(Zeros(DTypeFloat32, 1, 1, 16, 32), 1)
			_, got, _ := GatedDeltaPrecise(packed, ba, dtBias, aExp, state, nil, false)
			Eval(got)
			want := float32(math.Pow(math.Exp(-math.Ln2*0.00434), float64(tokens)))
			if delta := float32(math.Abs(float64(got.Floats()[0] - want))); delta > 0.0002 {
				t.Errorf("T=%d: state = %g, want %g (delta %g)", tokens, got.Floats()[0], want, delta)
			}
			if tokens > gatedDeltaMaxTokens {
				_, original, _ := GatedDelta(packed, ba, dtBias, aExp, state, nil, false)
				Eval(original)
				if delta := math.Abs(float64(original.Floats()[0] - got.Floats()[0])); delta < 0.001 {
					t.Errorf("T=%d: default and precise decay states differ by only %g", tokens, delta)
				}
			}
		}
	})
}

func TestGatedDeltaPreciseSkipsBF16FastUpdate(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !MetalIsAvailable() {
			t.Skip("requires Metal fast update")
		}
		const tokens, heads, width = 33, 16, 128
		packed := Zeros(DTypeBFloat16, 1, tokens, 3*heads*width)
		ba := Zeros(DTypeBFloat16, 1, tokens, 2*heads)
		dtBias := Zeros(DTypeBFloat16, heads)
		aExp := AddScalar(Zeros(DTypeFloat32, heads), 0.00434)
		state := AddScalar(Zeros(DTypeFloat32, 1, heads, width, width), 1)
		_, precise, _ := GatedDeltaPrecise(packed, ba, dtBias, aExp, state, nil, false)
		_, original, _ := GatedDelta(packed, ba, dtBias, aExp, state, nil, false)
		Eval(precise, original)
		want := float32(math.Pow(math.Exp(-math.Ln2*0.00434), tokens))
		if delta := math.Abs(float64(precise.Floats()[0] - want)); delta > 0.0005 {
			t.Errorf("precise state = %g, want %g (delta %g)", precise.Floats()[0], want, delta)
		}
		if delta := math.Abs(float64(original.Floats()[0] - precise.Floats()[0])); delta < 0.005 {
			t.Errorf("default and precise states differ by only %g", delta)
		}
	})
}

func TestGatedDeltaPreciseMatchesGraph(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		testGatedDeltaPreciseMatchesGraph(t, DTypeBFloat16, requireExact)
	})
}

// Float16 inputs reach the precise kernels on Metal too.
func TestGatedDeltaPreciseFloat16MatchesGraph(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !MetalIsAvailable() {
			t.Skip("float16 runs the fused kernels only on Metal")
		}
		testGatedDeltaPreciseMatchesGraph(t, DTypeFloat16, func(label string, got, want *Array) error {
			return requireClose(label, got, want, gatedDeltaGraphTolF16)
		})
		if gatedDeltaPrecise.metalDisabled || gatedDeltaPreciseStates.metalDisabled {
			t.Fatal("float16 inputs fell back from the Metal kernels to the graph")
		}
	})
}

func testGatedDeltaPreciseMatchesGraph(t *mlxthreadtest.T, dtype DType, match func(label string, got, want *Array) error) {
	in := gatedDeltaTestInputs36(gatedDeltaTestGeometry{Hk: 4, Dk: 64, Hv: 8, Dv: 32}, 3)
	in.packed, in.ba, in.dtBias = in.packed.AsType(dtype), in.ba.AsType(dtype), in.dtBias.AsType(dtype)
	if _, ok := resolveGatedDeltaDims(in.packed, in.ba, in.dtBias, in.aExp, in.state); !ok {
		t.Fatalf("%v: inputs fell back to the graph path", dtype)
	}
	for _, captureAll := range []bool{false, true} {
		refY, refState, refInterior := gatedDeltaGraph(in.packed, in.ba, in.dtBias, in.aExp, in.state, captureAll, true)
		y, state, interior := GatedDeltaPrecise(in.packed, in.ba, in.dtBias, in.aExp, in.state, nil, captureAll)
		if err := match("y", y, refY); err != nil {
			t.Fatalf("captureAll=%v: %v", captureAll, err)
		}
		if err := match("state", state, refState); err != nil {
			t.Fatalf("captureAll=%v: %v", captureAll, err)
		}
		if len(interior) != len(refInterior) {
			t.Fatalf("captureAll=%v: interior count = %d, want %d", captureAll, len(interior), len(refInterior))
		}
		for i := range interior {
			if err := match(fmt.Sprintf("interior[%d]", i), interior[i], refInterior[i]); err != nil {
				t.Fatalf("captureAll=%v: %v", captureAll, err)
			}
		}
	}
}

func TestGatedDeltaGraphRouting(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		testGatedDeltaGraphRouting(t)
	})
}

// Contract misses — T beyond the kernel cap and a float32 packed input —
// run the same step as graph ops.
func testGatedDeltaGraphRouting(t *mlxthreadtest.T) {
	g := gatedDeltaTestGeometry{Hk: 4, Dk: 64, Hv: 8, Dv: 32}

	check := func(name string, in gatedDeltaTestInputs, captureAll bool) {
		y, end, interior := GatedDelta(in.packed, in.ba, in.dtBias, in.aExp, in.state, nil, captureAll)
		refY, refEnd, refInterior := gatedDeltaReference(in, captureAll)
		if err := requireExact("y", y, refY); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if err := requireExact("state", end, refEnd); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if len(interior) != len(refInterior) {
			t.Fatalf("%s: interior count = %d, want %d", name, len(interior), len(refInterior))
		}
	}

	check("tooLong", gatedDeltaTestInputs36(g, gatedDeltaMaxTokens+1), true)

	f32 := gatedDeltaTestInputs36(g, 2)
	f32.packed = f32.packed.AsType(DTypeFloat32)
	check("float32", f32, false)

	mixed := gatedDeltaTestInputs36(g, 2)
	mixed.packed, mixed.ba = mixed.packed.AsType(DTypeFloat16), mixed.ba.AsType(DTypeFloat16)
	check("float16 with bfloat16 dtBias", mixed, false)
}

// batchGatedDeltaRows widens a single-row input to B rows with distinct
// per-row contents.
func batchGatedDeltaRows(row gatedDeltaTestInputs, B int) gatedDeltaTestInputs {
	if B == 1 {
		return row
	}
	packed := make([]*Array, B)
	ba := make([]*Array, B)
	state := make([]*Array, B)
	for i := range B {
		r := row
		if i > 0 {
			r = scaledGatedDeltaRow(row, 1-0.3*float32(i))
		}
		packed[i], ba[i], state[i] = r.packed, r.ba, r.state
	}
	return gatedDeltaTestInputs{
		packed: Concatenate(packed, 0),
		ba:     Concatenate(ba, 0),
		dtBias: row.dtBias,
		aExp:   row.aExp,
		state:  Concatenate(state, 0),
	}
}

func scaledGatedDeltaRow(base gatedDeltaTestInputs, scale float32) gatedDeltaTestInputs {
	return gatedDeltaTestInputs{
		packed: MulScalar(base.packed, scale),
		ba:     MulScalar(base.ba, -scale),
		dtBias: base.dtBias,
		aExp:   base.aExp,
		state:  MulScalar(base.state, scale),
	}
}

func TestGatedDeltaBatchedRows(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		testGatedDeltaBatchedRows(t)
	})
}

// Each batched row must match its own single-row launch bit-for-bit.
func testGatedDeltaBatchedRows(t *mlxthreadtest.T) {
	g := gatedDeltaTestGeometry{Hk: 4, Dk: 64, Hv: 8, Dv: 32}
	for _, T := range []int{1, 5, 11} {
		rows := []gatedDeltaTestInputs{gatedDeltaTestInputs36(g, T)}
		rows = append(rows, scaledGatedDeltaRow(rows[0], 0.7), scaledGatedDeltaRow(rows[0], 0.4))

		packed := Concatenate([]*Array{rows[0].packed, rows[1].packed, rows[2].packed}, 0)
		ba := Concatenate([]*Array{rows[0].ba, rows[1].ba, rows[2].ba}, 0)
		state := Concatenate([]*Array{rows[0].state, rows[1].state, rows[2].state}, 0)

		y, end, _ := GatedDelta(packed, ba, rows[0].dtBias, rows[0].aExp, state, nil, false)
		for i, row := range rows {
			refY, refEnd, _ := GatedDelta(row.packed, row.ba, row.dtBias, row.aExp, row.state, nil, false)
			gotY := SliceStartStop(y,
				[]int32{int32(i), 0, 0, 0},
				[]int32{int32(i) + 1, int32(T), int32(g.Hv), int32(g.Dv)})
			gotEnd := SliceStartStop(end,
				[]int32{int32(i), 0, 0, 0},
				[]int32{int32(i) + 1, int32(g.Hv), int32(g.Dv), int32(g.Dk)})
			if err := requireExact("y", gotY, refY); err != nil {
				t.Fatalf("T=%d row %d: %v", T, i, err)
			}
			if err := requireExact("state", gotEnd, refEnd); err != nil {
				t.Fatalf("T=%d row %d: %v", T, i, err)
			}
		}
	}
}

func TestGatedDeltaRaggedRows(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		testGatedDeltaRaggedRows(t)
	})
}

// A padded row neutralized the way the nn seam does it — zeroed conv rows,
// ba tail poisoned to -inf — runs identity steps with zero output there: its
// full output and final state must match a launch of only its real tokens
// with zeros appended, while the full-length row is unaffected.
func testGatedDeltaRaggedRows(t *mlxthreadtest.T) {
	g := gatedDeltaTestGeometry{Hk: 4, Dk: 64, Hv: 8, Dv: 32}
	const T, realLen = 6, 4
	row0 := gatedDeltaTestInputs36(g, T)
	row1 := scaledGatedDeltaRow(row0, 0.7)

	pad := make([]float32, (T-realLen)*2*g.Hv)
	negInf := float32(math.Inf(-1))
	for i := range pad {
		pad[i] = negInf
	}
	row1BA := Concatenate([]*Array{
		SliceStartStop(row1.ba, []int32{0, 0, 0}, []int32{1, realLen, int32(2 * g.Hv)}),
		FromValues(pad, 1, T-realLen, 2*g.Hv).AsType(DTypeBFloat16),
	}, 1)
	row1Packed := Concatenate([]*Array{
		SliceStartStop(row1.packed, []int32{0, 0, 0}, []int32{1, realLen, int32(g.packedDim())}),
		Zeros(DTypeBFloat16, 1, T-realLen, g.packedDim()),
	}, 1)

	packed := Concatenate([]*Array{row0.packed, row1Packed}, 0)
	ba := Concatenate([]*Array{row0.ba, row1BA}, 0)
	state := Concatenate([]*Array{row0.state, row1.state}, 0)

	y, end, _ := GatedDelta(packed, ba, row0.dtBias, row0.aExp, state, nil, false)

	ref0Y, ref0End, _ := GatedDelta(row0.packed, row0.ba, row0.dtBias, row0.aExp, row0.state, nil, false)
	got0Y := SliceStartStop(y, []int32{0, 0, 0, 0}, []int32{1, T, int32(g.Hv), int32(g.Dv)})
	got0End := SliceStartStop(end, []int32{0, 0, 0, 0}, []int32{1, int32(g.Hv), int32(g.Dv), int32(g.Dk)})
	if err := requireExact("row0 y", got0Y, ref0Y); err != nil {
		t.Fatal(err)
	}
	if err := requireExact("row0 state", got0End, ref0End); err != nil {
		t.Fatal(err)
	}

	prefixPacked := SliceStartStop(row1.packed, []int32{0, 0, 0}, []int32{1, realLen, int32(g.packedDim())})
	prefixBA := SliceStartStop(row1.ba, []int32{0, 0, 0}, []int32{1, realLen, int32(2 * g.Hv)})
	ref1Y, ref1End, _ := GatedDelta(prefixPacked, prefixBA, row1.dtBias, row1.aExp, row1.state, nil, false)
	want1Y := Concatenate([]*Array{ref1Y, Zeros(DTypeBFloat16, 1, T-realLen, g.Hv, g.Dv)}, 1)
	got1Y := SliceStartStop(y, []int32{1, 0, 0, 0}, []int32{2, T, int32(g.Hv), int32(g.Dv)})
	got1End := SliceStartStop(end, []int32{1, 0, 0, 0}, []int32{2, int32(g.Hv), int32(g.Dv), int32(g.Dk)})
	if err := requireExact("row1 y", got1Y, want1Y); err != nil {
		t.Fatal(err)
	}
	if err := requireExact("row1 state", got1End, ref1End); err != nil {
		t.Fatal(err)
	}
}

// The recurrence kernel launches up to four value rows per threadgroup with
// no tail guard, so other value widths must take the graph path.
func TestGatedDeltaRecurrenceValueWidths(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		const B, T, H, Dk = 1, 2, 2, 32
		for _, c := range []struct {
			dv int
			ok bool
		}{{3, true}, {4, true}, {6, false}, {10, false}, {64, true}} {
			q := Zeros(DTypeBFloat16, B, T, H, Dk)
			v := Zeros(DTypeBFloat16, B, T, H, c.dv)
			g := Zeros(DTypeBFloat16, B, T, H)
			state := Zeros(DTypeFloat32, B, H, c.dv, Dk)
			if _, ok := resolveGatedDeltaRecurrenceDims(q, q, v, g, g, state); ok != c.ok {
				t.Errorf("Dv=%d: kernel path %v, want %v", c.dv, ok, c.ok)
			}
		}
	})
}
