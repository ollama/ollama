package inkling2

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// shortExpertBank returns an Inkling-shaped NVFP4 or MXFP8 bank of random
// weights without NaN encodings.
func shortExpertBank(random *rand.Rand, nvfp4 bool, experts, outputs, width int) expertBank {
	perWord, group, scale := 4, 32, func() uint8 { return uint8(118 + random.IntN(6)) }
	if nvfp4 {
		perWord, group, scale = 8, 16, func() uint8 { return uint8(48 + random.IntN(16)) }
	}
	words := make([]uint32, experts*outputs*width/perWord)
	for i := range words {
		words[i] = random.Uint32()
		if !nvfp4 {
			// Clear one exponent bit of each E4M3 byte so none is NaN.
			words[i] &^= 0x40404040
		}
	}
	blocks := make([]uint8, experts*outputs*width/group)
	for i := range blocks {
		blocks[i] = scale()
	}
	bank := expertBank{
		Weight:      mlx.FromValues(words, experts, outputs, width/perWord),
		BlockScales: mlx.FromValues(blocks, experts, outputs, width/group),
	}
	if nvfp4 {
		maxima := make([]float32, experts)
		for i := range maxima {
			maxima[i] = 0.05 + 0.15*random.Float32()
		}
		bank.Maxima, bank.Denominator = mlx.FromValues(maxima, experts), mlx.FromValues([]float32{2688}, 1)
	}
	return bank
}

// stockShortExperts is combineQuantized's short path with GatherQMM reading
// every route's expert.
func stockShortExperts(e routedExperts, flat, indices, weights *mlx.Array) *mlx.Array {
	rows, width := flat.Dim(0), flat.Dim(1)
	routes := rows * e.topK
	nvfp4 := e.GateUp.Maxima != nil
	gather := func(b expertBank, x *mlx.Array) *mlx.Array {
		if nvfp4 {
			return mlx.GatherQMM(x, b.Weight, b.BlockScales, nil, nil, indices, true, 16, 4, "nvfp4", nil, false)
		}
		return mlx.GatherQMM(x, b.Weight, b.BlockScales, nil, nil, indices, true, 32, 8, "mxfp8", nil, false)
	}
	x := flat.ExpandDims(1).ExpandDims(1)
	var values, xmax, down, downMax *mlx.Array
	if nvfp4 {
		values, xmax = mlx.QuantizeNVFP4Activation4Over6(x, nvfp4ActivationDenominator)
	} else {
		values = mlx.MXFP8Quantize(x, mlx.DTypeFloat32)
	}
	inner := gather(e.GateUp, values).Reshape(routes, -1)
	if nvfp4 {
		down, downMax = nvfp4SwiGLUQuantize(inner, xmax, e.GateUp.Maxima, e.GateUp.Denominator, indices, weights,
			e.topK, e.gateCap, e.upCap, nvfp4ActivationDenominator, mlx.DTypeFloat32)
	} else {
		down = mxfp8SwiGLUQuantize(inner, weights, e.gateCap, e.upCap, mlx.DTypeFloat32)
	}
	inner = gather(e.Down, down.Reshape(rows, e.topK, 1, -1)).Reshape(routes, width)
	return expertSum(inner, downMax, e.Down.Maxima, e.Down.Denominator, indices, nil, e.topK, nvfp4ActivationDenominator)
}

// Short forwards share each selected expert's weight reads across the rows
// that select it. Each route reduces as GatherQMM does, so on M5 the routed
// result matches the per-route gathers bit for bit; elsewhere it may differ
// by an FP32 rounding that a quantizer can carry to a nearby code.
func TestShortExpertsMatchStockGather(t *testing.T) {
	mlxtest.SkipHeavy(t)
	for _, nvfp4 := range []bool{true, false} {
		name := "mxfp8"
		if nvfp4 {
			name = "nvfp4"
		}
		t.Run(name, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				if !mlx.MetalIsAvailable() {
					t.Skip("requires Metal")
				}
				mlx.Scoped(func() {
					const experts, topK, hidden, width = 16, 8, 2304, 1152
					random := rand.New(rand.NewPCG(11, uint64(len(name))))
					e := routedExperts{
						GateUp: shortExpertBank(random, nvfp4, experts, 2*width, hidden),
						Down:   shortExpertBank(random, nvfp4, experts, hidden, width),
						topK:   topK, gateCap: 4, upCap: 25,
					}
					mode := name
					// Each side of the 4- and 8-route chunks and the 16-row tile,
					// and the route-table boundary on devices that support it.
					rowsToTest := []int{1, 2, 4, 5, 8, 9, 16}
					if shortGatherQMM(mlx.Zeros(mlx.DTypeFloat32, 17, 1, 1, hidden), e.GateUp.Weight, e.GateUp.BlockScales,
						mlx.Zeros(mlx.DTypeInt32, 17, topK), mode) != nil {
						rowsToTest = append(rowsToTest, 17)
					}
					epilogue := 0
					for _, rows := range rowsToTest {
						input := make([]float32, rows*hidden)
						for i := range input {
							input[i] = float32(random.NormFloat64())
						}
						ids := make([]uint32, 0, rows*topK)
						gains := make([]float32, 0, rows*topK)
						for range rows {
							for _, expert := range random.Perm(experts)[:topK] {
								ids = append(ids, uint32(expert))
								gains = append(gains, random.Float32())
							}
						}
						flat := mlx.FromValues(input, rows, hidden).AsType(mlx.DTypeBFloat16)
						indices := mlx.FromValues(ids, rows, topK)
						weights := mlx.FromValues(gains, rows, topK)
						for _, probe := range []struct {
							bank  expertBank
							shape []int
							name  string
						}{{e.GateUp, []int{rows, 1, 1, hidden}, "gate/up"}, {e.Down, []int{rows, topK, 1, width}, "down"}} {
							// Before M3 a single row keeps the stock gather, which is faster there.
							x := mlx.Zeros(mlx.DTypeFloat32, probe.shape...)
							if shortGatherQMM(x, probe.bank.Weight, probe.bank.BlockScales, indices, mode) == nil && rows > 1 {
								t.Fatalf("rows %d: short %s gather did not run", rows, probe.name)
							}
						}
						if nvfp4 && rows > 1 {
							// combineQuantized's gate/up gather finishes the SwiGLU itself
							// on devices that enable the epilogue.
							values, xmax := mlx.QuantizeNVFP4Activation4Over6(flat.ExpandDims(1).ExpandDims(1), nvfp4ActivationDenominator)
							if shortGatherNVFP4SwiGLU(values.AsType(mlx.DTypeFloat32), e.GateUp.Weight, e.GateUp.BlockScales, indices, xmax,
								e.GateUp.Maxima, e.GateUp.Denominator, weights, topK, e.gateCap, e.upCap, nvfp4ActivationDenominator) != nil {
								epilogue++
							}
						}
						got := e.combine(flat, indices, weights, 1, false).AsType(mlx.DTypeFloat32).Floats()
						want := stockShortExperts(e, flat, indices, weights).AsType(mlx.DTypeFloat32).Floats()
						var diff, scale float64
						same := 0
						for i := range want {
							if math.Float32bits(got[i]) == math.Float32bits(want[i]) {
								same++
							}
							diff += math.Abs(float64(got[i] - want[i]))
							scale += math.Abs(float64(want[i]))
						}
						if same != len(want) {
							t.Logf("rows %d: %d of %d outputs match bit for bit", rows, same, len(want))
						}
						if !(diff <= scale/1000) {
							t.Fatalf("rows %d: mean difference %g of mean magnitude %g", rows, diff/float64(len(want)), scale/float64(len(want)))
						}
					}
					if nvfp4 {
						// The epilogue's device gate does not depend on the row count
						// past one row, so it runs for every multi-row forward or none.
						multiRow := len(rowsToTest) - 1
						t.Logf("the SwiGLU epilogue ran for %d of %d multi-row forwards", epilogue, multiRow)
						if epilogue != 0 && epilogue != multiRow {
							t.Fatalf("the SwiGLU epilogue ran for only %d of %d multi-row forwards", epilogue, multiRow)
						}
					}
				})
			})
		})
	}
}

func TestHybridNVFP4ExpertsMatchStockGather(t *testing.T) {
	mlxtest.SkipHeavy(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			// The primitive tests exercise the hybrid projections directly.
			// This test checks their composition through the model forward.
			if newNVFP4ExpertPlan(mlx.Zeros(mlx.DTypeInt32, 16, 8)) == nil {
				t.Skip("hybrid plan unavailable; require the primitive fallback test on this device")
			}
			const topK, width = 8, 2304
			random := rand.New(rand.NewPCG(53, 59))
			e := routedExperts{
				Router: mlx.Zeros(mlx.DTypeFloat32, 128, width),
				GateUp: shortExpertBank(random, true, 128, 2304, width),
				Down:   shortExpertBank(random, true, 128, width, 1152),
				topK:   topK, routeScale: 1, gateCap: 4, upCap: 25,
			}
			for _, shape := range []struct {
				batch, tokens int
				fallback      string
			}{{4, 4, ""}, {16, 5, ""}, {16, 8, ""}, {4, 4, "gate/up"}, {4, 4, "down"}} {
				mlx.Scoped(func() {
					experts := e
					if shape.fallback != "" {
						// An extra unused expert makes just this bank ineligible
						// for the fixed 128-expert plan. Routing still uses 128 IDs.
						bank := &experts.GateUp
						if shape.fallback == "down" {
							bank = &experts.Down
						}
						first := mlx.FromValues([]int32{0}, 1)
						for _, array := range []**mlx.Array{&bank.Weight, &bank.BlockScales, &bank.Maxima} {
							*array = mlx.Concatenate([]*mlx.Array{*array, mlx.Take(*array, first, 0)}, 0)
						}
					}
					rows := shape.batch * shape.tokens
					input := make([]float32, rows*width)
					for i := range input {
						input[i] = float32(random.NormFloat64())
					}
					x := mlx.FromValues(input, shape.batch, shape.tokens, width).AsType(mlx.DTypeBFloat16)
					indices, weights := routeExperts(e.routerLogits(x), nil, topK, e.routeScale)
					flat := x.Reshape(rows, width)
					got := experts.forward(x).AsType(mlx.DTypeFloat32).Floats()
					want := stockShortExperts(experts, flat, indices, weights).AsType(mlx.DTypeFloat32).Floats()
					if len(got) != len(want) {
						t.Fatalf("B%d×%d fallback %q: output lengths %d and %d", shape.batch, shape.tokens, shape.fallback, len(got), len(want))
					}
					for i, value := range got {
						if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) || math.Float32bits(value) != math.Float32bits(want[i]) {
							t.Fatalf("B%d×%d fallback %q output %d: got %g (%08x), want %g (%08x)",
								shape.batch, shape.tokens, shape.fallback, i, value, math.Float32bits(value), want[i], math.Float32bits(want[i]))
						}
					}
				})
			}
		})
	})
}
