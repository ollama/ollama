package mlx

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

// These tests need the actual bank geometry: smaller banks return nil before
// either the vector or matrix branch runs. Reuse one bank per projection.
func TestInklingNVFP4HybridProjections(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		requireMetal(t)
		generation, _ := appleGPU(kernelArchitecture())
		if generation < 17 || !hasMetalTensorOps() {
			t.Skip("requires M5 and Metal tensor ops")
		}
		random := rand.New(rand.NewPCG(61, 23))
		for _, width := range []int{2304, 1152} {
			Scoped(func() {
				weight, scales := shortGatherBank(random, "nvfp4", 128, 2304, width)
				for _, tc := range []struct {
					name    string
					rows    int
					dtype   DType
					strided bool
					offset  bool
				}{
					{"spread", 16, DTypeInt32, false, false},
					{"mixed", 17, DTypeUint32, false, false},
					{"hot", 64, DTypeInt32, false, false},
					{"mixed", 17, DTypeInt32, true, false},
					{"mixed", 17, DTypeUint32, true, false},
					{"mixed", 17, DTypeUint32, false, true},
				} {
					Scoped(func() {
						rows, topK := tc.rows, 8
						var ids []int32
						if tc.name == "mixed" {
							// Exact 4/5 and 16/17 run boundaries, shuffled across rows.
							var ordered []int32
							for expert, count := range []int{4, 5, 16, 17, 6} {
								ordered = append(ordered, slices.Repeat([]int32{int32(expert)}, count)...)
							}
							for len(ordered) < rows*topK {
								ordered = append(ordered, int32(8+(len(ordered)-48)%120))
							}
							ids = make([]int32, len(ordered))
							for i, expert := range ordered {
								ids[i*73%len(ids)] = expert
							}
						} else {
							ids = shortGatherRoutes(random, tc.name, rows, topK, 128).Ints()
						}
						if tc.strided {
							ids[32], ids[len(ids)-1] = -1, 128
						}
						indices := FromValues(ids, rows, topK).AsType(tc.dtype)
						if tc.strided {
							padded := make([]int32, len(ids)*2)
							for i, id := range ids {
								padded[2*i], padded[2*i+1] = id, -1
							}
							indices = FromValues(padded, rows, 2*topK).AsType(tc.dtype).Slice(Slice(), Slice(0, 2*topK, 2))
						}
						plan := NewInklingNVFP4ExpertPlan(indices)
						if plan == nil {
							t.Fatalf("width %d %+v: plan did not run", width, tc)
						}
						if tc.offset {
							// A later Set must not change the plan's captured routes.
							indices.Set(Zeros(tc.dtype, rows, topK))
						}
						// Independent grouping oracle checks leaders, zero-filled tails,
						// and every member, including chunks after the first 16 routes.
						groups := make(map[int32][]int32)
						for route, id := range ids {
							groups[id] = append(groups[id], int32(route))
						}
						wantTable := make([]int32, len(ids)*17)
						for _, owners := range groups {
							for start := 0; start < len(owners); start += 16 {
								run := owners[start:min(start+16, len(owners))]
								offset := int(run[0]) * 17
								wantTable[offset] = int32(len(run))
								copy(wantTable[offset+1:offset+17], run)
							}
						}
						if got := plan.table.AsType(DTypeInt32).Ints(); !slices.Equal(got, wantTable) {
							t.Fatalf("width %d %+v: route table differs from grouping oracle", width, tc)
						}
						activationRows := topK
						if width == 2304 {
							activationRows = 1
						}
						x, xmax := QuantizeNVFP4Activation4Over6(patternArray(DTypeBFloat16,
							[]int{rows, activationRows, 1, width}, 0, 0.03, 7919, 2003), 1536)
						w, s := weight, scales
						if tc.strided {
							x = Contiguous(x.Transpose(3, 1, 2, 0), false).Transpose(3, 1, 2, 0)
							w = Contiguous(w.Transpose(0, 2, 1), false).Transpose(0, 2, 1)
							s = Contiguous(s.Transpose(0, 2, 1), false).Transpose(0, 2, 1)
						}
						if tc.offset {
							// Keep the bank contiguous but move its base by one packed word.
							shifted := Concatenate([]*Array{Zeros(DTypeUint32, 1), weight.Reshape(-1)}, 0)
							w = shifted.Slice(Slice(1, shifted.Size())).Reshape(weight.Dims()...)
						}
						// The reference never reads an invalid expert. Invalid output
						// rows are checked separately for NaN, not compared to expert 0.
						valid := slices.Clone(ids)
						for i, id := range valid {
							if id < 0 || id >= 128 {
								valid[i] = 0
							}
						}
						referenceIDs := FromValues(valid, rows, topK)
						var got, want *Array
						channels := 2304
						if width == 2304 {
							channels = 1152
							maxima := patternArray(DTypeFloat32, []int{128}, 0.05, 0.005, 7, 17)
							denominator := FromValue(float32(2688))
							scores := patternArray(DTypeFloat32, []int{rows, topK}, 0.2, 0.01, 5, 11)
							got = plan.GateUp(x, w, s, xmax, maxima, denominator, scores, 4, 25, 1536)
							want = ShortGatherNVFP4SwiGLU(x, weight, s, referenceIDs, xmax, maxima, denominator, scores, topK, 4, 25, 1536)
						} else {
							got = plan.Down(x, w, s)
							want = ShortGatherQMM(x, weight, s, referenceIDs, "nvfp4")
						}
						if got == nil || want == nil {
							t.Fatalf("width %d %+v: candidate/reference projection did not run", width, tc)
						}
						a, b := got.AsType(DTypeFloat32).Floats(), want.AsType(DTypeFloat32).Floats()
						if len(a) != len(ids)*channels || len(b) != len(a) {
							t.Fatalf("width %d %+v: output lengths %d and %d", width, tc, len(a), len(b))
						}
						mismatches, maxDiff := 0, 0.0
						for route, id := range ids {
							var diff, magnitude float64
							for c := range channels {
								i := route*channels + c
								if id < 0 || id >= 128 {
									if !math.IsNaN(float64(a[i])) {
										t.Fatalf("invalid route %d channel %d = %g", route, c, a[i])
									}
									continue
								}
								if math.IsNaN(float64(a[i])) || math.IsInf(float64(a[i]), 0) ||
									math.IsNaN(float64(b[i])) || math.IsInf(float64(b[i]), 0) {
									t.Fatalf("valid route %d channel %d is nonfinite", route, c)
								}
								d := math.Abs(float64(a[i]) - float64(b[i]))
								diff += d
								magnitude += math.Abs(float64(b[i]))
								maxDiff = max(maxDiff, d)
								if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
									mismatches++
								}
							}
							// Reuse the expert fixture's 0.1% aggregate tolerance, per
							// route here so one bad owner cannot hide in a large batch.
							if !(diff <= magnitude/1000) {
								t.Fatalf("width %d %+v route %d: L1 difference %g of %g", width, tc, route, diff, magnitude)
							}
						}
						t.Logf("width %d %+v: %d/%d different FP32 encodings; maximum absolute difference %g", width, tc, mismatches, len(a), maxDiff)
					})
				}
			})
		}
	})
}

func TestInklingNVFP4HybridFallback(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		for _, ids := range []*Array{nil, Zeros(DTypeInt32, 128), Zeros(DTypeInt32, 15, 8), Zeros(DTypeInt32, 129, 8), Zeros(DTypeInt32, 16, 7), Zeros(DTypeFloat32, 16, 8)} {
			if NewInklingNVFP4ExpertPlan(ids) != nil {
				t.Fatal("unsupported route shape/type accepted")
			}
		}
		ids := Zeros(DTypeInt32, 16, 8)
		generation, _ := appleGPU(kernelArchitecture())
		if !MetalIsAvailable() || !hasMetalTensorOps() || generation < 17 {
			if NewInklingNVFP4ExpertPlan(ids) != nil {
				t.Fatal("unsupported device accepted")
			}
			return
		}
		if NewInklingNVFP4ExpertPlan(Zeros(DTypeInt32, 128, 8)) == nil {
			t.Fatal("wide expert plan did not run")
		}
		plan := NewInklingNVFP4ExpertPlan(ids)
		if plan == nil {
			t.Fatal("supported plan did not run")
		}
		x, w, s := Zeros(DTypeFloat32, 16, 8, 1, 1152), Zeros(DTypeUint32, 128, 2304, 144), Zeros(DTypeUint8, 128, 2304, 72)
		for _, bad := range []struct{ x, w, s *Array }{
			{nil, w, s},
			{x.AsType(DTypeBFloat16), w, s},
			{x.Reshape(128, 1152), w, s},
			{Zeros(DTypeFloat32, 16, 1, 1, 1152), w, s},
			{x, w.Slice(Slice(0, 127), Slice(), Slice()), s},
			{x, w, s.AsType(DTypeFloat32)},
			{x, w, s.Slice(Slice(), Slice(), Slice(0, 71))},
			{x, Zeros(DTypeUint32, 128, 2304, 288), Zeros(DTypeUint8, 128, 2304, 36)}, // MXFP8 geometry
		} {
			if plan.Down(bad.x, bad.w, bad.s) != nil {
				t.Fatal("unsupported projection accepted")
			}
		}
		gx, gw, gs := Zeros(DTypeFloat32, 16, 1, 1, 2304), Zeros(DTypeUint32, 128, 2304, 288), Zeros(DTypeUint8, 128, 2304, 144)
		maxima, denominator, scores := Zeros(DTypeFloat32, 128), FromValue(float32(2688)), Zeros(DTypeFloat32, 16, 8)
		for _, xmax := range []*Array{nil, Zeros(DTypeFloat32, 15), Zeros(DTypeBFloat16, 16)} {
			if plan.GateUp(gx, gw, gs, xmax, maxima, denominator, scores, 4, 25, 1536) != nil {
				t.Fatal("unsupported maxima accepted")
			}
		}
		// Same serialized-backend pattern as TestShortGatherRouteTableUnavailable;
		// this does not add a test hook or replace a native handle.
		for _, kernel := range []*gpuKernel{shortGatherRouteTable, inklingNVFP4MatrixGateUp, inklingNVFP4MatrixDown} {
			func() {
				disabled := kernel.metalDisabled
				kernel.metalDisabled = true
				defer func() { kernel.metalDisabled = disabled }()
				switch kernel {
				case shortGatherRouteTable:
					if NewInklingNVFP4ExpertPlan(ids) != nil {
						t.Fatal("plan ran without route table")
					}
				case inklingNVFP4MatrixGateUp:
					if plan.GateUp(gx, gw, gs, Zeros(DTypeFloat32, 16), maxima, denominator, scores, 4, 25, 1536) != nil {
						t.Fatal("disabled gate/up did not fall back")
					}
				case inklingNVFP4MatrixDown:
					if plan.Down(x, w, s) != nil {
						t.Fatal("disabled down did not fall back")
					}
				}
			}()
		}
	})
}

func BenchmarkInklingNVFP4DownEager(b *testing.B) {
	benchmarkInklingNVFP4Down(b, false)
}

func BenchmarkInklingNVFP4DownKernel(b *testing.B) {
	benchmarkInklingNVFP4Down(b, true)
}

func benchmarkInklingNVFP4Down(b *testing.B, hybrid bool) {
	for _, pattern := range []string{"random", "hot"} {
		b.Run(pattern, func(b *testing.B) {
			benchmarkInklingMetalKernel(b, true, func() func() *Array {
				// 80 flattened rows exercise the wide expert branch. Its eager
				// baseline calls the normal per-route quantized gather.
				const rows, topK, width = 80, 8, 1152
				random := rand.New(rand.NewPCG(61, 23))
				weight, scales := shortGatherBank(random, "nvfp4", 128, 2304, width)
				ids := shortGatherRoutes(random, pattern, rows, topK, 128)
				values, _ := QuantizeNVFP4Activation4Over6(patternArray(DTypeBFloat16,
					[]int{rows, topK, 1, width}, 0, 0.03, 7919, 2003), 1536)
				Eval(weight, scales, ids, values)
				return func() *Array {
					if hybrid {
						return NewInklingNVFP4ExpertPlan(ids).Down(values, weight, scales)
					}
					return GatherQMM(values, weight, scales, nil, nil, ids, true, 16, 4, "nvfp4", nil, false)
				}
			})
		})
	}
}

// benchmarkInklingMetalKernel measures one completed, fresh graph per loop.
// Inputs and the first compilation belong outside the timed loop.
func benchmarkInklingMetalKernel(b *testing.B, m5 bool, prepare func() func() *Array) {
	b.Helper()
	worker := mlxTestThread(b)
	var supported, launched bool
	if err := worker.Do(b.Context(), func() error {
		generation, _ := appleGPU(kernelArchitecture())
		supported = MetalIsAvailable() && (!m5 || (generation >= 17 && hasMetalTensorOps()))
		if !supported {
			return nil
		}
		Scoped(func() {
			run := prepare()
			Scoped(func() {
				if out := run(); out != nil {
					Eval(out)
					launched = true
				}
			})
			if launched {
				for b.Loop() {
					Scoped(func() { Eval(run()) })
				}
			}
		})
		return nil
	}); err != nil {
		b.Fatal(err)
	}
	if !supported {
		b.Skip("requires the corresponding Metal path")
	}
	if !launched {
		b.Fatal("benchmark projection declined its fixture")
	}
}
