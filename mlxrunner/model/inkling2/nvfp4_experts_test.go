package inkling2

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// These tests need the actual bank geometry: smaller banks return nil before
// either the vector or matrix branch runs. Reuse one bank per projection.
func TestInklingNVFP4HybridProjections(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		generation, _ := mlx.AppleGPU(mlx.KernelArchitecture())
		if generation < 17 || !mlx.HasMetalTensorOps() {
			t.Skip("requires M5 and Metal tensor ops")
		}
		random := rand.New(rand.NewPCG(61, 23))
		for _, width := range []int{2304, 1152} {
			mlx.Scoped(func() {
				weight, scales := shortGatherBank(random, "nvfp4", 128, 2304, width)
				for _, tc := range []struct {
					name    string
					rows    int
					dtype   mlx.DType
					strided bool
					offset  bool
				}{
					{"spread", 16, mlx.DTypeInt32, false, false},
					{"mixed", 17, mlx.DTypeUint32, false, false},
					{"hot", 64, mlx.DTypeInt32, false, false},
					{"mixed", 17, mlx.DTypeInt32, true, false},
					{"mixed", 17, mlx.DTypeUint32, true, false},
					{"mixed", 17, mlx.DTypeUint32, false, true},
				} {
					mlx.Scoped(func() {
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
						indices := mlx.FromValues(ids, rows, topK).AsType(tc.dtype)
						if tc.strided {
							padded := make([]int32, len(ids)*2)
							for i, id := range ids {
								padded[2*i], padded[2*i+1] = id, -1
							}
							indices = mlx.FromValues(padded, rows, 2*topK).AsType(tc.dtype).Slice(mlx.Slice(), mlx.Slice(0, 2*topK, 2))
						}
						plan := newNVFP4ExpertPlan(indices)
						if plan == nil {
							t.Fatalf("width %d %+v: plan did not run", width, tc)
						}
						if tc.offset {
							// A later Set must not change the plan's captured routes.
							indices.Set(mlx.Zeros(tc.dtype, rows, topK))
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
						if got := plan.table.AsType(mlx.DTypeInt32).Ints(); !slices.Equal(got, wantTable) {
							t.Fatalf("width %d %+v: route table differs from grouping oracle", width, tc)
						}
						activationRows := topK
						if width == 2304 {
							activationRows = 1
						}
						x, xmax := mlx.QuantizeNVFP4Activation4Over6(patternArray(mlx.DTypeBFloat16,
							[]int{rows, activationRows, 1, width}, 0, 0.03, 7919, 2003), 1536)
						w, s := weight, scales
						if tc.strided {
							x = mlx.Contiguous(x.Transpose(3, 1, 2, 0), false).Transpose(3, 1, 2, 0)
							w = mlx.Contiguous(w.Transpose(0, 2, 1), false).Transpose(0, 2, 1)
							s = mlx.Contiguous(s.Transpose(0, 2, 1), false).Transpose(0, 2, 1)
						}
						if tc.offset {
							// Keep the bank contiguous but move its base by one packed word.
							shifted := mlx.Concatenate([]*mlx.Array{mlx.Zeros(mlx.DTypeUint32, 1), weight.Reshape(-1)}, 0)
							w = shifted.Slice(mlx.Slice(1, shifted.Size())).Reshape(weight.Dims()...)
						}
						// The reference never reads an invalid expert. Invalid output
						// rows are checked separately for NaN, not compared to expert 0.
						valid := slices.Clone(ids)
						for i, id := range valid {
							if id < 0 || id >= 128 {
								valid[i] = 0
							}
						}
						referenceIDs := mlx.FromValues(valid, rows, topK)
						var got, want *mlx.Array
						channels := 2304
						if width == 2304 {
							channels = 1152
							maxima := patternArray(mlx.DTypeFloat32, []int{128}, 0.05, 0.005, 7, 17)
							denominator := mlx.FromValue(float32(2688))
							scores := patternArray(mlx.DTypeFloat32, []int{rows, topK}, 0.2, 0.01, 5, 11)
							got = plan.GateUp(x, w, s, xmax, maxima, denominator, scores, 4, 25, 1536)
							want = shortGatherNVFP4SwiGLU(x, weight, s, referenceIDs, xmax, maxima, denominator, scores, topK, 4, 25, 1536)
						} else {
							got = plan.Down(x, w, s)
							want = shortGatherQMM(x, weight, s, referenceIDs, "nvfp4")
						}
						if got == nil || want == nil {
							t.Fatalf("width %d %+v: candidate/reference projection did not run", width, tc)
						}
						a, b := got.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()
						if len(a) != len(ids)*channels || len(b) != len(a) {
							t.Fatalf("width %d %+v: output lengths %d and %d", width, tc, len(a), len(b))
						}
						for route, id := range ids {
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
								if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
									t.Fatalf("width %d %+v route %d channel %d: got %g (%08x), want %g (%08x)",
										width, tc, route, c, a[i], math.Float32bits(a[i]), b[i], math.Float32bits(b[i]))
								}
							}
						}
					})
				}
			})
		}
	})
}

func TestInklingNVFP4HybridFallback(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		for _, ids := range []*mlx.Array{nil, mlx.Zeros(mlx.DTypeInt32, 128), mlx.Zeros(mlx.DTypeInt32, 15, 8), mlx.Zeros(mlx.DTypeInt32, 129, 8), mlx.Zeros(mlx.DTypeInt32, 16, 7), mlx.Zeros(mlx.DTypeFloat32, 16, 8)} {
			if newNVFP4ExpertPlan(ids) != nil {
				t.Fatal("unsupported route shape/type accepted")
			}
		}
		ids := mlx.Zeros(mlx.DTypeInt32, 16, 8)
		generation, _ := mlx.AppleGPU(mlx.KernelArchitecture())
		if !mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() || generation < 17 {
			if newNVFP4ExpertPlan(ids) != nil {
				t.Fatal("unsupported device accepted")
			}
			return
		}
		if newNVFP4ExpertPlan(mlx.Zeros(mlx.DTypeInt32, 128, 8)) == nil {
			t.Fatal("wide expert plan did not run")
		}
		plan := newNVFP4ExpertPlan(ids)
		if plan == nil {
			t.Fatal("supported plan did not run")
		}
		x, w, s := mlx.Zeros(mlx.DTypeFloat32, 16, 8, 1, 1152), mlx.Zeros(mlx.DTypeUint32, 128, 2304, 144), mlx.Zeros(mlx.DTypeUint8, 128, 2304, 72)
		for _, bad := range []struct{ x, w, s *mlx.Array }{
			{nil, w, s},
			{x.AsType(mlx.DTypeBFloat16), w, s},
			{x.Reshape(128, 1152), w, s},
			{mlx.Zeros(mlx.DTypeFloat32, 16, 1, 1, 1152), w, s},
			{x, w.Slice(mlx.Slice(0, 127), mlx.Slice(), mlx.Slice()), s},
			{x, w, s.AsType(mlx.DTypeFloat32)},
			{x, w, s.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 71))},
			{x, mlx.Zeros(mlx.DTypeUint32, 128, 2304, 288), mlx.Zeros(mlx.DTypeUint8, 128, 2304, 36)}, // MXFP8 geometry
		} {
			if plan.Down(bad.x, bad.w, bad.s) != nil {
				t.Fatal("unsupported projection accepted")
			}
		}
		gx, gw, gs := mlx.Zeros(mlx.DTypeFloat32, 16, 1, 1, 2304), mlx.Zeros(mlx.DTypeUint32, 128, 2304, 288), mlx.Zeros(mlx.DTypeUint8, 128, 2304, 144)
		maxima, denominator, scores := mlx.Zeros(mlx.DTypeFloat32, 128), mlx.FromValue(float32(2688)), mlx.Zeros(mlx.DTypeFloat32, 16, 8)
		for _, xmax := range []*mlx.Array{nil, mlx.Zeros(mlx.DTypeFloat32, 15), mlx.Zeros(mlx.DTypeBFloat16, 16)} {
			if plan.GateUp(gx, gw, gs, xmax, maxima, denominator, scores, 4, 25, 1536) != nil {
				t.Fatal("unsupported maxima accepted")
			}
		}
		// Same serialized-backend pattern as TestShortGatherRouteTableUnavailable.
		for _, kernel := range []**mlx.Kernel{&shortGatherRouteTable, &nvfp4MatrixGateUp, &nvfp4MatrixDown} {
			func() {
				saved := *kernel
				*kernel = unavailableKernel()
				defer func() { *kernel = saved }()
				switch kernel {
				case &shortGatherRouteTable:
					if newNVFP4ExpertPlan(ids) != nil {
						t.Fatal("plan ran without route table")
					}
				case &nvfp4MatrixGateUp:
					if plan.GateUp(gx, gw, gs, mlx.Zeros(mlx.DTypeFloat32, 16), maxima, denominator, scores, 4, 25, 1536) != nil {
						t.Fatal("disabled gate/up did not fall back")
					}
					down := plan.Down(x, w, s)
					if down == nil {
						t.Fatal("down declined with only gate/up disabled")
					}
					mlx.Eval(down)
				case &nvfp4MatrixDown:
					if plan.Down(x, w, s) != nil {
						t.Fatal("disabled down did not fall back")
					}
					gate := plan.GateUp(gx, gw, gs, mlx.Zeros(mlx.DTypeFloat32, 16), maxima, denominator, scores, 4, 25, 1536)
					if gate == nil {
						t.Fatal("gate/up declined with only down disabled")
					}
					mlx.Eval(gate)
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
			benchmarkInklingMetalKernel(b, true, func() func() *mlx.Array {
				// 80 flattened rows exercise the wide expert branch. Its eager
				// baseline calls the normal per-route quantized gather.
				const rows, topK, width = 80, 8, 1152
				random := rand.New(rand.NewPCG(61, 23))
				weight, scales := shortGatherBank(random, "nvfp4", 128, 2304, width)
				ids := shortGatherRoutes(random, pattern, rows, topK, 128)
				values, _ := mlx.QuantizeNVFP4Activation4Over6(patternArray(mlx.DTypeBFloat16,
					[]int{rows, topK, 1, width}, 0, 0.03, 7919, 2003), 1536)
				mlx.Eval(weight, scales, ids, values)
				return func() *mlx.Array {
					if hybrid {
						return newNVFP4ExpertPlan(ids).Down(values, weight, scales)
					}
					return mlx.GatherQMM(values, weight, scales, nil, nil, ids, true, 16, 4, "nvfp4", nil, false)
				}
			})
		})
	}
}

func benchmarkInklingMetalKernel(b *testing.B, m5 bool, prepare func() func() *mlx.Array) {
	b.Helper()
	benchmarkInklingKernel(b, "requires the corresponding Metal path", func() bool {
		generation, _ := mlx.AppleGPU(mlx.KernelArchitecture())
		return mlx.MetalIsAvailable() && (!m5 || (generation >= 17 && mlx.HasMetalTensorOps()))
	}, prepare)
}

// benchmarkInklingKernel measures one completed, fresh graph per loop.
// Inputs and the first compilation belong outside the timed loop.
func benchmarkInklingKernel(b *testing.B, skipReason string, available func() bool, prepare func() func() *mlx.Array) {
	b.Helper()
	worker := mlxtest.Worker(b)
	var supported, launched bool
	if err := worker.Do(b.Context(), func() error {
		supported = available()
		if !supported {
			return nil
		}
		mlx.Scoped(func() {
			run := prepare()
			mlx.Scoped(func() {
				if out := run(); out != nil {
					mlx.Eval(out)
					launched = true
				}
			})
			if launched {
				for b.Loop() {
					mlx.Scoped(func() { mlx.Eval(run()) })
				}
			}
		})
		return nil
	}); err != nil {
		b.Fatal(err)
	}
	if !supported {
		b.Skip(skipReason)
	}
	if !launched {
		b.Fatal("benchmark projection declined its fixture")
	}
}
