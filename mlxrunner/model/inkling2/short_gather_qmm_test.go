package inkling2

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// shortGatherRuns reports whether shortGatherQMM runs rows on the device
// rather than leaving them to the stock GatherQMM.
func shortGatherRuns(mode string, rows int, perRoute bool, architecture string) bool {
	_, ok := tuneShortGather(mode, rows, perRoute, architecture)
	return ok
}

// shortGatherBank returns pseudo-random packed weights and block scales
// without NaN encodings for an expert bank of either format, hashed on the
// device from one seed so Inkling-sized banks stay cheap under -race.
func shortGatherBank(random *rand.Rand, mode string, experts, channels, width int) (weight, scales *mlx.Array) {
	perWord, group, base, span, keep := 8, 16, uint32(40), uint32(24), ^uint32(0)
	if mode == "mxfp8" {
		// Clear one exponent bit of each E4M3 byte so none is NaN.
		perWord, group, base, span, keep = 4, 32, 120, 12, ^uint32(0x40404040)
	}
	seed := random.Uint32()
	words := hashedWords(seed, experts*channels*width/perWord).BitwiseAnd(uint32Scalar(keep))
	blocks := hashedWords(seed+1, experts*channels*width/group).Remainder(uint32Scalar(span)).Add(uint32Scalar(base))
	return words.Reshape(experts, channels, width/perWord), blocks.AsType(mlx.DTypeUint8).Reshape(experts, channels, width/group)
}

// hashedWords returns n pseudo-random uint32 words: a multiply-xorshift hash
// of each index offset by seed.
func hashedWords(seed uint32, n int) *mlx.Array {
	x := mlx.Arange(0, float64(n), 1, mlx.DTypeUint32).Add(uint32Scalar(seed)).Multiply(uint32Scalar(0x9e3779b1))
	x = x.BitwiseXor(x.RightShift(uint32Scalar(15))).Multiply(uint32Scalar(0x85ebca77))
	return x.BitwiseXor(x.RightShift(uint32Scalar(13)))
}

func uint32Scalar(v uint32) *mlx.Array {
	return mlx.FromValues([]uint32{v}, 1)
}

// shortGatherRoutes picks topK distinct experts per row. Spread routes never
// share an expert, random ones share by chance and hot ones draw from a pool
// of ten, so every row repeats experts and long runs split.
func shortGatherRoutes(random *rand.Rand, pattern string, rows, topK, experts int) *mlx.Array {
	ids := make([]int32, 0, rows*topK)
	for row := range rows {
		switch pattern {
		case "spread":
			for k := range topK {
				ids = append(ids, int32((row*topK+k)%experts))
			}
		case "random":
			for _, e := range random.Perm(experts)[:topK] {
				ids = append(ids, int32(e))
			}
		case "hot":
			for _, e := range random.Perm(10)[:topK] {
				ids = append(ids, int32(e*experts/10))
			}
		}
	}
	return mlx.FromValues(ids, rows, topK)
}

func TestShortGatherQMM(t *testing.T) {
	for _, mode := range []string{"nvfp4", "mxfp8"} {
		t.Run(mode, func(t *testing.T) {
			withMLXThread(t, func(t *mlxtest.T) {
				if !mlx.MetalIsAvailable() {
					t.Skip("requires Metal")
				}
				group, bits := 16, 4
				quantize := func(x *mlx.Array) *mlx.Array {
					values, _ := mlx.QuantizeNVFP4Activation4Over6(x, 1536)
					return values
				}
				if mode == "mxfp8" {
					group, bits = 32, 8
					quantize = func(x *mlx.Array) *mlx.Array { return mlx.MXFP8Quantize(x, mlx.DTypeFloat32) }
				}
				random := rand.New(rand.NewPCG(5, 9))
				const experts, topK, channels = 128, 8, 256
				// Inkling's gate/up product reads one vector per row, its down
				// product one per route.
				generation, _ := mlx.AppleGPU(mlx.KernelArchitecture())
				// Each side of the 4- and 8-route chunks and the 16-row tile.
				rowsToTest := []int{1, 2, 4, 5, 8, 9, 16}
				if generation >= 17 {
					rowsToTest = append(rowsToTest, 17, 64)
				}
				for _, shape := range []struct{ width, vectors int }{{2304, 1}, {1152, topK}} {
					weight, scales := shortGatherBank(random, mode, experts, channels, shape.width)
					for _, rows := range rowsToTest {
						// The documented single-row fallback before M3 keeps the stock gather.
						if arch := mlx.KernelArchitecture(); !shortGatherRuns(mode, rows, shape.vectors != 1, arch) {
							continue
						}
						for _, pattern := range []string{"spread", "random", "hot"} {
							values := make([]float32, rows*shape.vectors*shape.width)
							for i := range values {
								values[i] = float32(random.NormFloat64())
							}
							raw := mlx.FromValues(values, rows, shape.vectors, 1, shape.width)
							ids := shortGatherRoutes(random, pattern, rows, topK, experts)
							// The products of quantized activations and their sums
							// within a lane's 8 values are exact in FP32, so on M5
							// each route matches GatherQMM bit for bit. Other
							// activations may round differently in a few places.
							for _, x := range []*mlx.Array{quantize(raw.AsType(mlx.DTypeBFloat16)), raw} {
								got := shortGatherQMM(x, weight, scales, ids, mode)
								if got == nil {
									t.Fatalf("K=%d rows=%d: kernel did not run", shape.width, rows)
								}
								want := mlx.GatherQMM(x, weight, scales, nil, nil, ids, true, group, bits, mode, nil, false)
								label := fmt.Sprintf("K=%d rows=%d %s", shape.width, rows, pattern)
								var err error
								if x != raw && generation >= 17 {
									err = requireExact(label, got, want)
								} else {
									err = requireAbsolute(label, got, want, 1e-5*float64(want.Abs().Flatten(0, -1).MaxAxis(0, false).Floats()[0]))
								}
								if err != nil {
									t.Fatal(err)
								}
							}
						}
					}
				}
			})
		})
	}
}

func TestShortGatherQMMEdges(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		random := rand.New(rand.NewPCG(7, 3))
		const experts, channels, width = 8, 64, 512
		weight, scales := shortGatherBank(random, "nvfp4", experts, channels, width)
		x := mlx.FromValues(make([]float32, 3*width), 3, 1, 1, width)
		ids := mlx.FromValues([]int32{0, 1, 2, 9, 1, -1}, 3, 2)
		got := shortGatherQMM(x, weight, scales, ids, "nvfp4")
		if got == nil {
			t.Fatal("kernel did not run")
		}
		out := got.Floats()
		for route := range 6 {
			for c := range channels {
				invalid := route == 3 || route == 5
				if v := out[route*channels+c]; math.IsNaN(float64(v)) != invalid {
					t.Fatalf("route %d channel %d = %g", route, c, v)
				}
			}
		}
		if shortGatherQMM(x.AsType(mlx.DTypeBFloat16), weight, scales, ids, "nvfp4") != nil {
			t.Error("accepted BF16 activations")
		}
	})
}

// m5GPU plans route tables to 512 routes, the E4M3 table and the SwiGLU
// epilogue.
const m5GPU = "applegpu_g17s"

// shortGatherArchitectures name one GPU per short-gather plan: M1-class
// (NVFP4 tiles at every row count, the stock one-row MXFP8), M3-class (NVFP4
// tiles for one row only) and M5-class.
var shortGatherArchitectures = []string{"applegpu_g13s", "applegpu_g15s", m5GPU}

// shortGatherInput returns quantized activations [rows, vectors, 1, width],
// the NVFP4 row maxima, and GatherQMM's group size and bits for mode.
func shortGatherInput(mode string, rows, vectors, width int) (x, xmax *mlx.Array, group, bits int) {
	raw := patternArray(mlx.DTypeBFloat16, []int{rows, vectors, 1, width}, 0.1, 0.03, 7, 31)
	if mode == "mxfp8" {
		return mlx.MXFP8Quantize(raw, mlx.DTypeFloat32), nil, 32, 8
	}
	x, xmax = mlx.QuantizeNVFP4Activation4Over6(raw, 1536)
	return x, xmax, 16, 4
}

// requireStockGather compares a gather of quantized activations with
// GatherQMM: bit for bit on M5, within FP32 rounding of the largest output
// before.
func requireStockGather(label string, got, want *mlx.Array) error {
	if generation, _ := mlx.AppleGPU(mlx.KernelArchitecture()); generation >= 17 {
		return requireExact(label, got, want)
	}
	return requireAbsolute(label, got, want, 1e-5*float64(want.Abs().Flatten(0, -1).MaxAxis(0, false).Floats()[0]))
}

// TestShortGatherQMMPlans runs every GPU's plan on this one, each with the
// E4M3 bit decode and the table. A plan picks tiles and decode, never a
// route's lane order, so all of them agree bit for bit.
func TestShortGatherQMMPlans(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		random := rand.New(rand.NewPCG(7, 11))
		const experts, channels, width, maxProduct = 16, 64, 512, 1536
		maxima := patternArray(mlx.DTypeFloat32, []int{experts}, 3, 0.25, 7, 17)
		denominator := mlx.FromValue(float32(2688))
		for _, mode := range []string{"nvfp4", "mxfp8"} {
			weight, scales := shortGatherBank(random, mode, experts, channels, width)
			for _, shape := range []struct{ rows, topK, vectors int }{{1, 8, 1}, {3, 8, 8}, {16, 8, 1}, {43, 3, 1}, {171, 3, 1}} {
				x, xmax, group, bits := shortGatherInput(mode, shape.rows, shape.vectors, width)
				ids := shortGatherRoutes(random, "hot", shape.rows, shape.topK, experts)
				scores := patternArray(mlx.DTypeFloat32, []int{shape.rows, shape.topK}, 0.5, 0.05, 5, 11)
				routes := shape.rows * shape.topK
				stock := mlx.GatherQMM(x, weight, scales, nil, nil, ids, true, group, bits, mode, nil, false)
				var first *mlx.Array
				for _, arch := range shortGatherArchitectures {
					label := fmt.Sprintf("%s %s rows=%d topK=%d vectors=%d", mode, arch, shape.rows, shape.topK, shape.vectors)
					generation, _ := mlx.AppleGPU(arch)
					plan, ok := planShortGather(x, weight, scales, ids, mode, arch)
					want := (routes <= 128 || generation >= 17 && routes <= 512) && shortGatherRuns(mode, shape.rows, shape.vectors != 1, arch)
					if ok != want {
						t.Fatalf("%s: supported=%t, want %t", label, ok, want)
					}
					if !ok {
						continue
					}
					if plan.e4m3Table != (generation >= 17) {
						t.Fatalf("%s: E4M3 table %t", label, plan.e4m3Table)
					}
					for _, table := range []bool{false, true} {
						plan.e4m3Table = table
						tableLabel := fmt.Sprintf("%s table=%t", label, table)
						got := plan.qmm(x, weight, scales, ids)
						if got == nil {
							t.Fatalf("%s: kernel did not run", tableLabel)
						}
						var err error
						if first == nil {
							first, err = got, requireStockGather(tableLabel, got, stock)
						} else {
							err = requireExact(tableLabel, got, first)
						}
						if err != nil {
							t.Fatal(err)
						}
						if !plan.epilogue || shape.vectors != 1 {
							continue
						}
						activated := plan.swiglu(x, weight, scales, ids, xmax, maxima, denominator, scores, shape.topK, 4, 25, maxProduct)
						if activated == nil {
							t.Fatalf("%s: SwiGLU did not run", tableLabel)
						}
						gotSwiGLU, gotMax := mlx.QuantizeNVFP4Activation4Over6(activated, maxProduct)
						wantSwiGLU, wantMax := nvfp4SwiGLUQuantize(got.Reshape(routes, channels), xmax, maxima, denominator, ids.Reshape(-1),
							scores.Reshape(-1), shape.topK, 4, 25, maxProduct, mlx.DTypeFloat32)
						if err := requireExact(tableLabel+" SwiGLU", gotSwiGLU, wantSwiGLU); err != nil {
							t.Fatal(err)
						}
						if err := requireExact(tableLabel+" SwiGLU maxima", gotMax.Reshape(-1), wantMax); err != nil {
							t.Fatal(err)
						}
					}
				}
			}
		}
		if !slices.Equal(shortGatherNVFP4SwiGLUKernel.Spec().Inputs, []string{"x", "weight", "scales", "indices", "xmax", "maxima", "denominator", "scores"}) {
			t.Fatal("narrow SwiGLU added a route-table binding")
		}
	})
}

func TestShortGatherQMMWideStrides(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		for _, shape := range []struct{ rows, topK, width int }{{43, 3, 512}, {17, 8, 2304}} {
			rows, topK, width := shape.rows, shape.topK, shape.width
			const experts, channels = 16, 64
			random := rand.New(rand.NewPCG(17, 19))
			for _, mode := range []string{"nvfp4", "mxfp8"} {
				weight, scales := shortGatherBank(random, mode, experts, 2*channels, width)
				weight = weight.Slice(mlx.Slice(), mlx.Slice(0, 2*channels, 2), mlx.Slice())
				scales = scales.Slice(mlx.Slice(), mlx.Slice(0, 2*channels, 2), mlx.Slice())
				x, _, group, bits := shortGatherInput(mode, 2*rows, 1, width)
				x = x.Slice(mlx.Slice(0, 2*rows, 2), mlx.Slice(), mlx.Slice(), mlx.Slice())
				ids := make([]int32, rows*topK*2)
				valid := make([]int32, rows*topK)
				for route := range valid {
					valid[route] = int32(route % experts)
					ids[2*route] = valid[route]
				}
				ids[2*32], ids[2*(len(valid)-1)] = -1, experts
				want := mlx.GatherQMM(x, weight, scales, nil, nil, mlx.FromValues(valid, rows, topK), true, group, bits, mode, nil, false)
				wantValues := want.Floats()
				for _, dtype := range []mlx.DType{mlx.DTypeInt32, mlx.DTypeUint32} {
					indices := mlx.FromValues(ids, rows, 2*topK).AsType(dtype).Slice(mlx.Slice(), mlx.Slice(0, 2*topK, 2))
					plan, ok := planShortGather(x, weight, scales, indices, mode, m5GPU)
					if !ok {
						t.Fatalf("%s %v strided route table has no plan", mode, dtype)
					}
					result := plan.qmm(x, weight, scales, indices)
					if result == nil {
						t.Fatalf("%s %v strided route table did not run", mode, dtype)
					}
					// Invalid routes are NaN; the rest match GatherQMM's valid routes.
					values := result.Floats()
					for _, route := range []int{32, len(valid) - 1} {
						for c := range channels {
							i := route*channels + c
							if !math.IsNaN(float64(values[i])) {
								t.Fatalf("%s %v invalid route %d channel %d = %g", mode, dtype, route, c, values[i])
							}
							values[i] = wantValues[i]
						}
					}
					label := fmt.Sprintf("%s %v strided route table", mode, dtype)
					if err := requireStockGather(label, mlx.FromValues(values, want.Dims()...), want); err != nil {
						t.Fatal(err)
					}
				}
			}
		}
	})
}

func TestShortGatherRouteTableUnavailable(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		random := rand.New(rand.NewPCG(23, 29))
		x := mlx.Zeros(mlx.DTypeFloat32, 17, 1, 1, 512)
		ids := mlx.Zeros(mlx.DTypeInt32, 17, 8)
		narrowX, narrowIDs := x.Slice(mlx.Slice(0, 2), mlx.Slice(), mlx.Slice(), mlx.Slice()), ids.Slice(mlx.Slice(0, 2), mlx.Slice())
		// Simulate an unavailable backend on the serialized MLX thread.
		routes := shortGatherRouteTable
		shortGatherRouteTable = unavailableKernel()
		defer func() { shortGatherRouteTable = routes }()
		for _, mode := range []string{"nvfp4", "mxfp8"} {
			weight, scales := shortGatherBank(random, mode, 16, 64, 512)
			wide, ok := planShortGather(x, weight, scales, ids, mode, m5GPU)
			if !ok {
				t.Fatalf("%s wide gather has no plan", mode)
			}
			if wide.qmm(x, weight, scales, ids) != nil {
				t.Fatalf("%s wide gather ran without its route table", mode)
			}
			if mode == "nvfp4" && wide.swiglu(x, weight, scales, ids, mlx.Zeros(mlx.DTypeFloat32, 17), mlx.Zeros(mlx.DTypeFloat32, 16),
				mlx.FromValue(float32(2688)), mlx.Zeros(mlx.DTypeFloat32, 17, 8), 8, 4, 25, 1536) != nil {
				t.Fatal("wide SwiGLU ran without its route table")
			}
			narrowPlan, ok := planShortGather(narrowX, weight, scales, narrowIDs, mode, m5GPU)
			if !ok {
				t.Fatalf("%s narrow gather has no plan", mode)
			}
			narrow := narrowPlan.qmm(narrowX, weight, scales, narrowIDs)
			if narrow == nil {
				t.Fatalf("unavailable route table disabled the %s narrow gather", mode)
			}
			mlx.Eval(narrow)
		}
	})
}

// TestShortGatherNVFP4SwiGLU checks the epilogue gather against the gather
// followed by nvfp4SwiGLUQuantize; both quantize the same BF16 values.
func TestShortGatherNVFP4SwiGLU(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		// Exercise the M5 plan explicitly on earlier Metal runners. On hardware
		// with a native epilogue also exercise dispatch for the full row matrix.
		arch := mlx.KernelArchitecture()
		tuning, _ := tuneShortGather("nvfp4", 2, false, arch)
		rowsToTest := []int{3, 17}
		if tuning.epilogue {
			rowsToTest = []int{1, 2, 3, 4, 8, 16, 24, 64, 17}
		}
		random := rand.New(rand.NewPCG(13, 21))
		const experts, topK, channels, width, maxProduct = 32, 8, 2304, 2304, 1536
		weight, scales := shortGatherBank(random, "nvfp4", experts, channels, width)
		maxima := patternArray(mlx.DTypeFloat32, []int{experts}, 3, 0.25, 7, 17)
		denominator := mlx.FromValue(float32(2688))
		for _, rows := range rowsToTest {
			if tuning.epilogue && !shortGatherRuns("nvfp4", rows, false, arch) {
				continue
			}
			for _, pattern := range []string{"spread", "random", "hot"} {
				values := make([]float32, rows*width)
				for i := range values {
					values[i] = float32(random.NormFloat64())
				}
				x, xmax := mlx.QuantizeNVFP4Activation4Over6(mlx.FromValues(values, rows, 1, 1, width).AsType(mlx.DTypeBFloat16), maxProduct)
				ids := shortGatherRoutes(random, pattern, rows, topK, experts)
				scores := patternArray(mlx.DTypeFloat32, []int{rows, topK}, 0.5, 0.05, 5, 11)
				label := fmt.Sprintf("rows=%d %s", rows, pattern)
				var activated, inner *mlx.Array
				if tuning.epilogue {
					activated = shortGatherNVFP4SwiGLU(x, weight, scales, ids, xmax, maxima, denominator, scores, topK, 4, 25, maxProduct)
					inner = shortGatherQMM(x, weight, scales, ids, "nvfp4")
				} else {
					plan, ok := planShortGather(x, weight, scales, ids, "nvfp4", m5GPU)
					if !ok {
						t.Fatalf("%s: no M5 plan", label)
					}
					activated = plan.swiglu(x, weight, scales, ids, xmax, maxima, denominator, scores, topK, 4, 25, maxProduct)
					inner = plan.qmm(x, weight, scales, ids)
				}
				if activated == nil || inner == nil {
					t.Fatalf("%s: kernel did not run", label)
				}
				got, gotMax := mlx.QuantizeNVFP4Activation4Over6(activated, maxProduct)
				inner = inner.Reshape(rows*topK, channels)
				want, wantMax := nvfp4SwiGLUQuantize(inner, xmax, maxima, denominator, ids.Reshape(-1), scores.Reshape(-1), topK, 4, 25, maxProduct, mlx.DTypeFloat32)
				if err := requireExact(label, got, want); err != nil {
					t.Fatal(err)
				}
				if err := requireExact(label+" maxima", gotMax.Reshape(-1), wantMax); err != nil {
					t.Fatal(err)
				}
			}
		}
	})
}

func BenchmarkWideShortGatherEager(b *testing.B) {
	benchmarkWideShortGather(b, false)
}

func BenchmarkWideShortGatherKernel(b *testing.B) {
	benchmarkWideShortGather(b, true)
}

func benchmarkWideShortGather(b *testing.B, table bool) {
	for _, mode := range []string{"nvfp4", "mxfp8"} {
		b.Run(mode, func(b *testing.B) {
			benchmarkInklingMetalKernel(b, true, func() func() *mlx.Array {
				const rows, topK, width = 32, 8, 2304
				random := rand.New(rand.NewPCG(5, 9))
				weight, scales := shortGatherBank(random, mode, 128, 2304, width)
				ids := shortGatherRoutes(random, "random", rows, topK, 128)
				x := patternArray(mlx.DTypeBFloat16, []int{rows, 1, 1, width}, 0, 0.03, 7919, 2003)
				var values *mlx.Array
				group, bits := 16, 4
				if mode == "nvfp4" {
					values, _ = mlx.QuantizeNVFP4Activation4Over6(x, 1536)
				} else {
					group, bits = 32, 8
					values = mlx.MXFP8Quantize(x, mlx.DTypeFloat32)
				}
				mlx.Eval(weight, scales, ids, values)
				return func() *mlx.Array {
					if table {
						return shortGatherQMM(values, weight, scales, ids, mode)
					}
					return mlx.GatherQMM(values, weight, scales, nil, nil, ids, true, group, bits, mode, nil, false)
				}
			})
		})
	}
}
