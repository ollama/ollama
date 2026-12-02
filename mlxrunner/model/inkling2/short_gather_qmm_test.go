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
				rowsToTest := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
				if generation >= 17 {
					rowsToTest = append(rowsToTest, 17, 24, 64)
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

func TestShortGatherQMMDispatch(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		generation, _ := mlx.AppleGPU(mlx.KernelArchitecture())
		random := rand.New(rand.NewPCG(7, 11))
		for _, mode := range []string{"nvfp4", "mxfp8"} {
			weight, scales := shortGatherBank(random, mode, 16, 64, 512)
			for _, shape := range [][2]int{{16, 8}, {43, 3}, {64, 8}, {171, 3}} {
				rows, topK := shape[0], shape[1]
				x := mlx.BroadcastTo(mlx.FromValue(float32(0)), int32(rows), 1, 1, 512)
				ids := mlx.BroadcastTo(mlx.FromValues([]int32{0}, 1), int32(rows), int32(topK))
				plan, ok := planShortGather(x, weight, scales, ids, mode)
				routes := rows * topK
				want := routes <= 128 || generation >= 17 && routes <= 512
				if ok != want {
					t.Fatalf("%s routes=%d: supported=%t, want %t", mode, routes, ok, want)
				}
				if !ok {
					continue
				}
				variants := gatherDecodeVariants()
				kernel := variants.nvfp4
				inputs := []string{"x", "weight", "scales", "indices"}
				if mode == "mxfp8" {
					kernel = variants.mxfp8
					if routes > 128 {
						kernel = variants.mxfp8Table
					}
				} else if routes > 128 {
					kernel = variants.nvfp4Table
				}
				if routes > 128 {
					inputs = append(inputs, "route_table")
				}
				if plan.kernel != kernel || !slices.Equal(plan.kernel.Spec().Inputs, inputs) {
					t.Fatalf("%s routes=%d: selected kernel %s with inputs %v", mode, routes, plan.kernel.Spec().Name, plan.kernel.Spec().Inputs)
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
		if generation, _ := mlx.AppleGPU(mlx.KernelArchitecture()); generation < 17 {
			t.Skip("wide gather requires M5 or later")
		}
		const rows, topK, experts, channels, width = 43, 3, 16, 64, 512
		random := rand.New(rand.NewPCG(17, 19))
		for _, mode := range []string{"nvfp4", "mxfp8"} {
			weight, scales := shortGatherBank(random, mode, experts, 2*channels, width)
			weight = weight.Slice(mlx.Slice(), mlx.Slice(0, 2*channels, 2), mlx.Slice())
			scales = scales.Slice(mlx.Slice(), mlx.Slice(0, 2*channels, 2), mlx.Slice())
			raw := patternArray(mlx.DTypeBFloat16, []int{2 * rows, 1, 1, width}, 0.1, 0.03, 7, 31)
			var x *mlx.Array
			group, bits := 16, 4
			if mode == "mxfp8" {
				x = mlx.MXFP8Quantize(raw, mlx.DTypeFloat32)
				group, bits = 32, 8
			} else {
				x, _ = mlx.QuantizeNVFP4Activation4Over6(raw, 1536)
			}
			x = x.Slice(mlx.Slice(0, 2*rows, 2), mlx.Slice(), mlx.Slice(), mlx.Slice())
			ids := make([]int32, rows*topK*2)
			valid := make([]int32, rows*topK)
			for route := range valid {
				valid[route] = int32(route % experts)
				ids[2*route] = valid[route]
			}
			ids[2*32], ids[2*128] = -1, experts
			want := mlx.GatherQMM(x, weight, scales, nil, nil, mlx.FromValues(valid, rows, topK), true, group, bits, mode, nil, false).Floats()
			for _, dtype := range []mlx.DType{mlx.DTypeInt32, mlx.DTypeUint32} {
				indices := mlx.FromValues(ids, rows, 2*topK).AsType(dtype).Slice(mlx.Slice(), mlx.Slice(0, 2*topK, 2))
				result := shortGatherQMM(x, weight, scales, indices, mode)
				if result == nil {
					t.Fatalf("%s %v strided route table did not run", mode, dtype)
				}
				for i, value := range result.Floats() {
					route := i / channels
					if route == 32 || route == 128 {
						if !math.IsNaN(float64(value)) {
							t.Fatalf("%s %v invalid route %d channel %d = %g", mode, dtype, route, i%channels, value)
						}
					} else if math.Float32bits(value) != math.Float32bits(want[i]) {
						t.Fatalf("%s %v route %d channel %d = %g, want %g", mode, dtype, route, i%channels, value, want[i])
					}
				}
			}
		}
	})
}

func TestShortGatherRouteTableUnavailable(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		if generation, _ := mlx.AppleGPU(mlx.KernelArchitecture()); generation < 17 {
			t.Skip("wide gather requires M5 or later")
		}
		random := rand.New(rand.NewPCG(23, 29))
		x := mlx.Zeros(mlx.DTypeFloat32, 17, 1, 1, 512)
		ids := mlx.Zeros(mlx.DTypeInt32, 17, 8)
		// Simulate an unavailable backend on the serialized MLX thread.
		routes := shortGatherRouteTable
		shortGatherRouteTable = unavailableKernel()
		defer func() { shortGatherRouteTable = routes }()
		for _, mode := range []string{"nvfp4", "mxfp8"} {
			weight, scales := shortGatherBank(random, mode, 16, 64, 512)
			if shortGatherQMM(x, weight, scales, ids, mode) != nil {
				t.Fatalf("%s wide gather ran without its route table", mode)
			}
			if mode == "nvfp4" && shortGatherNVFP4SwiGLU(x, weight, scales, ids, mlx.Zeros(mlx.DTypeFloat32, 17), mlx.Zeros(mlx.DTypeFloat32, 16),
				mlx.FromValue(float32(2688)), mlx.Zeros(mlx.DTypeFloat32, 17, 8), 8, 4, 25, 1536) != nil {
				t.Fatal("wide SwiGLU ran without its route table")
			}
			narrow := shortGatherQMM(x.Slice(mlx.Slice(0, 2), mlx.Slice(), mlx.Slice(), mlx.Slice()), weight, scales,
				ids.Slice(mlx.Slice(0, 2), mlx.Slice()), mode)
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
		arch := mlx.KernelArchitecture()
		if tuning, _ := tuneShortGather("nvfp4", 2, false, arch); !mlx.MetalIsAvailable() || !tuning.epilogue {
			t.Skip("requires the Metal epilogue gather (M5 and later)")
		}
		random := rand.New(rand.NewPCG(13, 21))
		const experts, topK, channels, width, maxProduct = 32, 8, 2304, 2304, 1536
		weight, scales := shortGatherBank(random, "nvfp4", experts, channels, width)
		maxima := patternArray(mlx.DTypeFloat32, []int{experts}, 3, 0.25, 7, 17)
		denominator := mlx.FromValue(float32(2688))
		for _, rows := range []int{1, 2, 3, 4, 8, 16, 24, 64} {
			// The documented single-row fallback before M3 keeps the stock gather.
			if !shortGatherRuns("nvfp4", rows, false, arch) {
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
				activated := shortGatherNVFP4SwiGLU(x, weight, scales, ids, xmax, maxima, denominator, scores, topK, 4, 25, maxProduct)
				if activated == nil {
					t.Fatalf("%s: kernel did not run", label)
				}
				got, gotMax := mlx.QuantizeNVFP4Activation4Over6(activated, maxProduct)
				inner := shortGatherQMM(x, weight, scales, ids, "nvfp4").Reshape(rows*topK, channels)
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
