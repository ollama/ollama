package mlx

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func qqmmTestAmax(x *Array) *Array {
	return Reshape(x.Abs(), int32(x.Size())).MaxAxis(0, false).AsType(DTypeFloat32)
}

func qqmmTestRoundTrip(x *Array, groupSize, bits int, mode string, globalScale *Array) *Array {
	packed, scales, biases := quantizeWithGlobalScale(x, groupSize, bits, mode, globalScale)
	return Dequantize(packed, scales, biases, groupSize, bits, mode, globalScale)
}

func TestQQMMMatchesQuantizeDequantizeReference(t *testing.T) {
	const rows, cols = 32, 64
	weightValues := make([]float32, rows*cols)
	for i := range weightValues {
		weightValues[i] = float32(i%29-14) * 0.017
	}

	for _, tc := range []struct {
		name         string
		groupSize    int
		bits         int
		static       bool
		dynamic      bool
		globalWeight bool
	}{
		{name: "nvfp4_none", groupSize: 16, bits: 4},
		{name: "nvfp4_static", groupSize: 16, bits: 4, static: true, globalWeight: true},
		{name: "nvfp4_dynamic", groupSize: 16, bits: 4, dynamic: true, globalWeight: true},
		{name: "mxfp8_none", groupSize: 32, bits: 8},
	} {
		for _, batch := range []int{0, 2} {
			for _, m := range []int{1, 8, 64} {
				name := fmt.Sprintf("%s/2D/M%d", tc.name, m)
				if batch != 0 {
					name = fmt.Sprintf("%s/3D/B%d/M%d", tc.name, batch, m)
				}
				t.Run(name, func(t *testing.T) {
					withMLXThread(t, func(t *mlxthreadtest.T) {
						if !GPUIsAvailable() {
							t.Skip("QQMM numerics require a GPU backend")
						}
						Scoped(func() {
							mode, bits := "nvfp4", tc.bits
							if bits == 8 {
								mode = "mxfp8"
							}
							weight := FromValues(weightValues, rows, cols).AsType(DTypeBFloat16)
							var globalScaleW *Array
							if tc.globalWeight {
								globalScaleW = FromValues(mlxForm([]float32{0.5 / Nvfp4MaxProduct}), 1)
							}
							packed, scales, biases := quantizeWithGlobalScale(weight, tc.groupSize, bits, mode, globalScaleW)
							if biases != nil {
								t.Fatalf("%s weight quantization returned biases", mode)
							}

							shape := []int{m, cols}
							if batch != 0 {
								shape = []int{batch, m, cols}
							}
							xValues := make([]float32, m*cols*max(batch, 1))
							for i := range xValues {
								xValues[i] = float32(i%19-9) * 0.03125
								if i%cols == 3 {
									xValues[i] *= 20
								}
							}
							x := FromValues(xValues, shape...).AsType(DTypeBFloat16)
							var globalScaleX *Array
							switch {
							case tc.static:
								globalScaleX = FromValues(mlxForm([]float32{6.0 / Nvfp4MaxProduct}), 1)
							case tc.dynamic:
								globalScaleX = qqmmTestAmax(x)
							}

							got := QQMM(x, packed, scales, globalScaleX, globalScaleW, tc.groupSize, bits, mode).AsType(DTypeFloat32)
							xDense := qqmmTestRoundTrip(x, tc.groupSize, bits, mode, globalScaleX)
							wDense := Dequantize(packed, scales, nil, tc.groupSize, bits, mode, globalScaleW)
							want := Matmul(xDense, Transpose(wDense, 1, 0)).AsType(DTypeFloat32)
							Eval(got, want)

							wantShape := x.Dims()
							wantShape[len(wantShape)-1] = rows
							if !slices.Equal(got.Dims(), wantShape) {
								t.Fatalf("output shape = %v, want %v", got.Dims(), wantShape)
							}
							gotValues, wantValues := got.Floats(), want.Floats()
							if len(gotValues) != len(wantValues) || len(gotValues) == 0 {
								t.Fatalf("output lengths = %d/%d are invalid", len(gotValues), len(wantValues))
							}
							maxDelta, maxRatio := 0.0, 0.0
							for i := range gotValues {
								g, w := float64(gotValues[i]), float64(wantValues[i])
								if math.IsNaN(g) || math.IsInf(g, 0) || math.IsNaN(w) || math.IsInf(w, 0) {
									t.Fatalf("output[%d] = %v, reference %v; both must be finite", i, g, w)
								}
								delta := math.Abs(g - w)
								if math.IsNaN(delta) || math.IsInf(delta, 0) {
									t.Fatalf("output[%d] has non-finite delta %v", i, delta)
								}
								// Both sides use identical quantized operands. The 1% relative and
								// 0.02 absolute bounds cover bf16 output rounding and reduction order.
								tolerance := 0.02 + 0.01*math.Abs(w)
								maxDelta = max(maxDelta, delta)
								maxRatio = max(maxRatio, delta/tolerance)
								if delta > tolerance {
									t.Fatalf("output[%d] = %v, want %v (delta %v > %v)", i, g, w, delta, tolerance)
								}
							}
							t.Logf("max |delta| = %.6g; max delta/tolerance = %.3f", maxDelta, maxRatio)
						})
					})
				})
			}
		}
	}
}

func TestBlockScaledQQMM(t *testing.T) {
	for architecture, want := range map[string]bool{
		"sm_80": false, "sm_90": false, "sm_100": true, "sm_103": true,
		"sm_110": true, "sm_120": true, "sm_121": true,
		"applegpu_g17s": false, "": false,
	} {
		if got := blockScaledQQMM(architecture); got != want {
			t.Errorf("blockScaledQQMM(%q) = %v, want %v", architecture, got, want)
		}
	}
}

func TestQQMMRequiresPairedGlobalScales(t *testing.T) {
	for _, tc := range []struct {
		name           string
		xScale, wScale bool
	}{
		{name: "x_only", xScale: true},
		{name: "weight_only", wScale: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			withMLXThread(t, func(t *mlxthreadtest.T) {
				if !GPUIsAvailable() {
					t.Skip("QQMM scale validation requires a GPU backend")
				}
				Scoped(func() {
					weight := FromValues(make([]float32, 16*16), 16, 16).AsType(DTypeBFloat16)
					packed, scales, _ := Quantize(weight, 16, 4, "nvfp4")
					x := Zeros(DTypeBFloat16, 1, 16)
					var xs, ws *Array
					if tc.xScale {
						xs = FromValue(float32(Nvfp4MaxProduct))
					}
					if tc.wScale {
						ws = FromValue(float32(Nvfp4MaxProduct))
					}
					defer func() {
						if recover() == nil {
							t.Error("QQMM did not reject unpaired global scales")
						}
					}()
					QQMM(x, packed, scales, xs, ws, 16, 4, "nvfp4")
				})
			})
		})
	}
}
