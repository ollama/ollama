package inkling2

// Local probe (not for upstream): ZZ_PF=1 times NVFP4 expert-projection
// variants that issue their weight loads ahead of the products.

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

const zzDotsHead = "template <uint Tokens, uint Outputs, uint Chunk, uint Width, uint RowStep, uint E4M3Table>\ninline void nvfp4_dots("

// Preload: every step's words and scale bytes before any product.
const zzDotsPreload = `template <uint Tokens, uint Outputs, uint Chunk, uint Width, uint RowStep, uint E4M3Table>
inline void nvfp4_dots(const device float* x, const device uint* packed, const device uchar* scales,
                       thread const uint (&routes)[Chunk], uint lane, thread float (&dots)[Outputs][Chunk]) {
    constexpr uint Steps = (Width + 255) / 256;
    uint words[Steps][Outputs];
    uchar sbits[Steps][Outputs];
    _Pragma("clang loop unroll(full)")
    for (uint s = 0; s < Steps; ++s) {
        const uint col = lane * 8 + s * 256;
        _Pragma("clang loop unroll(full)")
        for (uint out = 0; out < Outputs; ++out) {
            const uint c = min(col, Width - 8);
            words[s][out] = packed[out * (Width / 8) + c / 8];
            sbits[s][out] = scales[out * (Width / 16) + c / 16];
        }
    }
    float sums[Outputs][Tokens] = {};
    _Pragma("clang loop unroll(full)")
    for (uint s = 0; s < Steps; ++s) {
        const uint col = lane * 8 + s * 256;
        if (col < Width) {
        float4 left[Tokens], right[Tokens];
        for (uint j = 0; j < Tokens; ++j) {
            const device float4* v = (const device float4*)(x + ulong(routes[j] / RowStep) * Width + col);
            left[j] = v[0];
            right[j] = v[1];
        }
        for (uint out = 0; out < Outputs; ++out) {
            uint word = words[s][out];
            float scale = e4m3<E4M3Table>(sbits[s][out]);
            float4 low, high;
            for (uint k = 0; k < 4; ++k) {
                const float2 pair = float2(e2m1_half2(word >> (4 * k)));
                low[k] = pair.x;
                high[k] = pair.y;
            }
            for (uint j = 0; j < Tokens; ++j) {
                float4 a = left[j], b = right[j];
                float p = a.x * low.x + a.y * low.y + a.z * low.z + a.w * low.w;
                float q = b.x * high.x + b.y * high.y + b.z * high.z + b.w * high.w;
                sums[out][j] += (p + q) * scale;
            }
        }
        }
    }
    for (uint out = 0; out < Outputs; ++out)
        for (uint j = 0; j < Tokens; ++j) dots[out][j] = simd_sum(sums[out][j]);
}

`

// Ahead: the next step's words and scale bytes load during this step's products.
const zzDotsAhead = `template <uint Tokens, uint Outputs, uint Chunk, uint Width, uint RowStep, uint E4M3Table>
inline void nvfp4_dots(const device float* x, const device uint* packed, const device uchar* scales,
                       thread const uint (&routes)[Chunk], uint lane, thread float (&dots)[Outputs][Chunk]) {
    float sums[Outputs][Tokens] = {};
    uint words[Outputs], nextWords[Outputs];
    uchar sbits[Outputs], nextBits[Outputs];
    for (uint out = 0; out < Outputs; ++out) {
        words[out] = packed[out * (Width / 8) + lane];
        sbits[out] = scales[out * (Width / 16) + lane / 2];
    }
    for (uint col = lane * 8; col < Width; col += 256) {
        const uint next = min(col + 256, Width - 8);
        for (uint out = 0; out < Outputs; ++out) {
            nextWords[out] = packed[out * (Width / 8) + next / 8];
            nextBits[out] = scales[out * (Width / 16) + next / 16];
        }
        float4 left[Tokens], right[Tokens];
        for (uint j = 0; j < Tokens; ++j) {
            const device float4* v = (const device float4*)(x + ulong(routes[j] / RowStep) * Width + col);
            left[j] = v[0];
            right[j] = v[1];
        }
        for (uint out = 0; out < Outputs; ++out) {
            uint word = words[out];
            float scale = e4m3<E4M3Table>(sbits[out]);
            float4 low, high;
            for (uint k = 0; k < 4; ++k) {
                const float2 pair = float2(e2m1_half2(word >> (4 * k)));
                low[k] = pair.x;
                high[k] = pair.y;
            }
            for (uint j = 0; j < Tokens; ++j) {
                float4 a = left[j], b = right[j];
                float p = a.x * low.x + a.y * low.y + a.z * low.z + a.w * low.w;
                float q = b.x * high.x + b.y * high.y + b.z * high.z + b.w * high.w;
                sums[out][j] += (p + q) * scale;
            }
        }
        for (uint out = 0; out < Outputs; ++out) {
            words[out] = nextWords[out];
            sbits[out] = nextBits[out];
        }
    }
    for (uint out = 0; out < Outputs; ++out)
        for (uint j = 0; j < Tokens; ++j) dots[out][j] = simd_sum(sums[out][j]);
}

`


// TokOuter: decode the step's weights once, then one route's activations at a time.
const zzDotsTokOuter = `template <uint Tokens, uint Outputs, uint Chunk, uint Width, uint RowStep, uint E4M3Table>
inline void nvfp4_dots(const device float* x, const device uint* packed, const device uchar* scales,
                       thread const uint (&routes)[Chunk], uint lane, thread float (&dots)[Outputs][Chunk]) {
    float sums[Outputs][Tokens] = {};
    for (uint col = lane * 8; col < Width; col += 256) {
        WTYPE4 low[Outputs], high[Outputs];
        float scale[Outputs];
        for (uint out = 0; out < Outputs; ++out) {
            uint word = packed[out * (Width / 8) + col / 8];
            scale[out] = e4m3<E4M3Table>(scales[out * (Width / 16) + col / 16]);
            for (uint k = 0; k < 4; ++k) {
                const half2 pair = e2m1_half2(word >> (4 * k));
                low[out][k] = pair.x;
                high[out][k] = pair.y;
            }
        }
        for (uint j = 0; j < Tokens; ++j) {
            const device float4* v = (const device float4*)(x + ulong(routes[j] / RowStep) * Width + col);
            const float4 a = v[0], b = v[1];
            for (uint out = 0; out < Outputs; ++out) {
                const float4 l = float4(low[out]), h = float4(high[out]);
                float p = a.x * l.x + a.y * l.y + a.z * l.z + a.w * l.w;
                float q = b.x * h.x + b.y * h.y + b.z * h.z + b.w * h.w;
                sums[out][j] += (p + q) * scale[out];
            }
        }
    }
    for (uint out = 0; out < Outputs; ++out)
        for (uint j = 0; j < Tokens; ++j) dots[out][j] = simd_sum(sums[out][j]);
}

`

func zzDotsKernel(base *mlx.Kernel, name, dots string) *mlx.Kernel {
	spec := base.Spec()
	h := spec.Metal.Header
	i := strings.Index(h, zzDotsHead)
	j := strings.Index(h, "// Size the register tile to the run.")
	if i < 0 || j < i {
		panic("zzDotsKernel: nvfp4_dots not found")
	}
	h = h[:i] + dots + h[j:]
	return mlx.NewKernel(mlx.KernelSpec{Name: name, Inputs: spec.Inputs, Outputs: spec.Outputs,
		Metal: mlx.KernelSource{Header: h, Source: spec.Metal.Source}})
}

// zzRealIDs reads a forward's per-visit route IDs that TestRealRows dumped.
func zzRealIDs(rows int) [][]int32 {
	base := os.Getenv("ZZ_IDS")
	if base == "" {
		return nil
	}
	b, err := os.ReadFile(fmt.Sprintf("%s.%d.json", base, rows))
	if err != nil {
		return nil
	}
	var v [][]int32
	if json.Unmarshal(b, &v) != nil {
		return nil
	}
	return v
}

func TestZZPrefetch(t *testing.T) {
	if os.Getenv("ZZ_PF") == "" {
		t.Skip()
	}
	variants := []struct {
		name       string
		gate, down *mlx.Kernel
	}{
		{"stock", nvfp4MatrixGateUp, nvfp4MatrixDown},
		{"m3c8", zzMultiKernel(nvfp4MatrixGateUp, "zz_m3c8_gate", 3, 8), zzMultiKernel(nvfp4MatrixDown, "zz_m3c8_down", 3, 8)},
		{"m2c8", zzMultiKernel(nvfp4MatrixGateUp, "zz_m2c8_gate", 2, 8), zzMultiKernel(nvfp4MatrixDown, "zz_m2c8_down", 2, 8)},
		{"m1c8", zzMultiKernel(nvfp4MatrixGateUp, "zz_m1c8_gate", 1, 8), zzMultiKernel(nvfp4MatrixDown, "zz_m1c8_down", 1, 8)},
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(1, 2))
		const experts, topK, channels, width, maxProduct = 128, 8, 2304, 2304, 1536
		weight, scales := shortGatherBank(r, "nvfp4", experts, channels, width)
		dweight, dscales := shortGatherBank(r, "nvfp4", experts, channels, width/2)
		maxima := patternArray(mlx.DTypeFloat32, []int{experts}, 3, 0.25, 7, 17)
		denominator := mlx.FromValue(float32(2688)).Reshape(1)
		mlx.Eval(weight, scales, dweight, dscales, maxima, denominator)
		for _, rows := range []int{5, 8, 12, 16} {
			pool := map[int]int{1: 8, 5: 26, 8: 34, 12: 41, 16: 47}[rows]
			const L = 44
			type in struct{ x, xmax, ids, scores, d *mlx.Array }
			var ins []in
			uniq := 0
			for range L {
				values := make([]float32, rows*width)
				for i := range values {
					values[i] = float32(r.NormFloat64())
				}
				x, xmax := mlx.QuantizeNVFP4Activation4Over6(mlx.FromValues(values, rows, 1, 1, width).AsType(mlx.DTypeBFloat16), maxProduct)
				dv := make([]float32, rows*topK*width/2)
				for i := range dv {
					dv[i] = float32(r.NormFloat64())
				}
				d, _ := mlx.QuantizeNVFP4Activation4Over6(mlx.FromValues(dv, rows, topK, 1, width/2).AsType(mlx.DTypeBFloat16), maxProduct)
				raw, ids := zzPoolRoutes(r, rows, topK, experts, pool)
				if real := zzRealIDs(rows); real != nil {
					raw = real[len(ins)%len(real)]
					ids = mlx.FromValues(raw, rows, topK)
				}
				seen := map[int32]bool{}
				for _, e := range raw {
					seen[e] = true
				}
				uniq += len(seen)
				scores := patternArray(mlx.DTypeFloat32, []int{rows, topK}, 0.5, 0.05, 5, 11)
				mlx.Eval(x, xmax, ids, scores, d)
				ins = append(ins, in{x: x, xmax: xmax, ids: ids, scores: scores, d: d})
			}
			gbytes := float64(uniq) / L * float64(channels*width) * (0.5 + 1.0/16)
			timeIt := func(f func(v in) *mlx.Array) float64 {
				var ds []time.Duration
				for rep := 0; rep < 7; rep++ {
					mlx.Scoped(func() {
						st := time.Now()
						var outs []*mlx.Array
						for _, v := range ins {
							outs = append(outs, f(v))
						}
						mlx.Eval(outs...)
						ds = append(ds, time.Since(st))
					})
				}
				slices.Sort(ds)
				return ds[len(ds)/2].Seconds() * 1e6 / L
			}
			mk := func(g, d *mlx.Kernel) (func(v in) *mlx.Array, func(v in) *mlx.Array) {
				return func(v in) *mlx.Array {
						return newNVFP4ShortPlan(v.ids).projectX(v.x, weight, scales, g, true, v.xmax, maxima, denominator, v.scores, maxProduct)
					}, func(v in) *mlx.Array {
						return newNVFP4ShortPlan(v.ids).projectX(v.d, dweight, dscales, d, false, nil, nil, nil, nil, 0)
					}
			}
			sg, sd := mk(variants[0].gate, variants[0].down)
			type res struct{ g, d []float64 }
			results := make([]res, len(variants))
			exact := make([]bool, len(variants))
			for vi, vr := range variants {
				g, d := mk(vr.gate, vr.down)
				exact[vi] = true
				for i := range ins[:8] {
					mlx.Scoped(func() {
						if requireExact("g", g(ins[i]), sg(ins[i])) != nil || requireExact("d", d(ins[i]), sd(ins[i])) != nil {
							exact[vi] = false
						}
					})
				}
			}
			for round := 0; round < 5; round++ {
				for vi, vr := range variants {
					g, d := mk(vr.gate, vr.down)
					results[vi].g = append(results[vi].g, timeIt(g))
					results[vi].d = append(results[vi].d, timeIt(d))
				}
			}
			for vi, vr := range variants {
				slices.Sort(results[vi].g)
				slices.Sort(results[vi].d)
				tg, td := results[vi].g[2], results[vi].d[2]
				fmt.Printf("rows=%2d %-8s gate_up %.1f us (%.0f GB/s) [%.0f..%.0f] down %.1f us (%.0f GB/s) [%.0f..%.0f] exact=%v\n",
					rows, vr.name, tg, gbytes/tg/1e3, results[vi].g[0], results[vi].g[4], td, gbytes/2/td/1e3, results[vi].d[0], results[vi].d[4], exact[vi])
			}
		}
	})
}
