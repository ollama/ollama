package inkling2

// Local probe (not for upstream): ZZ_HX=1 times the short plan's NVFP4
// expert projections reading FP32 against FP16 activations, which hold the
// 4-over-6 reconstructions exactly.

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func zzHalfHeader(h string) string {
	for _, r := range [][2]string{
		{"inline void nvfp4_dots(const device float* x,", "inline void nvfp4_dots(const device half* x,"},
		{"const device float4* v = (const device float4*)(x + ulong(routes[j] / RowStep) * Width + col);\n            left[j] = v[0];\n            right[j] = v[1];",
			"const device half4* v = (const device half4*)(x + ulong(routes[j] / RowStep) * Width + col);\n            left[j] = float4(v[0]);\n            right[j] = float4(v[1]);"},
		{"inline void gather_dots(uint count, const device float* x, const device uint* weight,", "inline void gather_dots(uint count, const device half* x, const device uint* weight,"},
	} {
		if !strings.Contains(h, r[0]) {
			panic("zzHalfHeader: missing " + r[0][:40])
		}
		h = strings.Replace(h, r[0], r[1], 1)
	}
	return h
}

func zzHalfKernel(base *mlx.Kernel, name string) *mlx.Kernel {
	spec := base.Spec()
	src := strings.Replace(spec.Metal.Source, "const device float *src = x +", "const device half *src = x +", 1)
	return mlx.NewKernel(mlx.KernelSpec{Name: name, Inputs: spec.Inputs, Outputs: spec.Outputs,
		Metal: mlx.KernelSource{Header: zzHalfHeader(spec.Metal.Header), Source: src}})
}

var (
	zzHalfGateUp = zzHalfKernel(nvfp4MatrixGateUp, "zz_half_gate_up")
	zzHalfDown   = zzHalfKernel(nvfp4MatrixDown, "zz_half_down")
)

func TestZZHalfX(t *testing.T) {
	if os.Getenv("ZZ_HX") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(1, 2))
		const experts, topK, channels, width, maxProduct = 128, 8, 2304, 2304, 1536
		weight, scales := shortGatherBank(r, "nvfp4", experts, channels, width)
		dweight, dscales := shortGatherBank(r, "nvfp4", experts, channels, width/2)
		maxima := patternArray(mlx.DTypeFloat32, []int{experts}, 3, 0.25, 7, 17)
		denominator := mlx.FromValue(float32(2688)).Reshape(1)
		mlx.Eval(weight, scales, dweight, dscales, maxima, denominator)
		rowList := []int{8, 16}
		if v := os.Getenv("ZZ_GB_ROWS"); v != "" {
			rowList = nil
			for _, f := range strings.Split(v, ",") {
				n, _ := strconv.Atoi(f)
				rowList = append(rowList, n)
			}
		}
		for _, rows := range rowList {
			pool := map[int]int{5: 26, 8: 34, 12: 41, 16: 47}[rows]
			const L = 44
			type in struct{ x, hx, xmax, ids, scores, d, hd *mlx.Array }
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
				seen := map[int32]bool{}
				for _, e := range raw {
					seen[e] = true
				}
				uniq += len(seen)
				scores := patternArray(mlx.DTypeFloat32, []int{rows, topK}, 0.5, 0.05, 5, 11)
				hx, hd := x.AsType(mlx.DTypeFloat16), d.AsType(mlx.DTypeFloat16)
				mlx.Eval(x, hx, xmax, ids, scores, d, hd)
				ins = append(ins, in{x: x, hx: hx, xmax: xmax, ids: ids, scores: scores, d: d, hd: hd})
			}
			gbytes := float64(uniq) / L * float64(channels*width) * (0.5 + 1.0/16)
			timeIt := func(f func(v in) *mlx.Array) float64 {
				var ds []time.Duration
				for rep := 0; rep < 15; rep++ {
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
			gate := func(v in) *mlx.Array {
				return newNVFP4ShortPlan(v.ids).GateUp(v.x, weight, scales, v.xmax, maxima, denominator, v.scores, 4, 25, maxProduct)
			}
			down := func(v in) *mlx.Array {
				return newNVFP4ShortPlan(v.ids).Down(v.d, dweight, dscales)
			}
			hgate := func(v in) *mlx.Array {
				p := newNVFP4ShortPlan(v.ids)
				return p.projectX(v.hx, weight, scales, zzHalfGateUp, true, v.xmax, maxima, denominator, v.scores, maxProduct)
			}
			hdown := func(v in) *mlx.Array {
				p := newNVFP4ShortPlan(v.ids)
				return p.projectX(v.hd, dweight, dscales, zzHalfDown, false, nil, nil, nil, nil, 0)
			}
			for i := range ins {
				mlx.Scoped(func() {
					if err := requireExact("half gate", hgate(ins[i]), gate(ins[i])); err != nil {
						t.Fatal(err)
					}
					if err := requireExact("half down", hdown(ins[i]), down(ins[i])); err != nil {
						t.Fatal(err)
					}
				})
			}
			for range 2 {
				tg, th := timeIt(gate), timeIt(hgate)
				td, thd := timeIt(down), timeIt(hdown)
				fmt.Printf("rows=%d gate_up f32 %.1f us (%.0f GB/s) f16 %.1f us (%.0f GB/s) | down f32 %.1f us (%.0f GB/s) f16 %.1f us (%.0f GB/s)\n",
					rows, tg, gbytes/tg/1e3, th, gbytes/th/1e3, td, gbytes/2/td/1e3, thd, gbytes/2/thd/1e3)
			}
		}
	})
}

func (p *nvfp4ExpertPlan) projectX(x, weight, scales *mlx.Array, k *mlx.Kernel, gate bool, xmax, maxima, denominator, scores *mlx.Array, maxProduct int) *mlx.Array {
	rows, topK := p.indices.Dim(0), p.indices.Dim(1)
	if gate {
		return p.project(x, weight, scales, k, 1, 2304, topK, p.gateUpChannels,
			[]*mlx.Array{xmax, maxima, denominator.Reshape(1), scores}, []mlx.KernelIntArg{
				{Name: "XmaxStride", Value: topK},
				{Name: "MaxProduct", Value: maxProduct},
				{Name: "GateCapBits", Value: int(math.Float32bits(4))},
				{Name: "UpCapBits", Value: int(math.Float32bits(25))},
			}, mlx.KernelOutput{Name: "inkling_expert_gated", Shape: []int32{int32(rows * topK), 1152}, DType: mlx.DTypeBFloat16})
	}
	return p.project(x, weight, scales, k, topK, 1152, 1, p.downChannels, nil, nil,
		mlx.KernelOutput{Name: "inkling_expert_down", Shape: []int32{int32(rows), int32(topK), 1, 2304}, DType: mlx.DTypeFloat32})
}
