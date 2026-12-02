package inkling2

// Cheaper weight decode in the NVFP4 and MXFP8 short gathers. Every variant
// produces exactly the values the stock decode does (signed zeros included),
// so products and sums, and the logits, are unchanged; only the decode
// instructions move.
//
// The plan is measured per GPU generation: the paired half2 E2M1 decode
// everywhere; the E2M1/E4M3 constant tables only on M5-class GPUs (divergent
// constant reads serialize on M2 Ultra).

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"

	"github.com/ollama/ollama/mlx"
)

const e2m1Decode = `            for (uint k = 0; k < 4; ++k) {
                low[k] = decode_e2m1(word >> (4 * k));
                high[k] = decode_e2m1(word >> (4 * k + 16));
            }`

// The shared Metal decoders: the E2M1 nibble pairs of one packed word in a
// single half2 conversion, and the E4M3 scale byte as decode_e4m3's exact
// values. The gathers and the grouped GEMM embed the same source.
const e2m1Half2Decode = `inline half2 e2m1_half2(uint t) {
    return as_type<half2>(((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9)) * 16384.0h;
}
`

const e4m3Decode = `inline float e4m3_decode(uchar bits) {
    uint magnitude = bits & 127u;
    ushort sign = ushort(bits & 128u) << 8;
    if (magnitude == 127u) return float(as_type<half>(ushort(sign | 0x7f80u)));
    return float(as_type<half>(ushort(sign | (magnitude << 7)))) * 256.0f;
}
`

const e2m1Half2 = `            for (uint k = 0; k < 4; ++k) {
                const float2 pair = float2(e2m1_half2(word >> (4 * k)));
                low[k] = pair.x;
                high[k] = pair.y;
            }`

const (
	scaleDecode = "float scale = decode_e4m3(scales[out * (Width / 16) + col / 16]);"
	scaleLookup = "float scale = e4m3_values[scales[out * (Width / 16) + col / 16]];"
	metalUsing  = "using namespace metal;\n"
)

// e4m3Values is the Metal table of every E4M3 byte as decode_e4m3 returns it.
func e4m3Values() string {
	var b strings.Builder
	b.WriteString("constant float e4m3_values[256] = {")
	for i := range 256 {
		magnitude := i & 127
		if magnitude == 127 {
			b.WriteString("NAN,")
			continue
		}
		exp, mant := magnitude>>3, magnitude&7
		var v float64
		if exp == 0 {
			v = float64(mant) / 8 * math.Ldexp(1, -6)
		} else {
			v = (1 + float64(mant)/8) * math.Ldexp(1, exp-7)
		}
		if i&128 != 0 {
			if v == 0 {
				b.WriteString("-0.0f,")
				continue
			}
			v = -v
		}
		literal := strconv.FormatFloat(v, 'g', -1, 32)
		if !strings.ContainsAny(literal, ".e") {
			literal += ".0"
		}
		fmt.Fprintf(&b, "%sf,", literal)
	}
	b.WriteString("};\n")
	return b.String()
}

// replaceOnce replaces from in header once, and panics if it is missing:
// the stock kernel source changed under the decode plan.
func replaceOnce(name, header, from, to string) string {
	if !strings.Contains(header, from) {
		panic("inkling2: " + name + " has no " + strings.TrimSpace(strings.SplitN(from, "\n", 2)[0]))
	}
	return strings.Replace(header, from, to, 1)
}

// nvfp4Variant returns k with the paired half2 E2M1 decode and, on M5-class
// GPUs, the E4M3 scale table, or k itself.
func nvfp4Variant(k *mlx.Kernel, scaleLUT bool) *mlx.Kernel {
	spec := k.Spec()
	header, suffix := spec.Metal.Header, ""
	header = replaceOnce(spec.Name, header, e2m1Decode, e2m1Half2)
	header = replaceOnce(spec.Name, header, metalUsing, metalUsing+e2m1Half2Decode)
	suffix += "_half2"
	if scaleLUT {
		header = replaceOnce(spec.Name, header, scaleDecode, scaleLookup)
		// The E4M3 table uses NAN, so it goes after the metal_stdlib include.
		header = replaceOnce(spec.Name, header, metalUsing, metalUsing+e4m3Values())
		suffix += "_slut"
	}
	return variantKernel(k, header, suffix)
}

// variantKernel rebuilds k with the given Metal header and name suffix; the
// decode variants substitute header snippets and keep the source and
// signature.
func variantKernel(k *mlx.Kernel, header, suffix string) *mlx.Kernel {
	spec := k.Spec()
	return mlx.NewKernel(mlx.KernelSpec{
		Name:    spec.Name + suffix,
		Inputs:  spec.Inputs,
		Outputs: spec.Outputs,
		Metal:   mlx.KernelSource{Source: spec.Metal.Source, Header: header},
	})
}

// mxfp8Variant returns the MXFP8 gather with table weight decode on
// M5-class GPUs, or k itself.
func mxfp8Variant(k *mlx.Kernel, lut bool) *mlx.Kernel {
	if !lut {
		return k
	}
	spec := k.Spec()
	header := spec.Metal.Header
	for _, r := range [][2]string{
		{"decode_e4m3(uchar(bits.x >> (8 * i)))", "e4m3_values[(bits.x >> (8 * i)) & 0xffu]"},
		{"decode_e4m3(uchar(bits.y >> (8 * i)))", "e4m3_values[(bits.y >> (8 * i)) & 0xffu]"},
		{"decode_e4m3(uchar(bits >> (8 * i)))", "e4m3_values[(bits >> (8 * i)) & 0xffu]"},
	} {
		if !strings.Contains(header, r[0]) {
			panic("inkling2: " + spec.Name + " has no " + r[0])
		}
		header = strings.ReplaceAll(header, r[0], r[1])
	}
	header = replaceOnce(spec.Name, header, metalUsing, metalUsing+e4m3Values())
	return variantKernel(k, header, "_lut")
}

// shortGatherVariants holds the decode variants the per-generation plan picks
// and their route-table derivatives, chosen on first use, after the device
// is known.
type shortGatherVariants struct {
	nvfp4, nvfp4Table   *mlx.Kernel
	swiglu, swigluTable *mlx.Kernel
	mxfp8, mxfp8Table   *mlx.Kernel
}

var gatherDecodeVariants = sync.OnceValue(func() shortGatherVariants {
	scaleLUT := false
	if generation, _ := mlx.AppleGPU(mlx.KernelArchitecture()); generation >= 17 {
		// M5-class: the divergent constant reads of the tables serialize
		// before M5.
		scaleLUT = true
	}
	nvfp4 := nvfp4Variant(shortGatherNVFP4, scaleLUT)
	swiglu := nvfp4Variant(shortGatherNVFP4SwiGLUKernel, scaleLUT)
	mxfp8 := mxfp8Variant(shortGatherMXFP8, scaleLUT)
	return shortGatherVariants{
		nvfp4:       nvfp4,
		nvfp4Table:  newShortGatherTableKernel(nvfp4, shortGatherPrefix+shortGatherTableRun+shortGatherSuffix),
		swiglu:      swiglu,
		swigluTable: newShortGatherTableKernel(swiglu, shortGatherSwiGLUPrefix+shortGatherTableRun+shortGatherSwiGLUSuffix),
		mxfp8:       mxfp8,
		mxfp8Table:  newShortGatherTableKernel(mxfp8, shortGatherPrefix+shortGatherTableRun+shortGatherSuffix),
	}
})
