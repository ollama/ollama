package inkling2

// The expert gathers' weight and scale decoders. Each returns exactly the
// values of the bit-level decode (signed zeros included), so products, sums
// and logits do not depend on which one a device runs.

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// e2m1Half2Decode decodes the E2M1 nibble pairs of one packed word, bits 4k
// and 4k+16, in a single half2 conversion. The gathers and the grouped GEMM
// share it.
const e2m1Half2Decode = `inline half2 e2m1_half2(uint t) {
    return as_type<half2>(((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9)) * 16384.0h;
}
`

// e4m3Decode decodes an E4M3 byte as GatherQMM does.
const e4m3Decode = `inline float decode_e4m3(uchar bits) {
    uint magnitude = bits & 127u;
    ushort sign = ushort(bits & 128u) << 8;
    if (magnitude == 127u) return float(as_type<half>(ushort(sign | 0x7f80u)));
    return float(as_type<half>(ushort(sign | (magnitude << 7)))) * 256.0f;
}
`

// e4m3Lookup reads E4M3 bytes from a constant table when Table is set, which
// pays only on M5-class GPUs: before M5 the divergent constant reads
// serialize. The table uses NAN, so it follows the metal_stdlib include.
var e4m3Lookup = e4m3Values() + `
template <uint Table>
inline float e4m3(uchar bits) {
    if constexpr (Table != 0) {
        return e4m3_values[bits];
    } else {
        return decode_e4m3(bits);
    }
}
`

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
