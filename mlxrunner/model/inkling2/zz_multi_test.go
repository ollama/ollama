package inkling2

// Local probe (not for upstream): a vector tile for runs of three or more
// routes that splits a run's routes over the threadgroup's simdgroups and
// reuses each activation load over eight output channels.

import (
	"strings"

	"github.com/ollama/ollama/mlx"
)

const zzMultiHeader = `
template <uint Tokens, uint Columns, uint Width, uint RowStep, uint E4M3Table, uint Chunk>
inline void nvfp4_multi_dots(const device float* x, const device uint* packed, const device uchar* scales,
                             thread const uint (&routes)[Chunk], uint first, uint lane,
                             thread float (&dots)[Columns][4]) {
    float sums[Columns][Tokens] = {};
    const device float* rows[Tokens];
    for (uint j = 0; j < Tokens; ++j) rows[j] = x + ulong(pick_route(routes, first + j) / RowStep) * Width;
    for (uint col = lane * 8; col < Width; col += 256) {
        float4 left[Tokens], right[Tokens];
        for (uint j = 0; j < Tokens; ++j) {
            const device float4* v = (const device float4*)(rows[j] + col);
            left[j] = v[0];
            right[j] = v[1];
        }
        for (uint out = 0; out < Columns; ++out) {
            uint word = packed[out * (Width / 8) + col / 8];
            float scale = e4m3<E4M3Table>(scales[out * (Width / 16) + col / 16]);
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
    for (uint out = 0; out < Columns; ++out)
        for (uint j = 0; j < Tokens; ++j) dots[out][j] = simd_sum(sums[out][j]);
}

template <uint Tokens, uint Columns, uint Width, uint RowStep, uint E4M3Table, uint Chunk>
inline void multi_dots(uint n, const device float* x, const device uint* weight, const device uchar* scales, ulong row,
                       thread const uint (&routes)[Chunk], uint first, uint lane, thread float (&dots)[Columns][4]) {
    if (n == Tokens) {
        nvfp4_multi_dots<Tokens, Columns, Width, RowStep, E4M3Table, Chunk>(x, weight + row * (Width / 8),
            scales + row * (Width / 16), routes, first, lane, dots);
    } else if constexpr (Tokens > 1) {
        multi_dots<Tokens - 1, Columns, Width, RowStep, E4M3Table, Chunk>(n, x, weight, scales, row, routes, first, lane, dots);
    }
}
`

const zzMultiBlock = `if (count >= MULTI_MIN && count <= SparseSlots) {
    constexpr uint C = MULTI_COLUMNS, colGroups = DispatchChannels / C;
    const uint T = count <= 4 ? 2 : 4;
    const uint tokGroups = (count + T - 1) / T;
    uint owners[SparseSlots];
    for (uint j = 0; j < SparseSlots; ++j) owners[j] = route_table[meta + 1 + j];
    const uint lane = thread_index_in_simdgroup;
#if FUSED_GATE
    const float denom = denominator[0] * float(MaxProduct);
    const float gateCap = as_type<float>(GateCapBits), upCap = as_type<float>(UpCapBits);
#endif
    for (uint item = sg; item < colGroups * tokGroups; item += 4) {
        const uint cg = item % colGroups, t0 = item / colGroups * T;
        const uint col0 = channel + cg * C, n = min(T, count - t0);
        float dots[C][4];
        multi_dots<4, C, Width, RowStep, 1, SparseSlots>(n, x, weight, scales, ulong(expert) * Channels + col0,
                                                         owners, t0, lane, dots);
#if FUSED_GATE
        if (lane < (C / 2) * n) {
            const uint pair = lane % (C / 2), j = lane / (C / 2);
            const uint owner = pick_route(owners, t0 + j);
            const float scale = (xmax[owner / XmaxStride] * maxima[expert]) / denom;
            const float value = expert_swiglu(pick_dot(dots, 2 * pair, j), pick_dot(dots, 2 * pair + 1, j),
                scale, scores[owner], gateCap, upCap);
            out[owner * (Channels / 2) + col0 / 2 + pair] = bfloat(value);
        }
#else
        if (lane < C * n) {
            const uint component = lane % C, j = lane / C;
            const uint owner = pick_route(owners, t0 + j);
            out[owner * Channels + col0 + component] = pick_dot(dots, component, j);
        }
#endif
    }
    return;
}
`

func zzMultiKernel(base *mlx.Kernel, name string, minCount, columns int) *mlx.Kernel {
	spec := base.Spec()
	const anchor = "constexpr uint sparseSlots = SparseSlots;\n"
	if !strings.Contains(spec.Metal.Source, anchor) {
		panic("zzMultiKernel: anchor")
	}
	defs := "#define MULTI_MIN " + itoa(minCount) + "\n#define MULTI_COLUMNS " + itoa(columns) + "\n"
	src := strings.Replace(spec.Metal.Source, anchor, anchor+zzMultiBlock, 1)
	return mlx.NewKernel(mlx.KernelSpec{Name: name, Inputs: spec.Inputs, Outputs: spec.Outputs,
		Metal: mlx.KernelSource{Header: spec.Metal.Header + defs + zzMultiHeader, Source: src}})
}

func itoa(n int) string {
	if n < 10 {
		return string(rune('0' + n))
	}
	return itoa(n/10) + string(rune('0'+n%10))
}
