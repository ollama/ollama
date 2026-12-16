package inkling2

import (
	"sync"

	"github.com/ollama/ollama/mlx"
)

// A grouped NVFP4 product for prefill on GPUs without MLX's neural-accelerator
// kernels. MLX's sorted gather_qmm there uses 16 x 32 tiles with two SIMD
// groups; its dense GEMM on the same per-expert blocks runs about twice as
// fast. This kernel takes 64 x 64 tiles aligned to each expert's sorted rows,
// decodes the weight tile to FP16 in threadgroup memory (E2M1 times E4M3 is
// exact in FP16), converts the activations to FP16 (NVFP4 activations are
// exact there too) and accumulates FP16 products in FP32. It runs on M2-class
// GPUs (generation 14 and older), the only generation where it measured
// faster.
// groupedKernelRuns reports whether the grouped GEMM is the plan on this GPU
// generation: it measured faster only on M2-class GPUs.
func groupedKernelRuns(architecture string) bool {
	generation, _ := mlx.AppleGPU(architecture)
	return generation > 0 && generation <= 14
}

var groupedKernel = sync.OnceValue(func() bool {
	return groupedKernelRuns(mlx.KernelArchitecture())
})

// groupedTile is the row tile BM: a multiple of the 16 rows its TM = BM/16
// simdgroup 8x8 tiles cover (the xs[BM * LD] staging holds a tile).
const groupedTile = 64

// groupedBN is the column tile BN, a multiple of the 32 columns one
// WN = BN/32 SIMD group covers, at 2*BN threads per threadgroup.
const groupedBN = 64

// groupedPadX and groupedPadW pad the two threadgroup stagings into
// different bank strides (the row strides LD = BK + XPad and LDN = BN +
// WPad): without a pad the buffers share banks.
const (
	groupedPadX = 8
	groupedPadW = 8
)

// groupedBK is the K step: BK/16 = one uint32 word of 8 nibbles per
// thread, and BK/threads-per-row/4 = two vec4 activation loads per step.
const groupedBK = 16

// groupedTiles maps tile t to (expert, first row, end row) of sorted
// expert ids, one tile per 64 rows of each expert; unused tiles get -1.
var groupedTilesKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_grouped_tiles",
	Inputs:  []string{"ids", "rows"},
	Outputs: []string{"tiles"},
	Metal: mlx.KernelSource{Source: `
threadgroup int starts[Experts + 1];
threadgroup int firsts[Experts + 1];
const uint tid = thread_index_in_threadgroup;
const int count = rows;
for (uint e = tid; e <= Experts; e += Threads) {
    int lo = 0, hi = count;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (ids[mid] < int(e)) lo = mid + 1; else hi = mid;
    }
    starts[e] = lo;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
    int total = 0;
    for (uint e = 0; e < Experts; ++e) {
        firsts[e] = total;
        total += (starts[e + 1] - starts[e] + Tile - 1) / Tile;
    }
    firsts[Experts] = total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint e = tid; e < Experts; e += Threads) {
    int begin = starts[e], end = starts[e + 1];
    for (int t = firsts[e], row = begin; row < end; ++t, row += Tile) {
        tiles[3 * t] = int(e);
        tiles[3 * t + 1] = row;
        tiles[3 * t + 2] = min(row + Tile, end);
    }
}
// The table size follows rows at run time; a template would compile per length.
for (int t = firsts[Experts] + int(tid); t < count / Tile + int(Experts); t += Threads) {
    tiles[3 * t] = -1;
    tiles[3 * t + 1] = 0;
    tiles[3 * t + 2] = 0;
}
`},
})

var groupedGEMMKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_grouped_nvfp4_gemm",
	Inputs:  []string{"x", "packed", "scales", "tiles"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: e2m1Half2Decode + e4m3Decode, Source: `
constexpr uint Threads = 2 * BN, WN = BN / 32, LD = BK + XPad, LDN = BN + WPad, TPR = Threads / BM, XV = BK / TPR / 4, WW = BK / 16, TM = BM / 16;
threadgroup half xs[BM * LD];
threadgroup half ws[BK * LDN];
threadgroup float scratch[(Threads / 32) * 64];
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint t = threadgroup_position_in_grid.y;
const int expert = tiles[3 * t];
if (expert < 0) {
    return;
}
const uint row0 = uint(tiles[3 * t + 1]), row1 = uint(tiles[3 * t + 2]);
const uint n0 = threadgroup_position_in_grid.x * BN;
simdgroup_float8x8 acc[TM][4];
for (uint i = 0; i < TM; ++i) {
    for (uint j = 0; j < 4; ++j) {
        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
}
const uint sm = (sg / WN) * (BM / 2), sn = (sg % WN) * 32;
// Each thread stages BK / TPR activations of one row and BK / 16 words of one
// output channel (inside one 16-wide scale block) per step, prefetching the
// next step into registers.
const uint xr = tid / TPR, xc = (tid % TPR) * (BK / TPR);
const bool live = row0 + xr < row1;
const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + ulong(live ? row0 + xr : row0) * K + xc);
const uint wn = tid / 2, wk = (tid % 2) * (BK / 2);
const device uint* wv = packed + (ulong(expert) * N + n0 + wn) * (K / 8) + wk / 8;
const device uchar* sv = scales + (ulong(expert) * N + n0 + wn) * (K / 16) + wk / 16;
vec<T, 4> xq[XV];
uint words[WW];
for (uint v = 0; v < XV; ++v) {
    xq[v] = live ? xv[v] : vec<T, 4>(0);
}
for (uint q = 0; q < WW; ++q) {
    words[q] = wv[q];
}
uchar sbits = sv[0];
threadgroup half* xd = xs + xr * LD + xc;
threadgroup half* wd = ws + wk * LDN + wn;
for (uint k0 = 0; k0 < K; k0 += BK) {
    for (uint v = 0; v < XV; ++v) {
        *(threadgroup half4*)(xd + 4 * v) = half4(float4(xq[v]));
    }
    // Nibbles j and j + 4 sit 16 bits apart: one half2 conversion decodes
    // both, and the E4M3 scale multiplies exactly in FP16.
    const half scale = half(decode_e4m3(sbits));
    for (uint q = 0; q < WW; ++q) {
        half w8[8];
        for (uint j = 0; j < 4; ++j) {
            const uint s = words[q] >> (4 * j);
            const half2 pair = e2m1_half2(s) * scale;
            w8[j] = pair.x;
            w8[j + 4] = pair.y;
        }
        for (uint j = 0; j < 8; ++j) {
            wd[(8 * q + j) * LDN] = w8[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + BK < K) {
        const uint kn = k0 + BK;
        if (live) {
            for (uint v = 0; v < XV; ++v) {
                xq[v] = xv[kn / 4 + v];
            }
        }
        for (uint q = 0; q < WW; ++q) {
            words[q] = wv[kn / 8 + q];
        }
        sbits = sv[kn / 16];
    }
    for (uint kk = 0; kk < BK; kk += 8) {
        simdgroup_half8x8 a[TM], b[4];
        for (uint i = 0; i < 4; ++i) {
            if (i < TM) {
                simdgroup_load(a[i], xs + (sm + 8 * i) * LD + kk, LD);
            }
            simdgroup_load(b[i], ws + kk * LDN + sn + 8 * i, LDN);
        }
        for (uint i = 0; i < TM; ++i) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
threadgroup float* sc = scratch + sg * 64;
for (uint i = 0; i < TM; ++i) {
    const uint r = row0 + sm + 8 * i;
    if (r >= row1) {
        break;
    }
    for (uint j = 0; j < 4; ++j) {
        simdgroup_store(acc[i][j], sc, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            if (r + e / 8 < row1) {
                out[ulong(r + e / 8) * N + n0 + sn + 8 * j + e % 8] = OutT(sc[e]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
`},
})

// groupedTiles returns the tile table for sorted expert ids [routes].
func groupedTiles(ids *mlx.Array, experts int) *mlx.Array {
	tile := groupedTile
	routes := ids.Size()
	maxTiles := routes/tile + experts
	outs, ok := groupedTilesKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{ids.Reshape(routes).AsType(mlx.DTypeInt32), mlx.FromValue(routes)},
		Ints:        []mlx.KernelIntArg{{Name: "Experts", Value: experts}, {Name: "Threads", Value: 256}, {Name: "Tile", Value: tile}},
		Outputs:     []mlx.KernelOutput{{Name: "tiles", Shape: []int32{int32(maxTiles), 3}, DType: mlx.DTypeInt32}},
		Grid:        [3]int{256, 1, 1},
		ThreadGroup: [3]int{256, 1, 1},
	})
	if !ok {
		return nil
	}
	return outs[0]
}

// groupedGEMM computes x[r] . W[expert(r)]^T for NVFP4 weights packed
// [experts, n, k/8] with E4M3 scales [experts, n, k/16], x [routes, k] sorted by
// expert, tiles from groupedTiles. The output is [routes, n] in dtype.
func groupedGEMM(x, packed, scales, tiles *mlx.Array, dtype mlx.DType) *mlx.Array {
	if !mlx.MetalIsAvailable() || x == nil || tiles == nil || x.NumDims() != 2 || packed.NumDims() != 3 ||
		(x.DType() != mlx.DTypeFloat32 && x.DType() != mlx.DTypeBFloat16) {
		return nil
	}
	bm := groupedTile
	bk := groupedBK
	routes, k := x.Dim(0), x.Dim(1)
	n := packed.Dim(1)
	if k%bk != 0 || n%groupedBN != 0 || packed.Dim(2) != k/8 || scales.Dim(2) != k/16 {
		return nil
	}
	outs, ok := groupedGEMMKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, packed, scales, tiles},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: x.DType()}, {Name: "OutT", DType: dtype}},
		Ints: []mlx.KernelIntArg{
			{Name: "N", Value: n},
			{Name: "K", Value: k},
			{Name: "BK", Value: bk},
			{Name: "BM", Value: bm},
			{Name: "BN", Value: groupedBN},
			{Name: "XPad", Value: groupedPadX},
			{Name: "WPad", Value: groupedPadW},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{int32(routes), int32(n)}, DType: dtype}},
		Grid:        [3]int{2 * n, tiles.Dim(0), 1},
		ThreadGroup: [3]int{2 * groupedBN, 1, 1},
	})
	if !ok {
		return nil
	}
	return outs[0]
}

// groupedDType is the activation dtype for the sorted (prefill) expert
// products. The NVFP4 and MXFP8 activations are exact in BF16 and FP32, so
// the dtype only sets the products' tile arithmetic and output rounding.
// BF16: the grouped kernel's output rounding, and MLX's BF16 sorted products
// beat its FP32 ones once the grouped kernel exists on M2 (FP32 was -7%
// prefill through MLX products before it; the grouped kernel is faster still).
func groupedDType() mlx.DType {
	return mlx.DTypeBFloat16
}
