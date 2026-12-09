package qwen4_exp

import (
	"cmp"
	"fmt"
	"slices"
	"sync"

	"github.com/ollama/ollama/mlx"
)

// mxfp8RowsMaxRows is the most activation rows mxfp8Rows takes: every row's
// sums stay in registers while the weight streams once.
const mxfp8RowsMaxRows = 8

// The row kernels' launch geometry: a SIMD group covers channels outputs and
// a threadgroup of simdgroups covers eight of the concatenated channels.
// Channels stays at 2 so each lane's row accumulators (acc[Rows][Channels]
// in the kernel) hold 8x2 floats, and simdgroups at 4 so a threadgroup is
// the 128 threads of four SIMD groups.
const (
	mxfp8RowsChannels   = 2
	mxfp8RowsSimdgroups = 4
)

// mxfp8Rows multiplies x [rows, inputs] in BF16, rows at most
// mxfp8RowsMaxRows and inputs a multiple of 512, by an MXFP8 weight
// [outputs, inputs/4] with E8M0 block scales, reading each weight byte once
// for all rows: a SIMD group serves channels outputs for every row, lane l
// covering inputs [16 l, 16 l + 16) of each 512-wide step. It returns [rows,
// outputs] in BF16, or nil when the kernel cannot take the inputs.
func mxfp8Rows(x, weight, scales *mlx.Array, channels, simdgroups int) *mlx.Array {
	rows := mxfp8ProjectionShape(x, weight, scales, mxfp8RowsMaxRows, 512)
	if rows == 0 {
		return nil
	}
	inputs, outputs := x.Dim(x.NumDims()-1), weight.Dim(0)
	if channels < 1 || simdgroups < 1 || simdgroups > 32 {
		return nil
	}
	perGroup := channels * simdgroups
	groups := (outputs + perGroup - 1) / perGroup
	out, ok := mxfp8RowsKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, scales},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: rows},
			{Name: "Inputs", Value: inputs},
			{Name: "Outputs", Value: outputs},
			{Name: "Channels", Value: channels},
			{Name: "Simdgroups", Value: simdgroups},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: kernelTailShape(x, outputs), DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{groups * 32 * simdgroups, 1, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var mxfp8RowsKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_mxfp8_rows",
	Inputs:  []string{"x", "weight", "scales"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: mxfp8DecodeMetal + nvfp4DecodeMetal, Source: `
constexpr uint Words = Inputs / 4;
constexpr uint Blocks = Inputs / 32;
uint lane = thread_index_in_simdgroup;
uint first = (threadgroup_position_in_grid.x * Simdgroups + simdgroup_index_in_threadgroup) * Channels;
const device uint* wrow[Channels];
const device uchar* srow[Channels];
#pragma unroll
for (uint c = 0; c < Channels; ++c) {
    uint n = min(first + c, uint(Outputs - 1));
    wrow[c] = weight + size_t(n) * Words + lane * 4;
    srow[c] = scales + size_t(n) * Blocks + lane / 2;
}
const device uint* xin = (const device uint*)x + lane * 8;
float acc[Rows][Channels];
#pragma unroll
for (uint r = 0; r < Rows; ++r) {
#pragma unroll
    for (uint c = 0; c < Channels; ++c) {
        acc[r][c] = 0.0f;
    }
}
for (uint step = 0; step < Inputs / 512; ++step) {
    uint4 wv[Channels];
    float sc[Channels];
#pragma unroll
    for (uint c = 0; c < Channels; ++c) {
        wv[c] = *(const device uint4*)(wrow[c] + step * 128);
        sc[c] = as_type<float>(uint(srow[c][step * 16]) << 23) * 256.0f;
    }
#pragma unroll
    for (uint sub = 0; sub < 4; ++sub) {
        float4 w4[Channels];
#pragma unroll
        for (uint c = 0; c < Channels; ++c) {
            w4[c] = e4m3_word(wv[c][sub]) * sc[c];
        }
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            uint2 xp = *(const device uint2*)(xin + size_t(r) * (Inputs / 2) + step * 256 + sub * 2);
            float4 xv = float4(bf16_low(xp.x), bf16_high(xp.x), bf16_low(xp.y), bf16_high(xp.y));
#pragma unroll
            for (uint c = 0; c < Channels; ++c) {
                acc[r][c] += dot(xv, w4[c]);
            }
        }
    }
}
#pragma unroll
for (uint r = 0; r < Rows; ++r) {
#pragma unroll
    for (uint c = 0; c < Channels; ++c) {
        float v = simd_sum(acc[r][c]);
        if (lane == 0 && first + c < Outputs) {
            out[r * Outputs + first + c] = T(v);
        }
    }
}
`},
})

// mxfp8RowsSlot is one weight of a multi-output rows launch writing the
// columns [Column, Column + outputs) of output buffer Out: either an MXFP8
// [outputs, inputs/4] Weight with [outputs, inputs/32] Scales, or an
// unquantized BF16 [outputs, inputs] Weight with nil Scales.
type mxfp8RowsSlot struct {
	Weight, Scales *mlx.Array
	Out, Column    int
}

// mxfp8RowsDummyScales binds the scales argument of BF16 slots, whose
// channels never read it: a full scale row, because the fast kernel API puts
// scalar-sized inputs in Metal's constant address space, which the kernel's
// device pointers cannot take. The holder outlives the function scope of the
// first launch that created the array — the runner builds each forward's
// graph in a scope that frees it, and a freed array fails every later
// launch's input vector, disabling the kernel for the process.
var (
	mxfp8RowsDummyScalesHolder = mlx.NewScope()
	mxfp8RowsDummyScales       = sync.OnceValue(func() *mlx.Array {
		scales := mlx.Zeros(mlx.DTypeUint8, 1, 64)
		mxfp8RowsDummyScalesHolder.Attach(scales)
		return scales
	})
)

// mxfp8MultiRows multiplies x [rows, inputs] in BF16, rows at most
// mxfp8RowsMaxRows and inputs a multiple of 512, by up to four weights
// sharing inputs, MXFP8 or unquantized BF16, in one launch that reads every
// weight byte once for all rows: the grid spans the weights' concatenated
// output channels, a SIMD group serving channels of them, lane l covering
// inputs [16 l, 16 l + 16) of each 512-wide step, and every channel finding
// its weight, scales and output position through the per-slot table. Slots
// must tile their output buffers, with buffer indices starting at 0 without
// gaps. It returns one array [rows, buffer width] per distinct output buffer,
// in index order, or nil when the kernel cannot take the inputs.
func mxfp8MultiRows(x *mlx.Array, slots []mxfp8RowsSlot, channels, simdgroups int) []*mlx.Array {
	if !mlx.MetalIsAvailable() || x.NumDims() != 2 || x.DType() != mlx.DTypeBFloat16 ||
		len(slots) < 1 || len(slots) > 4 || channels < 1 || simdgroups < 1 || simdgroups > 32 {
		return nil
	}
	rows, inputs := x.Dim(0), x.Dim(1)
	if rows < 1 || rows > mxfp8RowsMaxRows || inputs%512 != 0 {
		return nil
	}
	kinds := make([]int, 4)
	type span struct{ start, end int }
	perBuffer := make([][]span, 4)
	total, buffers := 0, 0
	for i := range slots {
		s := &slots[i]
		if s.Out < 0 || s.Out > 3 || s.Column < 0 || s.Weight.NumDims() != 2 || s.Weight.Dim(0) < 1 {
			return nil
		}
		switch s.Weight.DType() {
		case mlx.DTypeUint32: // MXFP8 codes.
			if s.Scales.NumDims() != 2 || s.Scales.DType() != mlx.DTypeUint8 ||
				s.Weight.Dim(1) != inputs/4 || s.Scales.Dim(0) != s.Weight.Dim(0) || s.Scales.Dim(1) != inputs/32 {
				return nil
			}
		case mlx.DTypeBFloat16: // Unquantized weights.
			if s.Scales != nil || s.Weight.Dim(1) != inputs {
				return nil
			}
		default:
			return nil
		}
		kinds[i] = map[mlx.DType]int{mlx.DTypeUint32: 0, mlx.DTypeBFloat16: 1}[s.Weight.DType()]
		total += s.Weight.Dim(0)
		buffers = max(buffers, s.Out+1)
		perBuffer[s.Out] = append(perBuffer[s.Out], span{s.Column, s.Column + s.Weight.Dim(0)})
	}
	widths := make([]int, 4)
	for b := range perBuffer {
		slices.SortFunc(perBuffer[b], func(a, c span) int { return cmp.Compare(a.start, c.start) })
		end := 0
		for _, iv := range perBuffer[b] {
			if iv.start != end {
				return nil
			}
			end = iv.end
		}
		widths[b] = end
	}
	for b := range buffers {
		if widths[b] == 0 {
			return nil
		}
	}
	padded := make([]mxfp8RowsSlot, 4)
	copy(padded, slots)
	for i := len(slots); i < 4; i++ {
		// Unused slots bind the first weight: their zero outputs keep the
		// kernel's table entries unreachable.
		padded[i] = mxfp8RowsSlot{Weight: slots[0].Weight, Scales: slots[0].Scales}
	}
	ins := []*mlx.Array{x}
	for i := range padded {
		scales := padded[i].Scales
		if padded[i].Weight.DType() == mlx.DTypeBFloat16 {
			scales = mxfp8RowsDummyScales()
		}
		ins = append(ins, padded[i].Weight, scales)
	}
	ints := []mlx.KernelIntArg{
		{Name: "Rows", Value: rows},
		{Name: "Inputs", Value: inputs},
		{Name: "Channels", Value: channels},
		{Name: "Simdgroups", Value: simdgroups},
	}
	for i := range padded {
		out, kind := 0, kinds[0]
		if i < len(slots) {
			out, kind = slots[i].Weight.Dim(0), kinds[i]
		}
		ints = append(ints,
			mlx.KernelIntArg{Name: fmt.Sprintf("Out%d", i), Value: out},
			mlx.KernelIntArg{Name: fmt.Sprintf("Buf%d", i), Value: padded[i].Out},
			mlx.KernelIntArg{Name: fmt.Sprintf("Col%d", i), Value: padded[i].Column},
			mlx.KernelIntArg{Name: fmt.Sprintf("Kind%d", i), Value: kind},
		)
	}
	outputs := make([]mlx.KernelOutput, 4)
	for j := range outputs {
		width := widths[j]
		if j >= buffers {
			width = 1
		}
		outputs[j] = mlx.KernelOutput{Name: fmt.Sprintf("out%d", j), Shape: []int32{int32(rows), int32(width)}, DType: mlx.DTypeBFloat16}
	}
	groups := (total + channels*simdgroups - 1) / (channels * simdgroups)
	out, ok := mxfp8RowsMultiKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      ins,
		DTypes:      []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints:        ints,
		Outputs:     outputs,
		Grid:        [3]int{groups * 32 * simdgroups, 1, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[:buffers]
}

// projectMulti runs one multi-output rows launch over slots when x is a single
// row and every slot's weight qualifies, or returns nil when the caller must
// project per weight. Above one row MLX's own BF16 kernels serve the BF16
// projections faster.
func projectMulti(x *mlx.Array, slots [4]*mxfp8RowsSlot) []*mlx.Array {
	for _, s := range slots {
		if s == nil || x.Size() != x.Dim(x.NumDims()-1) {
			return nil
		}
	}
	return mxfp8MultiProject(x, []mxfp8RowsSlot{*slots[0], *slots[1], *slots[2], *slots[3]})
}

// mxfp8MultiProject multiplies x [..., inputs] in BF16, its leading dims
// flattening to at most mxfp8RowsMaxRows rows, by every slot's weight in one
// rows launch, returning each output buffer with x's leading dims and the
// buffer's width as its last axis. It returns nil when the launch cannot take
// the inputs.
func mxfp8MultiProject(x *mlx.Array, slots []mxfp8RowsSlot) []*mlx.Array {
	dims := x.Dims()
	if len(dims) < 1 || len(dims) > 3 || x.DType() != mlx.DTypeBFloat16 {
		return nil
	}
	inputs := dims[len(dims)-1]
	rows := x.Size() / inputs
	outs := mxfp8MultiRows(x.Reshape(rows, inputs), slots, mxfp8RowsChannels, mxfp8RowsSimdgroups)
	if outs == nil {
		return nil
	}
	for i, out := range outs {
		outs[i] = out.Reshape(append(dims[:len(dims)-1:len(dims)-1], out.Dim(1))...)
	}
	return outs
}

var mxfp8RowsMultiKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_mxfp8_rows_multi",
	Inputs:  []string{"x", "w0", "s0", "w1", "s1", "w2", "s2", "w3", "s3"},
	Outputs: []string{"out0", "out1", "out2", "out3"},
	Metal: mlx.KernelSource{Header: mxfp8DecodeMetal + nvfp4DecodeMetal, Source: `
constexpr uint Words = Inputs / 4;
constexpr uint Blocks = Inputs / 32;
// Slot i covers the concatenated channels [Base_i, Base_i + Out_i), writing
// column Col_i + channel of the buffer Buf_i, whose row stride is its width.
// Kind_i 0 reads MXFP8 codes with block scales, 1 reads unquantized BF16.
constexpr uint Base1 = Out0;
constexpr uint Base2 = Out0 + Out1;
constexpr uint Base3 = Out0 + Out1 + Out2;
constexpr uint Total = Base3 + Out3;
constexpr uint Width0 = (Buf0 == 0 ? Out0 : 0) + (Buf1 == 0 ? Out1 : 0) + (Buf2 == 0 ? Out2 : 0) + (Buf3 == 0 ? Out3 : 0);
constexpr uint Width1 = (Buf0 == 1 ? Out0 : 0) + (Buf1 == 1 ? Out1 : 0) + (Buf2 == 1 ? Out2 : 0) + (Buf3 == 1 ? Out3 : 0);
constexpr uint Width2 = (Buf0 == 2 ? Out0 : 0) + (Buf1 == 2 ? Out1 : 0) + (Buf2 == 2 ? Out2 : 0) + (Buf3 == 2 ? Out3 : 0);
constexpr uint Width3 = (Buf0 == 3 ? Out0 : 0) + (Buf1 == 3 ? Out1 : 0) + (Buf2 == 3 ? Out2 : 0) + (Buf3 == 3 ? Out3 : 0);
uint lane = thread_index_in_simdgroup;
uint first = (threadgroup_position_in_grid.x * Simdgroups + simdgroup_index_in_threadgroup) * Channels;
const device uint* wrow[Channels];
const device uchar* srow[Channels];
uint wkind[Channels];
device T* orow[Channels];
uint ocol[Channels];
uint ostride[Channels];
#pragma unroll
for (uint c = 0; c < Channels; ++c) {
    uint n = min(first + c, uint(Total - 1));
    uint wi, row;
    if (n < Base1) {
        wi = 0;
        row = n;
    } else if (n < Base2) {
        wi = 1;
        row = n - Base1;
    } else if (n < Base3) {
        wi = 2;
        row = n - Base2;
    } else {
        wi = 3;
        row = n - Base3;
    }
    const device uint* wbase;
    const device uchar* sbase;
    uint kind;
    if (wi == 0) {
        wbase = (const device uint*)w0;
        sbase = s0;
        kind = Kind0;
    } else if (wi == 1) {
        wbase = (const device uint*)w1;
        sbase = s1;
        kind = Kind1;
    } else if (wi == 2) {
        wbase = (const device uint*)w2;
        sbase = s2;
        kind = Kind2;
    } else {
        wbase = (const device uint*)w3;
        sbase = s3;
        kind = Kind3;
    }
    // MXFP8 rows pack four inputs per word; BF16 rows two.
    wrow[c] = wbase + size_t(row) * (kind == 0 ? Words : Inputs / 2) + lane * (kind == 0 ? 4 : 8);
    srow[c] = sbase + size_t(row) * Blocks + lane / 2;
    wkind[c] = kind;
    uint obuf = wi == 0 ? Buf0 : wi == 1 ? Buf1 : wi == 2 ? Buf2 : Buf3;
    uint col = wi == 0 ? Col0 : wi == 1 ? Col1 : wi == 2 ? Col2 : Col3;
    if (obuf == 0) {
        orow[c] = out0;
        ostride[c] = Width0;
    } else if (obuf == 1) {
        orow[c] = out1;
        ostride[c] = Width1;
    } else if (obuf == 2) {
        orow[c] = out2;
        ostride[c] = Width2;
    } else {
        orow[c] = out3;
        ostride[c] = Width3;
    }
    ocol[c] = col + row;
}
const device uint* xin = (const device uint*)x + lane * 8;
float acc[Rows][Channels];
#pragma unroll
for (uint r = 0; r < Rows; ++r) {
#pragma unroll
    for (uint c = 0; c < Channels; ++c) {
        acc[r][c] = 0.0f;
    }
}
for (uint step = 0; step < Inputs / 512; ++step) {
    uint4 wv[Channels];
    float sc[Channels];
#pragma unroll
    for (uint c = 0; c < Channels; ++c) {
        if (wkind[c] == 0) {
            wv[c] = *(const device uint4*)(wrow[c] + step * 128);
            sc[c] = as_type<float>(uint(srow[c][step * 16]) << 23) * 256.0f;
        }
    }
#pragma unroll
    for (uint sub = 0; sub < 4; ++sub) {
        float4 w4[Channels];
#pragma unroll
        for (uint c = 0; c < Channels; ++c) {
            if (wkind[c] == 0) {
                w4[c] = e4m3_word(wv[c][sub]) * sc[c];
            } else {
                uint2 wp = *(const device uint2*)(wrow[c] + step * 256 + sub * 2);
                w4[c] = float4(bf16_low(wp.x), bf16_high(wp.x), bf16_low(wp.y), bf16_high(wp.y));
            }
        }
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            uint2 xp = *(const device uint2*)(xin + size_t(r) * (Inputs / 2) + step * 256 + sub * 2);
            float4 xv = float4(bf16_low(xp.x), bf16_high(xp.x), bf16_low(xp.y), bf16_high(xp.y));
#pragma unroll
            for (uint c = 0; c < Channels; ++c) {
                acc[r][c] += dot(xv, w4[c]);
            }
        }
    }
}
#pragma unroll
for (uint r = 0; r < Rows; ++r) {
#pragma unroll
    for (uint c = 0; c < Channels; ++c) {
        float v = simd_sum(acc[r][c]);
        if (lane == 0 && first + c < Total) {
            orow[c][size_t(r) * ostride[c] + ocol[c]] = T(v);
        }
    }
}
`},
})
