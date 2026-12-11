package qwen4_exp

import (
	"cmp"
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
)

// mxfp8RowsMaxRows is the most activation rows mxfp8Rows takes: every row's
// sums stay in registers while the weight streams once.
const mxfp8RowsMaxRows = 8

// Default launch geometry for row projections. A SIMD group covers
// Channels outputs for one row and twice that for multiple rows.
const (
	mxfp8RowsChannels   = 2
	mxfp8RowsSimdgroups = 4
)

// mxfp8RowGroups mirrors the number of lanes per dot in project_rows.
func mxfp8RowGroups(rows, outputs, channels, simdgroups int) int {
	perGroup := channels * simdgroups
	if rows > 1 {
		perGroup *= 2
	}
	return (outputs + perGroup - 1) / perGroup
}

// mxfp8Rows multiplies x [rows, inputs] in BF16, rows at most
// mxfp8RowsMaxRows and inputs a multiple of 256, by an MXFP8 weight
// [outputs, inputs/4] with E8M0 block scales, reading each weight byte once
// for all rows. Each lane scales eight inputs for one row and 32 otherwise.
// It returns [rows, outputs] in BF16, or nil on unsupported inputs.
func mxfp8Rows(x, weight, scales *mlx.Array, channels, simdgroups int) *mlx.Array {
	rows := mxfp8ProjectionShape(x, weight, scales)
	if rows == 0 {
		return nil
	}
	inputs, outputs := x.Dim(x.NumDims()-1), weight.Dim(0)
	if channels < 1 || simdgroups < 1 || simdgroups > 32 {
		return nil
	}
	groups := mxfp8RowGroups(rows, outputs, channels, simdgroups)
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

// mxfp8RowsCore projects the same rows of x against each channel's weight.
// Match the size of a lane's scaled dot in qmv_fast and qmv_wide.
// Opposing sub-dots can overflow separately even when the whole block
// cancels. Load up to 16 codes at a time.
const mxfp8RowsCore = mxfp8DotMetal + `
struct projection_row {
    const device uint* weight;
    const device uchar* scales;
};

template <uint Rows, uint Inputs, uint Channels>
inline void project_rows(const device bfloat16_t* x, uint lane,
                         thread const projection_row (&weights)[Channels],
                         thread float (&acc)[Rows][Channels]) {
    constexpr uint Lanes = Rows == 1 ? 32 : 16;
    constexpr uint Words = Rows == 1 ? 2 : 8;
    constexpr uint Load = Rows == 1 ? 2 : 4;
    using Codes = metal::vec<uint, Load>;
    for (uint b = lane % Lanes; b < Inputs / (Words * 4); b += Lanes) {
        float block[Rows][Channels] = {};
#pragma unroll
        for (uint i = 0; i < Words; i += Load) {
            uint offset = b * Words + i;
            Codes codes[Channels];
#pragma unroll
            for (uint c = 0; c < Channels; ++c) {
                codes[c] = *(const device Codes*)(weights[c].weight + offset);
            }
#pragma unroll
            for (uint sub = 0; sub < Load; ++sub) {
                float4 w[Channels];
#pragma unroll
                for (uint c = 0; c < Channels; ++c) {
                    w[c] = e4m3_values(codes[c][sub]);
                }
#pragma unroll
                for (uint r = 0; r < Rows; ++r) {
                    float4 xv = bf16_values(x + size_t(r) * Inputs + (offset + sub) * 4);
#pragma unroll
                    for (uint c = 0; c < Channels; ++c) {
                        block[r][c] = add_products<Rows>(block[r][c], xv, w[c]);
                    }
                }
            }
        }
#pragma unroll
        for (uint c = 0; c < Channels; ++c) {
            float scale = mxfp8_scale(weights[c].scales[b * Words / 8]);
#pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                acc[r][c] = add_scaled_dot<Rows>(acc[r][c], block[r][c], scale);
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
#pragma unroll
        for (uint c = 0; c < Channels; ++c) {
            acc[r][c] = reduce_projection<Rows>(acc[r][c]);
        }
    }
}
`

var mxfp8RowsKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_mxfp8_rows",
	Inputs:  []string{"x", "weight", "scales"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: mxfp8RowsCore, Source: `
constexpr uint Words = Inputs / 4;
constexpr uint Blocks = Inputs / 32;
uint lane = thread_index_in_simdgroup;
constexpr uint Lanes = Rows == 1 ? 32 : 16;
uint sg = threadgroup_position_in_grid.x * Simdgroups + simdgroup_index_in_threadgroup;
uint first = (sg * (32 / Lanes) + lane / Lanes) * Channels;
projection_row weights[Channels];
#pragma unroll
for (uint c = 0; c < Channels; ++c) {
    uint n = min(first + c, uint(Outputs - 1));
    weights[c] = {weight + size_t(n) * Words, scales + size_t(n) * Blocks};
}
float acc[Rows][Channels] = {};
project_rows<Rows, Inputs, Channels>(x, lane, weights, acc);
#pragma unroll
for (uint r = 0; r < Rows; ++r) {
#pragma unroll
    for (uint c = 0; c < Channels; ++c) {
        if (lane % Lanes == 0 && first + c < Outputs) {
            out[r * Outputs + first + c] = T(acc[r][c]);
        }
    }
}
`},
})

// mxfp8RowsSlot is one weight of a multi-output rows launch writing the
// columns [Column, Column + outputs) of output buffer Out.
type mxfp8RowsSlot struct {
	Weight, Scales *mlx.Array
	Out, Column    int
}

// mxfp8MultiRows multiplies x [rows, inputs] in BF16, rows at most
// mxfp8RowsMaxRows and inputs a multiple of 512, by up to four MXFP8 weights
// sharing inputs, in one launch that reads every
// weight byte once for all rows: the grid spans the weights' concatenated
// output channels. Each channel finds its weight, scales and output position
// through the slot table. Slots must tile their output buffers, with buffer
// indices starting at 0 without gaps. It returns one array [rows, buffer
// width] per distinct output buffer in index order, or nil when the kernel
// cannot take the inputs.
func mxfp8MultiRows(x *mlx.Array, slots []mxfp8RowsSlot, channels, simdgroups int) []*mlx.Array {
	if !mlx.MetalIsAvailable() || x.NumDims() != 2 || x.DType() != mlx.DTypeBFloat16 ||
		len(slots) < 1 || len(slots) > 4 || channels < 1 || simdgroups < 1 || simdgroups > 32 {
		return nil
	}
	rows, inputs := x.Dim(0), x.Dim(1)
	if rows < 1 || rows > mxfp8RowsMaxRows || inputs%512 != 0 {
		return nil
	}
	type span struct{ start, end int }
	perBuffer := make([][]span, 4)
	total, buffers := 0, 0
	for i := range slots {
		s := &slots[i]
		if s.Out < 0 || s.Out > 3 || s.Column < 0 ||
			!matchesMXFP8Weight(s.Weight, s.Scales, inputs) || !mxfp8VectorScale(rows, inputs, s.Weight.Dim(0)) {
			return nil
		}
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
		ins = append(ins, padded[i].Weight, padded[i].Scales)
	}
	ints := []mlx.KernelIntArg{
		{Name: "Rows", Value: rows},
		{Name: "Inputs", Value: inputs},
		{Name: "Channels", Value: channels},
		{Name: "Simdgroups", Value: simdgroups},
	}
	for i := range padded {
		out := 0
		if i < len(slots) {
			out = slots[i].Weight.Dim(0)
		}
		ints = append(ints,
			mlx.KernelIntArg{Name: fmt.Sprintf("Out%d", i), Value: out},
			mlx.KernelIntArg{Name: fmt.Sprintf("Buf%d", i), Value: padded[i].Out},
			mlx.KernelIntArg{Name: fmt.Sprintf("Col%d", i), Value: padded[i].Column},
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
	groups := mxfp8RowGroups(rows, total, channels, simdgroups)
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
// project per weight. Larger batches use per-weight projections.
func projectMulti(x *mlx.Array, slots [4]*mxfp8RowsSlot) []*mlx.Array {
	if x.NumDims() == 0 || x.Size() != x.Dim(-1) {
		return nil
	}
	for _, s := range slots {
		if s == nil {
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
	if len(dims) < 1 || len(dims) > 3 || dims[len(dims)-1] < 1 || x.DType() != mlx.DTypeBFloat16 {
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
	Metal: mlx.KernelSource{Header: mxfp8RowsCore, Source: `
constexpr uint Words = Inputs / 4;
constexpr uint Blocks = Inputs / 32;
// Slot i covers the concatenated channels [Base_i, Base_i + Out_i), writing
// column Col_i + channel of the buffer Buf_i, whose row stride is its width.
constexpr uint Base1 = Out0;
constexpr uint Base2 = Out0 + Out1;
constexpr uint Base3 = Out0 + Out1 + Out2;
constexpr uint Total = Base3 + Out3;
constexpr uint Width0 = (Buf0 == 0 ? Out0 : 0) + (Buf1 == 0 ? Out1 : 0) + (Buf2 == 0 ? Out2 : 0) + (Buf3 == 0 ? Out3 : 0);
constexpr uint Width1 = (Buf0 == 1 ? Out0 : 0) + (Buf1 == 1 ? Out1 : 0) + (Buf2 == 1 ? Out2 : 0) + (Buf3 == 1 ? Out3 : 0);
constexpr uint Width2 = (Buf0 == 2 ? Out0 : 0) + (Buf1 == 2 ? Out1 : 0) + (Buf2 == 2 ? Out2 : 0) + (Buf3 == 2 ? Out3 : 0);
constexpr uint Width3 = (Buf0 == 3 ? Out0 : 0) + (Buf1 == 3 ? Out1 : 0) + (Buf2 == 3 ? Out2 : 0) + (Buf3 == 3 ? Out3 : 0);
uint lane = thread_index_in_simdgroup;
constexpr uint Lanes = Rows == 1 ? 32 : 16;
uint sg = threadgroup_position_in_grid.x * Simdgroups + simdgroup_index_in_threadgroup;
uint first = (sg * (32 / Lanes) + lane / Lanes) * Channels;
projection_row weights[Channels];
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
    if (wi == 0) {
        wbase = (const device uint*)w0;
        sbase = s0;
    } else if (wi == 1) {
        wbase = (const device uint*)w1;
        sbase = s1;
    } else if (wi == 2) {
        wbase = (const device uint*)w2;
        sbase = s2;
    } else {
        wbase = (const device uint*)w3;
        sbase = s3;
    }
    weights[c].weight = wbase + size_t(row) * Words;
    weights[c].scales = sbase + size_t(row) * Blocks;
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
float acc[Rows][Channels] = {};
project_rows<Rows, Inputs, Channels>(x, lane, weights, acc);
#pragma unroll
for (uint r = 0; r < Rows; ++r) {
#pragma unroll
    for (uint c = 0; c < Channels; ++c) {
        if (lane % Lanes == 0 && first + c < Total) {
            orow[c][size_t(r) * ostride[c] + ocol[c]] = T(acc[r][c]);
        }
    }
}
`},
})
