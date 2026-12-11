package inkling2

import (
	"log/slog"
	"sync"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

const (
	relativeBiasRows      = 8
	relativeBiasHeads     = 24
	relativeBiasChannels  = 16
	relativeBiasDistances = 1024
	relativeBiasTileWidth = 64
)

var logRelativeBiasCUDAQ1, logHistoryBoundBiasQ1 sync.Once

func supportsRelativeBiasRows(rows int) bool {
	return rows >= 2 && rows <= relativeBiasRows
}

// eligibleRelativeBiasQ1 checks for one active query per row.
func eligibleRelativeBiasQ1(b *batch.Batch) bool {
	if b == nil {
		return false
	}
	rows := len(b.SeqOffsets)
	if !supportsRelativeBiasRows(rows) || len(b.SeqQueryLens) != rows {
		return false
	}
	for i, offset := range b.SeqOffsets {
		if offset < 0 || b.SeqQueryLens[i] != 1 {
			return false
		}
	}
	return true
}

// relativeBiasCUDAQ1 multiplies rounded BF16 profiles by the original BF16
// projection and writes the full learned table.
func relativeBiasCUDAQ1(profile, projection *mlx.Array) *mlx.Array {
	if profile == nil || profile.NumDims() != 4 || profile.Dim(0) != relativeBiasRows {
		return nil
	}
	return relativeBiasCUDAQ1Prefix(profile, projection, relativeBiasDistances)
}

// relativeBiasQ1ForHistory consumes a short table only through the direct
// reader that proved all distance indices fit. A decline returns the ordinary
// full table for all other readers.
func relativeBiasQ1ForHistory(b *batch.Batch, q, profile, projection, sink *mlx.Array, history *nn.KVHistory, window int, scale float32) (attended, table *mlx.Array) {
	if history != nil {
		rows := history.Rows()
		if span := relativeBiasHistorySpan(rows); span < relativeBiasDistances {
			if prefix := relativeBiasCUDAQ1Prefix(profile, projection, span); prefix != nil {
				if out := directRowAttention(b, q, prefix, sink, rows, window, scale); out != nil {
					logHistoryBoundBiasQ1.Do(func() {
						slog.Debug("Inkling CUDA Q1 history-bound bias selected", "rows", len(rows), "distances", span)
					})
					return out, nil
				}
			}
		}
	}
	table = relativeBiasCUDAQ1(profile, projection)
	if table == nil {
		table = profile.Matmul(projection).Transpose(0, 2, 1, 3)
	}
	return nil, table
}

// relativeBiasHistorySpan uses occupied keys in each separate chronological
// history, rather than the absolute position or the cache backing capacity.
func relativeBiasHistorySpan(rows []*nn.KVHistory) int {
	if !supportsRelativeBiasRows(len(rows)) {
		return relativeBiasDistances
	}
	required := 0
	for _, row := range rows {
		if row == nil || row.Rows() != nil {
			return relativeBiasDistances
		}
		keys := row.K()
		if keys == nil || keys.NumDims() != 4 || keys.Dim(2) < 1 || keys.Dim(2) >= relativeBiasDistances {
			return relativeBiasDistances
		}
		required = max(required, keys.Dim(2))
	}
	return (required + relativeBiasTileWidth - 1) / relativeBiasTileWidth * relativeBiasTileWidth
}

func relativeBiasCUDAQ1Prefix(profile, projection *mlx.Array, distances int) *mlx.Array {
	if distances < relativeBiasTileWidth || distances > relativeBiasDistances || distances%relativeBiasTileWidth != 0 {
		return nil
	}
	const threads, tileProfiles = 128, 8
	if mlx.KernelArchitecture() != "sm_121" || profile == nil || projection == nil ||
		profile.DType() != mlx.DTypeBFloat16 || projection.DType() != mlx.DTypeBFloat16 ||
		profile.NumDims() != 4 || !supportsRelativeBiasRows(profile.Dim(0)) || profile.Dim(1) != 1 ||
		profile.Dim(2) != relativeBiasHeads || profile.Dim(3) != relativeBiasChannels ||
		projection.NumDims() != 2 || projection.Dim(0) != relativeBiasChannels || projection.Dim(1) != relativeBiasDistances {
		return nil
	}
	rows := profile.Dim(0)
	out, ok := relativeBiasQ1Kernel.ApplyCUDA(mlx.KernelLaunch{
		Inputs: []*mlx.Array{profile, projection},
		Ints: []mlx.KernelIntArg{
			{Name: "Heads", Value: relativeBiasHeads},
		},
		Outputs: []mlx.KernelOutput{{
			Name: "relative_bias", DType: mlx.DTypeBFloat16,
			Shape: []int32{int32(rows), relativeBiasHeads, 1, int32(distances)},
		}},
		Grid:        [3]int{distances / relativeBiasTileWidth * threads, rows * relativeBiasHeads / tileProfiles, 1},
		ThreadGroup: [3]int{threads, 1, 1},
	})
	if !ok {
		return nil
	}
	logRelativeBiasCUDAQ1.Do(func() {
		slog.Info("Inkling CUDA Q1 relative bias selected", "rows", rows, "distances", distances)
	})
	return out[0]
}

var relativeBiasQ1Kernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_cuda_q1_relative_bias",
	Inputs:  []string{"profile", "projection"},
	Outputs: []string{"table"},
	Strided: true,
	CUDA: mlx.KernelSource{Source: `
// Each warp projects eight profiles through 16 distances. The MMA computes
// the transposed product, as cuBLAS does for the row-major tables.
const int lane = threadIdx.x & 31;
const int warp = threadIdx.x / 32;
const int group = lane / 4;
const int pair = 2 * (lane % 4);
const int distance = blockIdx.x * 64 + warp * 16 + group;
const int first_profile = blockIdx.y * 8;

auto pack = [](__nv_bfloat16 x, __nv_bfloat16 y) {
    return uint32_t(__bfloat16_as_ushort(x)) | (uint32_t(__bfloat16_as_ushort(y)) << 16);
};
auto weight_pair = [&](int channel, int column) {
    const int64_t at = channel * projection_strides[0] + column * projection_strides[1];
    return pack(projection[at], projection[at + projection_strides[0]]);
};
const int source = first_profile + group;
const int64_t p = (source / Heads) * profile_strides[0] + (source % Heads) * profile_strides[2];
auto profile_pair = [&](int channel) {
    const int64_t at = p + channel * profile_strides[3];
    return pack(profile[at], profile[at + profile_strides[3]]);
};

const uint32_t a0 = weight_pair(pair, distance);
const uint32_t a1 = weight_pair(pair, distance + 8);
const uint32_t a2 = weight_pair(pair + 8, distance);
const uint32_t a3 = weight_pair(pair + 8, distance + 8);
const uint32_t b0 = profile_pair(pair);
const uint32_t b1 = profile_pair(pair + 8);
float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

// Every CTA writes a complete 64-distance tile, so the launch grid fixes the
// output stride without a CUDA template specialization for each table width.
const int table_width = gridDim.x * 64;
const int at = (first_profile + pair) * table_width + distance;
table[at] = __float2bfloat16_rn(d0);
table[at + table_width] = __float2bfloat16_rn(d1);
table[at + 8] = __float2bfloat16_rn(d2);
table[at + table_width + 8] = __float2bfloat16_rn(d3);
`},
})
