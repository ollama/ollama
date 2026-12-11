package inkling2

import (
	"log/slog"
	"sync"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

var logDirectRowAttention, logDirectRowGrouped12 sync.Once

const directRowMaxRows, directRowHeads, directRowKVHeads = 8, 24, 8

// directRowAttention reads chronological one-query histories in their
// original BF16 views and returns FP32 attention before the output gate.
func directRowAttention(b *batch.Batch, q, table, sink *mlx.Array, histories []*nn.KVHistory, window int, scale float32) *mlx.Array {
	launch, valid := directRowAttentionLaunch(b, q, table, sink, histories, window, scale)
	if !valid {
		return nil
	}
	var out []*mlx.Array
	var ok bool
	if len(histories) == directRowMaxRows && mlx.KernelArchitecture() == "sm_121" {
		if out, ok = applyGroupedDirectRowAttention(launch); ok {
			logDirectRowGrouped12.Do(func() {
				slog.Info("Inkling CUDA Q1 12-warp grouped attention", "rows", len(histories), "queries", 1, "window", window)
			})
		}
	}
	if !ok {
		out, ok = separateKVAttention.ApplyCUDA(launch)
	}
	if !ok {
		return nil
	}
	logDirectRowAttention.Do(func() {
		slog.Info("Inkling direct CUDA attention selected", "rows", len(histories), "queries", 1, "window", window)
	})
	return out[0]
}

func directRowAttentionLaunch(b *batch.Batch, q, table, sink *mlx.Array, histories []*nn.KVHistory, window int, scale float32) (mlx.KernelLaunch, bool) {
	const maxHistory, width = 2048, 128
	const threads = 128
	rows := len(histories)
	if rows < 2 || rows > directRowMaxRows || b == nil || q == nil || table == nil || sink == nil ||
		q.NumDims() != 4 || q.Dim(0) != rows || q.Dim(1) != directRowHeads || q.Dim(3) != width ||
		q.Dim(2) != 1 || q.DType() != mlx.DTypeBFloat16 ||
		!mlx.CUDAIsAvailable() || mlx.MetalIsAvailable() ||
		len(b.SeqOffsets) != rows || len(b.SeqQueryLens) != rows || (window != 0 && window != 1024) {
		return mlx.KernelLaunch{}, false
	}
	const queries = 1
	shapeOK := func(a *mlx.Array, rows, heads, tokens, width int) bool {
		return a != nil && a.NumDims() == 4 && a.DType() == mlx.DTypeBFloat16 &&
			a.Dim(0) == rows && a.Dim(1) == heads && a.Dim(2) == tokens && a.Dim(3) == width
	}
	if table.NumDims() != 4 {
		return mlx.KernelLaunch{}, false
	}
	tableWidth := table.Dim(3)
	if tableWidth < relativeBiasTileWidth || tableWidth > relativeBiasDistances || tableWidth%relativeBiasTileWidth != 0 ||
		!shapeOK(table, rows, directRowHeads, queries, tableWidth) || !shapeOK(sink, rows, directRowHeads, queries, 1) {
		return mlx.KernelLaunch{}, false
	}
	inputs := make([]*mlx.Array, 0, 4+2*directRowMaxRows)
	inputs = append(inputs, q, table, sink, mlx.FromValue(scale))
	for i, history := range histories {
		if history == nil || history.Rows() != nil || b.SeqQueryLens[i] != int32(queries) {
			return mlx.KernelLaunch{}, false
		}
		k, v := history.K(), history.V()
		if k == nil || k.NumDims() != 4 {
			return mlx.KernelLaunch{}, false
		}
		keys := k.Dim(2)
		if keys < queries || keys > maxHistory || min(keys, relativeBiasDistances) > tableWidth || int(b.SeqOffsets[i])+queries < keys ||
			(window > 0 && keys > window) ||
			!shapeOK(k, 1, directRowKVHeads, keys, width) || !shapeOK(v, 1, directRowKVHeads, keys, width) {
			return mlx.KernelLaunch{}, false
		}
		inputs = append(inputs, k, v)
	}
	for i := rows; i < directRowMaxRows; i++ {
		// The grid cannot select these arguments. Borrow placeholders from row 0.
		inputs = append(inputs, inputs[4], inputs[5])
	}
	return mlx.KernelLaunch{
		Inputs: inputs,
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Heads", Value: directRowHeads},
			{Name: "HeadsPerKV", Value: directRowHeads / directRowKVHeads},
			{Name: "Queries", Value: queries},
			{Name: "Distances", Value: relativeBiasDistances},
			{Name: "Window", Value: window},
			{Name: "Warps", Value: threads / 32},
		},
		Outputs: []mlx.KernelOutput{{Name: "attended", DType: mlx.DTypeFloat32, Shape: []int32{int32(rows), directRowHeads, int32(queries), width}}},
		Grid:    [3]int{threads, directRowHeads, rows * queries}, ThreadGroup: [3]int{threads, 1, 1},
	}, true
}

func applyGroupedDirectRowAttention(launch mlx.KernelLaunch) ([]*mlx.Array, bool) {
	// Each CTA covers one KV head with four partitions per query head.
	groupedThreads := launch.ThreadGroup[0] * (directRowHeads / directRowKVHeads)
	launch.Grid[0], launch.Grid[1] = groupedThreads, directRowKVHeads
	launch.ThreadGroup[0] = groupedThreads
	return separateKVGrouped12Attention.ApplyCUDA(launch)
}

var separateKVAttention = mlx.NewKernel(mlx.KernelSpec{
	Name: "inkling2_cuda_separate_kv_attention",
	Inputs: []string{
		"q", "relative", "sink", "scale",
		"k0", "v0", "k1", "v1", "k2", "v2", "k3", "v3", "k4", "v4", "k5", "v5", "k6", "v6", "k7", "v7",
	},
	Outputs: []string{"out"},
	Strided: true,
	CUDA: mlx.KernelSource{Source: `constexpr int Width = 128;
constexpr int Components = Width / 32;
const int lane = threadIdx.x % 32;
const int warp = threadIdx.x / 32;
const int head = blockIdx.y;
const int kv_head = head / HeadsPerKV;
const int row = blockIdx.z / Queries;
const int query = blockIdx.z % Queries;

// MLX binds each selected pointer at the start of its view. The history can
// start inside a grown or sliding-window allocation and retain its strides.
const T* key_view;
const T* value_view;
int64_t k_head, k_token, k_channel, v_head, v_token, v_channel;
int key_count;
switch (row) {
case 0:
    key_view = k0;
    value_view = v0;
    key_count = k0_shape[2];
    k_head = k0_strides[1]; k_token = k0_strides[2]; k_channel = k0_strides[3];
    v_head = v0_strides[1]; v_token = v0_strides[2]; v_channel = v0_strides[3];
    break;
case 1:
    key_view = k1;
    value_view = v1;
    key_count = k1_shape[2];
    k_head = k1_strides[1]; k_token = k1_strides[2]; k_channel = k1_strides[3];
    v_head = v1_strides[1]; v_token = v1_strides[2]; v_channel = v1_strides[3];
    break;
case 2:
    key_view = k2;
    value_view = v2;
    key_count = k2_shape[2];
    k_head = k2_strides[1]; k_token = k2_strides[2]; k_channel = k2_strides[3];
    v_head = v2_strides[1]; v_token = v2_strides[2]; v_channel = v2_strides[3];
    break;
case 3:
    key_view = k3;
    value_view = v3;
    key_count = k3_shape[2];
    k_head = k3_strides[1]; k_token = k3_strides[2]; k_channel = k3_strides[3];
    v_head = v3_strides[1]; v_token = v3_strides[2]; v_channel = v3_strides[3];
    break;
case 4:
    key_view = k4;
    value_view = v4;
    key_count = k4_shape[2];
    k_head = k4_strides[1]; k_token = k4_strides[2]; k_channel = k4_strides[3];
    v_head = v4_strides[1]; v_token = v4_strides[2]; v_channel = v4_strides[3];
    break;
case 5:
    key_view = k5;
    value_view = v5;
    key_count = k5_shape[2];
    k_head = k5_strides[1]; k_token = k5_strides[2]; k_channel = k5_strides[3];
    v_head = v5_strides[1]; v_token = v5_strides[2]; v_channel = v5_strides[3];
    break;
case 6:
    key_view = k6;
    value_view = v6;
    key_count = k6_shape[2];
    k_head = k6_strides[1]; k_token = k6_strides[2]; k_channel = k6_strides[3];
    v_head = v6_strides[1]; v_token = v6_strides[2]; v_channel = v6_strides[3];
    break;
case 7:
    key_view = k7;
    value_view = v7;
    key_count = k7_shape[2];
    k_head = k7_strides[1]; k_token = k7_strides[2]; k_channel = k7_strides[3];
    v_head = v7_strides[1]; v_token = v7_strides[2]; v_channel = v7_strides[3];
    break;
default:
    return;
}

const int last = key_count - Queries + query;
const int first = Window > 0 ? max(0, last + 1 - Window) : 0;
const int64_t q_at = row * q_strides[0] + head * q_strides[1] + query * q_strides[2];
const int64_t rel_at = row * relative_strides[0] + head * relative_strides[1] + query * relative_strides[2];
const int64_t sink_at = row * sink_strides[0] + head * sink_strides[1] + query * sink_strides[2];
const float sentinel = float(sink[sink_at]);
float query_lanes[Components];
float weighted[Components] = {};
for (int j = 0; j < Components; ++j) {
    query_lanes[j] = float(q[q_at + (lane + 32 * j) * q_strides[3]]);
    if constexpr (Queries == 1) {
        // The FP32 MLX graph scales Q before the first matmul.
        query_lanes[j] = __fmul_rn(query_lanes[j], *scale);
    }
}

float max_score = -INFINITY;
float weight_sum = 0.0f;
for (int key = first + warp; key <= last; key += Warps) {
    const int64_t k_at = kv_head * k_head + key * k_token;
    float dot = 0.0f;
    for (int j = 0; j < Components; ++j) {
        dot = fmaf(query_lanes[j], float(key_view[k_at + (lane + 32 * j) * k_channel]), dot);
    }
    for (int step = 16; step > 0; step /= 2) {
        dot += __shfl_down_sync(0xffffffffu, dot, step);
    }
    float previous_weight = 0.0f, new_weight = 0.0f;
    if (lane == 0) {
        const int distance = last - key;
        const float position = distance < Distances ? float(relative[rel_at + distance * relative_strides[3]]) : 0.0f;
        // Single-query decode keeps the FP32 shifted bias, while the
        // multi-query cuDNN verifier rounds its materialized bias to BF16.
        const float shifted = __fsub_rn(position, sentinel);
        const float bias = Queries == 1 ? shifted : float(static_cast<T>(shifted));
        const float score = __fadd_rn(Queries == 1 ? dot : __fmul_rn(dot, *scale), bias);
        const float next_max = fmaxf(max_score, score);
        previous_weight = expf(max_score - next_max);
        new_weight = expf(score - next_max);
        weight_sum = fmaf(weight_sum, previous_weight, new_weight);
        max_score = next_max;
    }
    previous_weight = __shfl_sync(0xffffffffu, previous_weight, 0);
    new_weight = __shfl_sync(0xffffffffu, new_weight, 0);
    const int64_t v_at = kv_head * v_head + key * v_token;
    for (int j = 0; j < Components; ++j) {
        const float value = float(value_view[v_at + (lane + 32 * j) * v_channel]);
        weighted[j] = fmaf(new_weight, value, weighted[j] * previous_weight);
    }
}

__shared__ float maxima[Warps];
__shared__ float denominators[Warps];
__shared__ float numerators[Warps][Width];
if (lane == 0) {
    maxima[warp] = max_score;
    denominators[warp] = weight_sum;
}
for (int j = 0; j < Components; ++j) {
    numerators[warp][lane + 32 * j] = weighted[j];
}
__syncthreads();

if (warp == 0) {
    // A single zero-logit, zero-value sink belongs to the final denominator.
    float maximum = 0.0f;
    for (int group = 0; group < Warps; ++group) {
        maximum = fmaxf(maximum, maxima[group]);
    }
    float factors[Warps];
    float denom = expf(-maximum);
    for (int group = 0; group < Warps; ++group) {
        factors[group] = expf(maxima[group] - maximum);
        denom = fmaf(factors[group], denominators[group], denom);
    }
    const int at = ((row * Heads + head) * Queries + query) * Width;
    for (int j = 0; j < Components; ++j) {
        const int channel = lane + 32 * j;
        float numerator = 0.0f;
        for (int group = 0; group < Warps; ++group) {
            numerator = fmaf(factors[group], numerators[group][channel], numerator);
        }
        if constexpr (Queries == 1) {
            out[at + channel] = numerator / denom;
        } else {
            out[at + channel] = static_cast<T>(numerator / denom);
        }
    }
}
`},
})

var separateKVGrouped12Attention = func() *mlx.Kernel {
	spec := separateKVAttention.Spec()
	spec.Name = "inkling2_cuda_separate_kv_attention_grouped12"
	spec.CUDA.Source = `constexpr int Width = 128;
constexpr int Components = Width / 32;
const int lane = threadIdx.x % 32;
const int warp = (threadIdx.x / 32) % Warps;
const int family_head = (threadIdx.x / 32) / Warps;
const int kv_head = blockIdx.y;
const int head = kv_head * HeadsPerKV + family_head;
const int row = blockIdx.z / Queries;
const int query = blockIdx.z % Queries;

// MLX binds each selected pointer at the start of its view. The history can
// start inside a grown or sliding-window allocation and retain its strides.
const T* key_view;
const T* value_view;
int64_t k_head, k_token, k_channel, v_head, v_token, v_channel;
int key_count;
switch (row) {
case 0:
    key_view = k0;
    value_view = v0;
    key_count = k0_shape[2];
    k_head = k0_strides[1]; k_token = k0_strides[2]; k_channel = k0_strides[3];
    v_head = v0_strides[1]; v_token = v0_strides[2]; v_channel = v0_strides[3];
    break;
case 1:
    key_view = k1;
    value_view = v1;
    key_count = k1_shape[2];
    k_head = k1_strides[1]; k_token = k1_strides[2]; k_channel = k1_strides[3];
    v_head = v1_strides[1]; v_token = v1_strides[2]; v_channel = v1_strides[3];
    break;
case 2:
    key_view = k2;
    value_view = v2;
    key_count = k2_shape[2];
    k_head = k2_strides[1]; k_token = k2_strides[2]; k_channel = k2_strides[3];
    v_head = v2_strides[1]; v_token = v2_strides[2]; v_channel = v2_strides[3];
    break;
case 3:
    key_view = k3;
    value_view = v3;
    key_count = k3_shape[2];
    k_head = k3_strides[1]; k_token = k3_strides[2]; k_channel = k3_strides[3];
    v_head = v3_strides[1]; v_token = v3_strides[2]; v_channel = v3_strides[3];
    break;
case 4:
    key_view = k4;
    value_view = v4;
    key_count = k4_shape[2];
    k_head = k4_strides[1]; k_token = k4_strides[2]; k_channel = k4_strides[3];
    v_head = v4_strides[1]; v_token = v4_strides[2]; v_channel = v4_strides[3];
    break;
case 5:
    key_view = k5;
    value_view = v5;
    key_count = k5_shape[2];
    k_head = k5_strides[1]; k_token = k5_strides[2]; k_channel = k5_strides[3];
    v_head = v5_strides[1]; v_token = v5_strides[2]; v_channel = v5_strides[3];
    break;
case 6:
    key_view = k6;
    value_view = v6;
    key_count = k6_shape[2];
    k_head = k6_strides[1]; k_token = k6_strides[2]; k_channel = k6_strides[3];
    v_head = v6_strides[1]; v_token = v6_strides[2]; v_channel = v6_strides[3];
    break;
case 7:
    key_view = k7;
    value_view = v7;
    key_count = k7_shape[2];
    k_head = k7_strides[1]; k_token = k7_strides[2]; k_channel = k7_strides[3];
    v_head = v7_strides[1]; v_token = v7_strides[2]; v_channel = v7_strides[3];
    break;
default:
    return;
}

const int last = key_count - Queries + query;
const int first = Window > 0 ? max(0, last + 1 - Window) : 0;
const int64_t q_at = row * q_strides[0] + head * q_strides[1] + query * q_strides[2];
const int64_t rel_at = row * relative_strides[0] + head * relative_strides[1] + query * relative_strides[2];
const int64_t sink_at = row * sink_strides[0] + head * sink_strides[1] + query * sink_strides[2];
const float sentinel = float(sink[sink_at]);
float query_lanes[Components];
float weighted[Components] = {};
for (int j = 0; j < Components; ++j) {
    query_lanes[j] = float(q[q_at + (lane + 32 * j) * q_strides[3]]);
    if constexpr (Queries == 1) {
        // The FP32 MLX graph scales Q before the first matmul.
        query_lanes[j] = __fmul_rn(query_lanes[j], *scale);
    }
}

float max_score = -INFINITY;
float weight_sum = 0.0f;
// Four original key partitions per head. All three heads share BF16 staging.
static_assert(sizeof(T) == 2 && Warps == 4 && HeadsPerKV == 3 && Queries == 1);
constexpr int TileKeys = 16;
constexpr int Pack = 8;
__shared__ __align__(16) unsigned short staged[2][2][TileKeys * Width];
const T* key_base = key_view + kv_head * k_head;
const T* value_base = value_view + kv_head * v_head;
const bool aligned = k_channel == 1 && v_channel == 1 && k_token % Pack == 0 && v_token % Pack == 0 &&
    reinterpret_cast<uintptr_t>(key_base) % 16 == 0 && reinterpret_cast<uintptr_t>(value_base) % 16 == 0;

auto stage = [&](int slot, int begin) {
    if (aligned) {
        constexpr int packs_per_key = Width / Pack;
        const int p = threadIdx.x;
        if (p < TileKeys * packs_per_key) {
            const int key = begin + p / packs_per_key;
            if (key <= last) {
                const int ch = (p % packs_per_key) * Pack;
                const auto k_shared = static_cast<unsigned>(__cvta_generic_to_shared(&staged[slot][0][p * Pack]));
                const auto v_shared = static_cast<unsigned>(__cvta_generic_to_shared(&staged[slot][1][p * Pack]));
                const T* k_src = key_base + key * k_token + ch;
                const T* v_src = value_base + key * v_token + ch;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(k_shared), "l"(k_src) : "memory");
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(v_shared), "l"(v_src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
        for (int i = threadIdx.x; i < TileKeys * Width; i += blockDim.x) {
            const int key = begin + i / Width;
            if (key <= last) {
                const int ch = i % Width;
                staged[slot][0][i] = __bfloat16_as_ushort(key_base[key * k_token + ch * k_channel]);
                staged[slot][1][i] = __bfloat16_as_ushort(value_base[key * v_token + ch * v_channel]);
            }
        }
    }
};
auto publish = [&]() {
    if (aligned) {
        // Wait on the issuing threads, then publish to every consumer warp.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
};

stage(0, first);
publish();
int slot = 0;
for (int tile = first; tile <= last; tile += TileKeys, slot ^= 1) {
    const bool has_next = tile + TileKeys <= last;
    if (has_next) {
        stage(slot ^ 1, tile + TileKeys);
    }
    for (int local = warp; local < TileKeys && tile + local <= last; local += Warps) {
        const int key = tile + local;
        const int at = local * Width + lane;
        float dot = 0.0f;
        for (int j = 0; j < Components; ++j) {
            dot = fmaf(query_lanes[j], float(__ushort_as_bfloat16(staged[slot][0][at + 32 * j])), dot);
        }
        for (int step = 16; step > 0; step /= 2) {
            dot += __shfl_down_sync(0xffffffffu, dot, step);
        }
        float previous_weight = 0.0f, new_weight = 0.0f;
        if (lane == 0) {
            const int distance = last - key;
            const float position = distance < Distances ? float(relative[rel_at + distance * relative_strides[3]]) : 0.0f;
            // Single-query decode keeps the FP32 shifted bias, while the
            // multi-query cuDNN verifier rounds its materialized bias to BF16.
            const float shifted = __fsub_rn(position, sentinel);
            const float bias = Queries == 1 ? shifted : float(static_cast<T>(shifted));
            const float score = __fadd_rn(Queries == 1 ? dot : __fmul_rn(dot, *scale), bias);
            const float next_max = fmaxf(max_score, score);
            previous_weight = expf(max_score - next_max);
            new_weight = expf(score - next_max);
            weight_sum = fmaf(weight_sum, previous_weight, new_weight);
            max_score = next_max;
        }
        previous_weight = __shfl_sync(0xffffffffu, previous_weight, 0);
        new_weight = __shfl_sync(0xffffffffu, new_weight, 0);
        for (int j = 0; j < Components; ++j) {
            const float value = float(__ushort_as_bfloat16(staged[slot][1][at + 32 * j]));
            weighted[j] = fmaf(new_weight, value, weighted[j] * previous_weight);
        }
    }
    if (has_next) {
        // Publish the next tile and finish all reads before reusing this slot.
        publish();
    }
}

__shared__ float maxima[HeadsPerKV][Warps];
__shared__ float denominators[HeadsPerKV][Warps];
__shared__ float numerators[HeadsPerKV][Warps][Width];
if (lane == 0) {
    maxima[family_head][warp] = max_score;
    denominators[family_head][warp] = weight_sum;
}
for (int j = 0; j < Components; ++j) {
    numerators[family_head][warp][lane + 32 * j] = weighted[j];
}
__syncthreads();

if (warp == 0) {
    // A single zero-logit, zero-value sink belongs to the final denominator.
    float maximum = 0.0f;
    for (int group = 0; group < Warps; ++group) {
        maximum = fmaxf(maximum, maxima[family_head][group]);
    }
    float factors[Warps];
    float denom = expf(-maximum);
    for (int group = 0; group < Warps; ++group) {
        factors[group] = expf(maxima[family_head][group] - maximum);
        denom = fmaf(factors[group], denominators[family_head][group], denom);
    }
    const int at = ((row * Heads + head) * Queries + query) * Width;
    for (int j = 0; j < Components; ++j) {
        const int channel = lane + 32 * j;
        float numerator = 0.0f;
        for (int group = 0; group < Warps; ++group) {
            numerator = fmaf(factors[group], numerators[family_head][group][channel], numerator);
        }
        if constexpr (Queries == 1) {
            out[at + channel] = numerator / denom;
        } else {
            out[at + channel] = static_cast<T>(numerator / denom);
        }
    }
}
`
	return mlx.NewKernel(spec)
}()
