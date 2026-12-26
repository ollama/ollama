package glm5

import "github.com/ollama/ollama/mlx"

// The Flash recurrence has one decay per key channel. Each SIMD group
// updates a value channel for one batch row and attention head.
var kimiDeltaMetal = mlx.NewKernel(mlx.KernelSpec{
	Name:    "glm_kimi_delta",
	Inputs:  []string{"q", "k", "v", "decay", "beta", "state_in", "T"},
	Outputs: []string{"y", "state_out"},
	Metal: mlx.KernelSource{Source: `
auto bh = thread_position_in_grid.z;
auto batch = bh / H;
auto head = bh % H;
auto value = thread_position_in_grid.y;
constexpr int channels_per_lane = D / 32;
auto channel = thread_position_in_threadgroup.x * channels_per_lane;
auto offset = batch * T * H + head;
auto q_ = q + offset * D + channel;
auto k_ = k + offset * D + channel;
auto decay_ = decay + offset * D + channel;
auto beta_ = beta + offset;
auto v_ = v + offset * D + value;
auto y_ = y + offset * D + value;
auto state_offset = (bh * D + value) * D + channel;

float state[channels_per_lane];
for (int i = 0; i < channels_per_lane; ++i) {
  state[i] = state_in[state_offset + i];
}
for (int t = 0; t < T; ++t) {
  float memory = 0.0f;
  for (int i = 0; i < channels_per_lane; ++i) {
    state[i] = state[i] * decay_[i];
    memory += state[i] * k_[i];
  }
  memory = simd_sum(memory);
  float delta = (*v_ - memory) * *beta_;

  float out = 0.0f;
  for (int i = 0; i < channels_per_lane; ++i) {
    state[i] = state[i] + k_[i] * delta;
    out += state[i] * q_[i];
  }
  out = simd_sum(out);
  if (thread_index_in_simdgroup == 0) {
    *y_ = out;
  }
  q_ += H * D;
  k_ += H * D;
  decay_ += H * D;
  beta_ += H;
  v_ += H * D;
  y_ += H * D;
}
for (int i = 0; i < channels_per_lane; ++i) {
  state_out[state_offset + i] = state[i];
}
`},
})

func kimiDeltaMetalStep(q, k, v, decay, beta, state *mlx.Array) ([]*mlx.Array, bool) {
	rows, length, heads, width := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	return kimiDeltaMetal.ApplyMetal(mlx.KernelLaunch{
		Ints: []mlx.KernelIntArg{{Name: "H", Value: heads}, {Name: "D", Value: width}},
		Outputs: []mlx.KernelOutput{
			{Name: "GLM_KIMI_DELTA_Y", Shape: []int32{int32(rows), int32(length), int32(heads), int32(width)}, DType: mlx.DTypeFloat32},
			{Name: "GLM_KIMI_DELTA_STATE", Shape: []int32{int32(rows), int32(heads), int32(width), int32(width)}, DType: mlx.DTypeFloat32},
		},
		Grid:        [3]int{32, width, rows * heads},
		ThreadGroup: [3]int{32, min(width, 4), 1},
		Inputs:      []*mlx.Array{q, k, v, decay, beta, state, mlx.FromValue(length)},
	})
}
