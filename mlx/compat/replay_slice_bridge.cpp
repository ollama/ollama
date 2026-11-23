#include "mlx/c/error.h"
#include "mlx/c/private/mlx.h"
#include "mlx/replay_slice.h"
#include "mlx/stream.h"

extern "C" void* mlx_core_anchor_v1() {
  return reinterpret_cast<void*>(&mlx::core::get_streams);
}

extern "C" int mlx_probe_slice_replay(
    mlx_array* output,
    mlx_array input,
    const int* rules,
    size_t count,
    mlx_stream stream) {
  try {
    if (!rules || count == 0 || count > 4096) {
      throw std::invalid_argument("slice replay: invalid rule count");
    }
    mlx_array_set_(
        *output,
        mlx::core::replay_slice(
            mlx_array_get_(input),
            std::vector<int>(rules, rules + count),
            mlx_stream_get_(stream)));
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return 1;
  }
  return 0;
}
