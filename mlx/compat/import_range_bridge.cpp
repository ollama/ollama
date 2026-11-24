#include "mlx/c/error.h"
#include "mlx/c/private/mlx.h"
#include "mlx/export.h"

extern "C" mlx_imported_function mlx_imported_function_new_range(
    const char* file, int64_t offset, int64_t length) {
  try {
    if (!file) {
      throw std::invalid_argument("[import_function] Missing archive path.");
    }
    return mlx_imported_function_new_(
        mlx::core::import_function(std::string(file), offset, length));
  } catch (const std::exception& e) {
    mlx_error(e.what());
    return {nullptr};
  }
}
