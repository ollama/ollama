// Direct range import preserves loose, compiled, and deferred constant reads.
#include "mlx/compile.h"
#include "mlx/device.h"
#include "mlx/export.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

using namespace mlx::core;

int main(int argc, char** argv) try {
  if (argc != 2 || !std::filesystem::is_directory(argv[1])) {
    throw std::runtime_error("provide a fresh test directory");
  }
  if (!is_available(Device::gpu)) {
    throw std::runtime_error("GPU runtime required");
  }
  set_default_device(Device::gpu);
  auto dir = std::filesystem::path(argv[1]);
  auto loose = dir / "constant.mlxfn";
  auto packed = dir / "container.mlxpack";
  array constant({11.0f, -7.0f, 23.0f, 5.0f});
  auto fun = [constant](const Args& args) {
    return Args{add(args[0], constant)};
  };
  export_function(loose.string(), fun, Args{zeros({4})});
  std::ifstream input(loose, std::ios::binary);
  std::string archive{std::istreambuf_iterator<char>(input), {}};
  const std::string prefix = "preceding member";
  {
    std::ofstream output(packed, std::ios::binary);
    output << prefix << archive << "following member";
  }
  auto expected = add(array({1.0f, 2.0f, 3.0f, 4.0f}), constant);
  auto check = [&](const Args& result) {
    assert(result.size() == 1);
    if (!array_equal(result[0], expected).item<bool>()) {
      throw std::runtime_error("range constant output mismatch");
    }
  };
  check(import_function(loose.string())(Args{array({1.0f, 2.0f, 3.0f, 4.0f})}));
  Args lazy;
  {
    auto imported = import_function(packed.string(), prefix.size(), archive.size());
    lazy = imported(Args{array({1.0f, 2.0f, 3.0f, 4.0f})});
  }
  // The output graph, not the destroyed ImportedFunction, retains the reader.
  check(lazy);
  for (bool shapeless : {false, true}) {
    auto imported = import_function(packed.string(), prefix.size(), archive.size());
    auto compiled = compile([imported](const Args& args) { return imported(args); }, shapeless);
    check(compiled(Args{array({1.0f, 2.0f, 3.0f, 4.0f})}));
  }
  for (int64_t length : {int64_t(1), int64_t(archive.size() - 1)}) {
    bool rejected = false;
    try {
      import_function(packed.string(), prefix.size(), length);
    } catch (const std::exception&) {
      rejected = true;
    }
    if (!rejected) {
      throw std::runtime_error("truncated member read outside its bounds");
    }
  }
  std::cout << "PASS: loose/range raw/fixed/shapeless constants and truncation\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
