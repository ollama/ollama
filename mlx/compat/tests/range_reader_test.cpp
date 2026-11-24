// Standalone metadata-only test: no MLX library or runtime is linked.
#include "mlx/io/range_reader.h"

#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>

using mlx::core::io::Reader;
using mlx::core::io::RangeReader;

class MemoryReader : public Reader {
 public:
  explicit MemoryReader(std::string bytes) : bytes_(std::move(bytes)) {}
  bool is_open() const override { return true; }
  bool good() const override { return true; }
  size_t tell() override { return pos_; }
  void seek(int64_t off, std::ios_base::seekdir way) override {
    auto base = way == std::ios_base::beg ? 0 :
        way == std::ios_base::end ? bytes_.size() : pos_;
    pos_ = base + off;
  }
  void read(char* data, size_t n) override {
    read(data, n, pos_);
    pos_ += n;
  }
  void read(char* data, size_t n, size_t offset) override {
    ++reads;
    if (offset > bytes_.size() || n > bytes_.size() - offset) {
      throw std::runtime_error("outside memory source");
    }
    std::memcpy(data, bytes_.data() + offset, n);
  }
  std::string label() const override { return "memory"; }
  size_t reads{0};
 private:
  std::string bytes_;
  size_t pos_{0};
};

int failures = 0;

template <typename F>
void rejects(const char* name, F&& fn) {
  try {
    fn();
    std::cerr << "FAIL: accepted " << name << '\n';
    ++failures;
  } catch (const std::exception&) {
    std::cout << "PASS: rejected " << name << '\n';
  }
}

int main() try {
  auto source = std::make_shared<MemoryReader>("PREabcdefghPOST");
  RangeReader range(source, 3, 8);
  source.reset();
  assert(range.is_open() && range.good() && range.tell() == 0);
  char bytes[4]{};
  range.read(bytes, 3);
  assert(std::string(bytes, 3) == "abc" && range.tell() == 3);
  range.seek(-2, std::ios_base::end);
  range.read(bytes, 2);
  assert(std::string(bytes, 2) == "gh" && range.tell() == 8);
  range.seek(-4, std::ios_base::cur);
  range.read(bytes, 3, 1);
  assert(std::string(bytes, 3) == "bcd" && range.tell() == 4);
  range.read(bytes, 2);
  assert(std::string(bytes, 2) == "ef" && range.tell() == 6);
  range.seek(0);
  range.read(bytes, 0, 8);
  assert(range.tell() == 0);
  std::cout << "PASS: relative seek/read/read-at and ownership\n";

  auto short_source = std::make_shared<MemoryReader>("01234567");
  rejects("negative base", [&] { RangeReader r(short_source, -1, 1); });
  rejects("zero length", [&] { RangeReader r(short_source, 0, 0); });
  rejects("negative length", [&] { RangeReader r(short_source, 0, -1); });
  rejects("base past EOF", [&] { RangeReader r(short_source, 9, 1); });
  rejects("length past EOF", [&] { RangeReader r(short_source, 7, 2); });
  rejects("overflowing end", [&] {
    RangeReader r(short_source, std::numeric_limits<int64_t>::max(), 1);
  });
  rejects("null source", [&] { RangeReader r(nullptr, 0, 1); });

  auto backing = std::make_shared<MemoryReader>("PREabcdefghPOST");
  RangeReader bounded(backing, 3, 8);
  auto rejects_access = [&](const char* name, auto fn) {
    bounded.seek(7);
    auto reads = backing->reads;
    rejects(name, fn);
    if (backing->reads != reads || bounded.tell() != 7) {
      std::cerr << "FAIL: invalid access reached source or moved cursor: " << name << '\n';
      ++failures;
    }
  };
  rejects_access("seek before start", [&] { bounded.seek(-1); });
  rejects_access("seek past end", [&] { bounded.seek(9); });
  rejects_access("seek after end-relative", [&] { bounded.seek(1, std::ios_base::end); });
  rejects_access("seek before end-relative", [&] { bounded.seek(-9, std::ios_base::end); });
  rejects_access("seek minimum relative", [&] {
    bounded.seek(std::numeric_limits<int64_t>::min(), std::ios_base::cur);
  });
  rejects_access("seek maximum relative", [&] {
    bounded.seek(std::numeric_limits<int64_t>::max(), std::ios_base::cur);
  });
  rejects_access("unknown seek origin", [&] {
    bounded.seek(0, static_cast<std::ios_base::seekdir>(99));
  });
  rejects_access("sequential crossing member", [&] { bounded.read(bytes, 2); });
  rejects_access("positional crossing member", [&] { bounded.read(bytes, 2, 7); });
  rejects_access("zero-byte read past member", [&] { bounded.read(bytes, 0, 9); });
  rejects_access("overflowing read position", [&] {
    bounded.read(bytes, 1, std::numeric_limits<size_t>::max());
  });
  rejects_access("overflowing read size", [&] {
    bounded.read(bytes, std::numeric_limits<size_t>::max(), 1);
  });
  return failures ? 1 : 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
