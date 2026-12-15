#include "octree.hpp"

#include <stdexcept>
#include <vector>

namespace topolux {

namespace {

// Open-addressing set of 63-bit keys (0 marks an empty slot, keys are stored + 1).
class KeySet {
 public:
  explicit KeySet(size_t expected) { grow(expected * 2 + 16); }

  bool insert(uint64_t key) {
    if ((used_ + 1) * 10 > slots_.size() * 7) grow(slots_.size() * 2);
    const uint64_t k = key + 1;
    size_t i = hash(k) & mask_;
    while (slots_[i] != 0) {
      if (slots_[i] == k) return false;
      i = (i + 1) & mask_;
    }
    slots_[i] = k;
    ++used_;
    return true;
  }

 private:
  static uint64_t hash(uint64_t x) {  // splitmix64 finaliser
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  void grow(size_t want) {
    size_t size = 16;
    while (size < want) size *= 2;
    std::vector<uint64_t> old;
    old.swap(slots_);
    slots_.assign(size, 0);
    mask_ = size - 1;
    used_ = 0;
    for (uint64_t k : old)
      if (k != 0) {
        size_t i = hash(k) & mask_;
        while (slots_[i] != 0) i = (i + 1) & mask_;
        slots_[i] = k;
        ++used_;
      }
  }

  std::vector<uint64_t> slots_;
  size_t mask_ = 0, used_ = 0;
};

}  // namespace

void octree_levels(const int32_t* cells, int64_t n, int max_depth, uint8_t* level) {
  if (max_depth < 0 || max_depth > 14) throw std::invalid_argument("octree_levels: max_depth must be in 0..14");
  std::vector<KeySet> sets;
  for (int l = 0; l <= max_depth; ++l) sets.emplace_back(l == 0 ? 1024 : (size_t)(n >> (max_depth - l + 1)));
  for (int64_t i = 0; i < n; ++i) {
    const uint64_t x = (uint32_t)cells[3 * i], y = (uint32_t)cells[3 * i + 1], z = (uint32_t)cells[3 * i + 2];
    int l = 0;
    for (; l < max_depth; ++l) {
      const int s = max_depth - l;
      const uint64_t key = ((x >> s) << 42) | ((y >> s) << 21) | (z >> s);
      if (sets[l].insert(key)) break;
    }
    level[i] = (uint8_t)l;
  }
}

}  // namespace topolux
