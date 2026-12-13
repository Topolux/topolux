#include "fusion.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace topolux {

static constexpr int kBits = 21;
static constexpr int64_t kMask = (int64_t(1) << kBits) - 1;

VoxelFusion::VoxelFusion(double ox, double oy, double oz, double cell) : o_{ox, oy, oz}, cell_(cell) {
  keys_.assign(1 << 16, -1);
  slots_.assign(1 << 16, 0);
  mask_ = (1 << 16) - 1;
}

static inline uint64_t mix(int64_t k) {
  uint64_t x = static_cast<uint64_t>(k);
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

void VoxelFusion::grow() {
  const size_t cap = keys_.size() * 2;
  std::vector<int64_t> keys(cap, -1);
  std::vector<uint32_t> slots(cap, 0);
  const uint64_t mask = cap - 1;
  for (uint32_t i = 0; i < order_.size(); ++i) {
    uint64_t h = mix(order_[i]) & mask;
    while (keys[h] != -1) h = (h + 1) & mask;
    keys[h] = order_[i];
    slots[h] = i;
  }
  keys_.swap(keys);
  slots_.swap(slots);
  mask_ = mask;
}

uint32_t VoxelFusion::find_or_insert(int64_t k) {
  if (k == last_key_) return last_index_;
  uint64_t h = mix(k) & mask_;
  while (true) {
    const int64_t kk = keys_[h];
    if (kk == k) break;
    if (kk == -1) {
      if (2 * (order_.size() + 1) > keys_.size()) {
        grow();
        return find_or_insert(k);
      }
      keys_[h] = k;
      slots_[h] = static_cast<uint32_t>(acc_.size());
      order_.push_back(k);
      acc_.push_back(Acc{0, 0, 0, 0, 0, 0, 0, 0, 0});
      break;
    }
    h = (h + 1) & mask_;
  }
  last_key_ = k;
  last_index_ = slots_[h];
  return last_index_;
}

int64_t VoxelFusion::find(int64_t k) const {
  uint64_t h = mix(k) & mask_;
  while (true) {
    const int64_t kk = keys_[h];
    if (kk == k) return slots_[h];
    if (kk == -1) return -1;
    h = (h + 1) & mask_;
  }
}

bool VoxelFusion::key(double x, double y, double z, int64_t& k) const {
  const double v[3] = {x, y, z};
  int64_t ijk[3];
  for (int a = 0; a < 3; ++a) {
    const double f = std::floor((v[a] - o_[a]) / cell_);
    if (!(f >= 0.0) || f > double(kMask)) return false;
    ijk[a] = static_cast<int64_t>(f);
  }
  k = (ijk[0] << (2 * kBits)) | (ijk[1] << kBits) | ijk[2];
  return true;
}

void VoxelFusion::add(double x, double y, double z, const uint8_t* c) {
  int64_t k;
  if (!key(x, y, z, k)) return;
  Acc& a = acc_[find_or_insert(k)];
  a.x += x;
  a.y += y;
  a.z += z;
  a.r += c[0];
  a.g += c[1];
  a.b += c[2];
  a.n += 1;
  if (a.pairs == 0 || a.last != pair_) {
    a.pairs += 1;
    a.last = pair_;
  }
}

int64_t VoxelFusion::add_disparity(const float* disp, int64_t h, int64_t w, const uint8_t* rgb,
                                   const Rectification& r) {
  ++pair_;
  int64_t added = 0;
  for (int64_t row = 0; row < h; ++row) {
    for (int64_t col = 0; col < w; ++col) {
      const float d = disp[row * w + col];
      if (!std::isfinite(d)) continue;
      const double den = double(d) - r.dc;
      if (den <= 1e-3) continue;
      const double z = -r.tf / den;
      const double x = (double(col) - r.cx) / r.fx * z;
      const double y = (double(row) - r.cy) / r.fy * z;
      const double X = r.M[0] * x + r.M[1] * y + r.M[2] * z + r.b[0];
      const double Y = r.M[3] * x + r.M[4] * y + r.M[5] * z + r.b[1];
      const double Z = r.M[6] * x + r.M[7] * y + r.M[8] * z + r.b[2];
      add(X, Y, Z, rgb + 3 * (row * w + col));
      ++added;
    }
  }
  return added;
}

int64_t VoxelFusion::add_points(const double* xyz, const uint8_t* rgb, int64_t n) {
  ++pair_;
  for (int64_t i = 0; i < n; ++i) add(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], rgb + 3 * i);
  return n;
}

void VoxelFusion::result(int min_support, std::vector<double>& xyz, std::vector<uint8_t>& rgb,
                         std::vector<int32_t>& support) const {
  xyz.clear();
  rgb.clear();
  support.clear();
  // sorted keys: the same cloud, in the same order, on every run
  std::vector<std::pair<int64_t, uint32_t>> keys(order_.size());
  for (uint32_t i = 0; i < order_.size(); ++i) keys[i] = {order_[i], i};
  std::sort(keys.begin(), keys.end());
  for (const auto& kv : keys) {
    const Acc& a = acc_[kv.second];
    int64_t s = a.pairs;
    for (int dz = -1; dz <= 1; dz += 2) {
      const int64_t zk = (kv.first & kMask) + dz;
      if (zk < 0 || zk > kMask) continue;
      const int64_t j = find((kv.first & ~kMask) | zk);
      if (j >= 0) s += acc_[j].pairs;
    }
    if (s < min_support) continue;
    const double n = a.n;
    xyz.push_back(a.x / n);
    xyz.push_back(a.y / n);
    xyz.push_back(a.z / n);
    rgb.push_back(static_cast<uint8_t>(std::lround(std::fmin(255.0, a.r / n))));
    rgb.push_back(static_cast<uint8_t>(std::lround(std::fmin(255.0, a.g / n))));
    rgb.push_back(static_cast<uint8_t>(std::lround(std::fmin(255.0, a.b / n))));
    support.push_back(static_cast<int32_t>(s));
  }
}

}  // namespace topolux
