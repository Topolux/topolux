#include "compare.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "../common/jacobi3.hpp"

namespace topolux {
namespace {

// Points sorted by voxel; the points of a voxel are found by binary search on its key.
struct Grid {
  double cell = 1.0, lo[3] = {0, 0, 0};
  int64_t dim[3] = {1, 1, 1};
  std::vector<int64_t> keys, order;
  const double* pts = nullptr;

  Grid(const double* p, int64_t n, double c) : cell(c), pts(p) {
    double hi[3];
    for (int k = 0; k < 3; ++k) {
      lo[k] = std::numeric_limits<double>::infinity();
      hi[k] = -lo[k];
    }
    for (int64_t i = 0; i < n; ++i)
      for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], p[3 * i + k]);
        hi[k] = std::max(hi[k], p[3 * i + k]);
      }
    for (int k = 0; k < 3; ++k) {
      if (n == 0) lo[k] = hi[k] = 0;
      dim[k] = (int64_t)std::floor((hi[k] - lo[k]) / cell) + 1;
    }
    std::vector<int64_t> key(n);
    for (int64_t i = 0; i < n; ++i) key[i] = key_of(coord(p + 3 * i, 0), coord(p + 3 * i, 1), coord(p + 3 * i, 2));
    order.resize(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return key[a] < key[b]; });
    keys.resize(n);
    for (int64_t i = 0; i < n; ++i) keys[i] = key[order[i]];
  }
  int64_t coord(const double* q, int k) const { return (int64_t)std::floor((q[k] - lo[k]) / cell); }
  int64_t key_of(int64_t x, int64_t y, int64_t z) const { return x + dim[0] * (y + dim[1] * z); }
  bool inside(int64_t x, int64_t y, int64_t z) const {
    return x >= 0 && y >= 0 && z >= 0 && x < dim[0] && y < dim[1] && z < dim[2];
  }
  // calls f(point index) for every point in the voxels from a to b (inclusive)
  template <class F>
  void visit(const int64_t a[3], const int64_t b[3], F&& f) const {
    for (int64_t z = std::max<int64_t>(a[2], 0); z <= std::min(b[2], dim[2] - 1); ++z)
      for (int64_t y = std::max<int64_t>(a[1], 0); y <= std::min(b[1], dim[1] - 1); ++y) {
        const int64_t x0 = std::max<int64_t>(a[0], 0), x1 = std::min(b[0], dim[0] - 1);
        if (x0 > x1) continue;
        auto s = std::lower_bound(keys.begin(), keys.end(), key_of(x0, y, z));
        auto e = std::upper_bound(s, keys.end(), key_of(x1, y, z));
        for (auto it = s; it != e; ++it) f(order[it - keys.begin()]);
      }
  }
};

double dist2(const double* a, const double* b) {
  const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}

}  // namespace

void nearest_distances(const double* ref, int64_t n_ref, const double* query, int64_t n_query, double cell,
                       double max_dist, double* dist, int64_t* index) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (n_ref == 0) {
    for (int64_t i = 0; i < n_query; ++i) {
      dist[i] = nan;
      index[i] = -1;
    }
    return;
  }
  const Grid g(ref, n_ref, cell);
  const double rings = std::isfinite(max_dist) ? std::ceil(max_dist / cell) + 1 : 1e18;
#pragma omp parallel for schedule(dynamic, 1024)
  for (int64_t i = 0; i < n_query; ++i) {
    const double* q = query + 3 * i;
    const int64_t c[3] = {g.coord(q, 0), g.coord(q, 1), g.coord(q, 2)};
    double best = std::numeric_limits<double>::infinity();
    int64_t arg = -1;
    // beyond this ring no voxel of the grid is left
    int64_t last = 0;
    for (int k = 0; k < 3; ++k) last = std::max<int64_t>({last, (int64_t)std::llabs(c[k]), (int64_t)std::llabs(c[k] - (g.dim[k] - 1))});
    const int64_t max_ring = (int64_t)std::min<double>(rings, (double)last);
    for (int64_t r = 0; r <= max_ring; ++r) {
      // the shell of voxels at Chebyshev distance r from the query's voxel
      for (int64_t dz = -r; dz <= r; ++dz)
        for (int64_t dy = -r; dy <= r; ++dy) {
          const bool face = std::llabs(dz) == r || std::llabs(dy) == r;
          const int64_t step = face ? 1 : 2 * r;  // inner rows: only the two end voxels
          for (int64_t dx = -r; dx <= r; dx += std::max<int64_t>(step, 1)) {
            const int64_t a[3] = {c[0] + dx, c[1] + dy, c[2] + dz};
            if (!g.inside(a[0], a[1], a[2])) continue;
            g.visit(a, a, [&](int64_t j) {
              const double d = dist2(q, ref + 3 * j);
              if (d < best || (d == best && j < arg)) {
                best = d;
                arg = j;
              }
            });
          }
        }
      // every point closer than r cells is found once r rings are searched
      if (arg >= 0 && std::sqrt(best) <= r * cell) break;
    }
    const double d = std::sqrt(best);
    if (arg >= 0 && d <= max_dist) {
      dist[i] = d;
      index[i] = arg;
    } else {
      dist[i] = nan;
      index[i] = -1;
    }
  }
}

void normals_at(const double* pts, int64_t n, const double* core, int64_t n_core, double radius, double* normal,
                int32_t* count) {
  const Grid g(pts, n, radius);
  const double r2 = radius * radius;
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < n_core; ++i) {
    const double* q = core + 3 * i;
    int64_t a[3], b[3];
    for (int k = 0; k < 3; ++k) {
      a[k] = (int64_t)std::floor((q[k] - radius - g.lo[k]) / g.cell);
      b[k] = (int64_t)std::floor((q[k] + radius - g.lo[k]) / g.cell);
    }
    double cnt = 0, s1[3] = {0, 0, 0}, s2[6] = {0, 0, 0, 0, 0, 0};
    g.visit(a, b, [&](int64_t j) {
      const double* p = pts + 3 * j;
      if (dist2(p, q) > r2) return;
      const double d[3] = {p[0] - q[0], p[1] - q[1], p[2] - q[2]};  // about the core point: no cancellation
      cnt += 1;
      for (int k = 0; k < 3; ++k) s1[k] += d[k];
      s2[0] += d[0] * d[0];
      s2[1] += d[0] * d[1];
      s2[2] += d[0] * d[2];
      s2[3] += d[1] * d[1];
      s2[4] += d[1] * d[2];
      s2[5] += d[2] * d[2];
    });
    count[i] = (int32_t)cnt;
    double* nv = normal + 3 * i;
    if (cnt < 3) {
      nv[0] = nv[1] = nv[2] = 0;
      continue;
    }
    const double m[3] = {s1[0] / cnt, s1[1] / cnt, s1[2] / cnt};
    double A[3][3] = {{s2[0] / cnt - m[0] * m[0], s2[1] / cnt - m[0] * m[1], s2[2] / cnt - m[0] * m[2]},
                      {0, s2[3] / cnt - m[1] * m[1], s2[4] / cnt - m[1] * m[2]},
                      {0, 0, s2[5] / cnt - m[2] * m[2]}};
    A[1][0] = A[0][1];
    A[2][0] = A[0][2];
    A[2][1] = A[1][2];
    double w[3], V[3][3];
    jacobi3(A, w, V);
    int k = 0;
    for (int j = 1; j < 3; ++j)
      if (w[j] < w[k]) k = j;
    double len = std::sqrt(V[0][k] * V[0][k] + V[1][k] * V[1][k] + V[2][k] * V[2][k]);
    double sign = V[2][k] < 0 ? -1.0 : 1.0;
    for (int j = 0; j < 3; ++j) nv[j] = len > 0 ? sign * V[j][k] / len : 0.0;
  }
}

void cylinder_stats(const double* pts, int64_t n, const double* core, const double* normal, int64_t n_core,
                    double radius, double half_length, int32_t* count, double* mean, double* stdev) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Grid g(pts, n, std::max(radius, 1e-9));
  const double r2 = radius * radius;
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < n_core; ++i) {
    const double* q = core + 3 * i;
    const double* nv = normal + 3 * i;
    count[i] = 0;
    mean[i] = stdev[i] = nan;
    if (nv[0] == 0 && nv[1] == 0 && nv[2] == 0) continue;
    int64_t a[3], b[3];
    for (int k = 0; k < 3; ++k) {  // bounding box of the cylinder
      const double ext = half_length * std::fabs(nv[k]) + radius * std::sqrt(std::max(0.0, 1 - nv[k] * nv[k]));
      a[k] = (int64_t)std::floor((q[k] - ext - g.lo[k]) / g.cell);
      b[k] = (int64_t)std::floor((q[k] + ext - g.lo[k]) / g.cell);
    }
    double cnt = 0, s = 0, ss = 0;
    g.visit(a, b, [&](int64_t j) {
      const double* p = pts + 3 * j;
      const double d[3] = {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
      const double along = d[0] * nv[0] + d[1] * nv[1] + d[2] * nv[2];
      if (std::fabs(along) > half_length) return;
      if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - along * along > r2) return;
      cnt += 1;
      s += along;
      ss += along * along;
    });
    count[i] = (int32_t)cnt;
    if (cnt > 0) {
      mean[i] = s / cnt;
      stdev[i] = cnt > 1 ? std::sqrt(std::max(0.0, (ss - s * s / cnt) / (cnt - 1))) : 0.0;
    }
  }
}

}  // namespace topolux
