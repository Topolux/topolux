#include "contour.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace topolux {
namespace {

// Edge keys: horizontal edge from node (r, c) to (r, c + 1) is 2 * (r * ncols + c),
// vertical edge from node (r, c) to (r + 1, c) is 2 * (r * ncols + c) + 1.
struct Seg {
  int64_t a, b;  // start and end edge keys
};

struct Level {
  std::vector<int32_t> closed;
  std::vector<int64_t> offsets{0};
  std::vector<double> xy;
};

inline void point_of(const float* g, int64_t ncols, int64_t key, double L, double& x, double& y) {
  const int64_t node = key >> 1;
  const int64_t r = node / ncols, c = node % ncols;
  const double v0 = g[node];
  if ((key & 1) == 0) {
    const double v1 = g[node + 1];
    x = c + (L - v0) / (v1 - v0);
    y = static_cast<double>(r);
  } else {
    const double v1 = g[node + ncols];
    x = static_cast<double>(c);
    y = r + (L - v0) / (v1 - v0);
  }
}

void trace_level(const float* g, int64_t nrows, int64_t ncols, double L, Level& out) {
  std::vector<Seg> segs;
  for (int64_t r = 0; r + 1 < nrows; ++r) {
    for (int64_t c = 0; c + 1 < ncols; ++c) {
      const int64_t n0 = r * ncols + c;
      const float v[4] = {g[n0], g[n0 + 1], g[n0 + ncols + 1], g[n0 + ncols]};
      if (std::isnan(v[0]) || std::isnan(v[1]) || std::isnan(v[2]) || std::isnan(v[3])) continue;
      bool up[4];
      int idx = 0;
      for (int k = 0; k < 4; ++k) {
        up[k] = v[k] >= L;
        idx |= int(up[k]) << k;
      }
      if (idx == 0 || idx == 15) continue;
      // clockwise edges T (0->1), R (1->2), B (2->3), L (3->0) and their keys
      const int64_t key[4] = {2 * n0, 2 * (n0 + 1) + 1, 2 * (n0 + ncols), 2 * n0 + 1};
      const int first[4] = {0, 1, 2, 3};
      auto add = [&](int e1, int e2) {
        // the segment starts on the edge whose first clockwise corner is above the level
        if (up[first[e1]])
          segs.push_back({key[e1], key[e2]});
        else
          segs.push_back({key[e2], key[e1]});
      };
      if (idx == 5 || idx == 10) {
        const double centre = 0.25 * (double(v[0]) + v[1] + v[2] + v[3]);
        const bool cut13 = (idx == 5) == (centre >= L);  // segments cut off corners 1 and 3
        if (cut13) {
          add(0, 1);
          add(2, 3);
        } else {
          add(3, 0);
          add(1, 2);
        }
        continue;
      }
      int e[2], n = 0;
      for (int k = 0; k < 4; ++k)
        if (up[k] != up[(k + 1) & 3]) e[n++] = k;
      add(e[0], e[1]);
    }
  }
  const int64_t ns = static_cast<int64_t>(segs.size());
  std::unordered_map<int64_t, int64_t> start_of;
  std::unordered_set<int64_t> ends;
  start_of.reserve(ns * 2);
  ends.reserve(ns * 2);
  for (int64_t i = 0; i < ns; ++i) {
    start_of.emplace(segs[i].a, i);
    ends.insert(segs[i].b);
  }
  std::vector<uint8_t> seen(ns, 0);
  auto push = [&](double x, double y) {
    const size_t m = out.xy.size();
    const int64_t begin = out.offsets.back();
    if (static_cast<int64_t>(m / 2) > begin && std::fabs(out.xy[m - 2] - x) < 1e-12 &&
        std::fabs(out.xy[m - 1] - y) < 1e-12)
      return;
    out.xy.push_back(x);
    out.xy.push_back(y);
  };
  auto walk = [&](int64_t i, bool closed) {
    const int64_t first_seg = i;
    double x, y;
    int64_t last = i;
    while (i >= 0 && !seen[i]) {
      seen[i] = 1;
      point_of(g, ncols, segs[i].a, L, x, y);
      push(x, y);
      last = i;
      auto it = start_of.find(segs[i].b);
      i = it == start_of.end() ? -1 : it->second;
    }
    point_of(g, ncols, closed ? segs[first_seg].a : segs[last].b, L, x, y);
    push(x, y);
    const int64_t npts = static_cast<int64_t>(out.xy.size() / 2) - out.offsets.back();
    if (npts < 2) {  // degenerate line at a node exactly on the level
      out.xy.resize(out.offsets.back() * 2);
      return;
    }
    out.closed.push_back(closed ? 1 : 0);
    out.offsets.push_back(out.xy.size() / 2);
  };
  for (int64_t i = 0; i < ns; ++i)
    if (!seen[i] && !ends.count(segs[i].a)) walk(i, false);
  for (int64_t i = 0; i < ns; ++i)
    if (!seen[i]) walk(i, true);
}

inline void crossings(const double* xy, const int64_t* ro, int64_t n_rings, double y, std::vector<double>& xs) {
  xs.clear();
  for (int64_t k = 0; k < n_rings; ++k) {
    const int64_t b = ro[k], e = ro[k + 1];
    for (int64_t i = b; i < e; ++i) {
      const int64_t j = i + 1 < e ? i + 1 : b;
      const double y1 = xy[2 * i + 1], y2 = xy[2 * j + 1];
      if ((y1 > y) != (y2 > y)) {
        const double x1 = xy[2 * i], x2 = xy[2 * j];
        xs.push_back(x1 + (y - y1) * (x2 - x1) / (y2 - y1));
      }
    }
  }
  std::sort(xs.begin(), xs.end());
}

}  // namespace

void contour_lines(const float* grid, int64_t nrows, int64_t ncols, const double* levels, int64_t n_levels,
                   std::vector<int32_t>& line_level, std::vector<uint8_t>& line_closed,
                   std::vector<int64_t>& offsets, std::vector<double>& xy) {
  std::vector<Level> per(n_levels);
#pragma omp parallel for schedule(dynamic, 1)
  for (int64_t k = 0; k < n_levels; ++k) trace_level(grid, nrows, ncols, levels[k], per[k]);
  offsets.assign(1, 0);
  for (int64_t k = 0; k < n_levels; ++k) {
    const Level& lv = per[k];
    const int64_t base = static_cast<int64_t>(xy.size() / 2);
    for (size_t i = 0; i < lv.closed.size(); ++i) {
      line_level.push_back(static_cast<int32_t>(k));
      line_closed.push_back(static_cast<uint8_t>(lv.closed[i]));
      offsets.push_back(base + lv.offsets[i + 1]);
    }
    xy.insert(xy.end(), lv.xy.begin(), lv.xy.end());
  }
}

void polygon_mask(const double* xy, const int64_t* ring_offsets, int64_t n_rings, double x_left, double y_top,
                  double res, int64_t nrows, int64_t ncols, uint8_t* mask) {
#pragma omp parallel
  {
    std::vector<double> xs;
#pragma omp for schedule(static)
    for (int64_t r = 0; r < nrows; ++r) {
      uint8_t* row = mask + r * ncols;
      std::fill(row, row + ncols, uint8_t(0));
      crossings(xy, ring_offsets, n_rings, y_top - (r + 0.5) * res, xs);
      for (size_t i = 0; i + 1 < xs.size(); i += 2) {
        // cells whose centre x_left + (c + 0.5) res lies in [xs[i], xs[i+1])
        const int64_t c0 = std::max<int64_t>(0, static_cast<int64_t>(std::ceil((xs[i] - x_left) / res - 0.5)));
        const int64_t c1 =
            std::min<int64_t>(ncols, static_cast<int64_t>(std::ceil((xs[i + 1] - x_left) / res - 0.5)));
        for (int64_t c = c0; c < c1; ++c) row[c] = 1;
      }
    }
  }
}

void points_in_polygon(const double* pts, int64_t n, const double* xy, const int64_t* ring_offsets,
                       int64_t n_rings, uint8_t* inside) {
#pragma omp parallel for schedule(static)
  for (int64_t p = 0; p < n; ++p) {
    const double x = pts[2 * p], y = pts[2 * p + 1];
    bool in = false;
    for (int64_t k = 0; k < n_rings; ++k) {
      const int64_t b = ring_offsets[k], e = ring_offsets[k + 1];
      for (int64_t i = b; i < e; ++i) {
        const int64_t j = i + 1 < e ? i + 1 : b;
        const double y1 = xy[2 * i + 1], y2 = xy[2 * j + 1];
        if ((y1 > y) != (y2 > y)) {
          const double x1 = xy[2 * i], x2 = xy[2 * j];
          if (x < x1 + (y - y1) * (x2 - x1) / (y2 - y1)) in = !in;
        }
      }
    }
    inside[p] = in ? 1 : 0;
  }
}

}  // namespace topolux
