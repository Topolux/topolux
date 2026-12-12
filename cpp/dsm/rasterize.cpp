#include "rasterize.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace topolux {

Reducer parse_reducer(const std::string& name) {
  if (name == "max") return Reducer::Max;
  if (name == "min") return Reducer::Min;
  if (name == "mean") return Reducer::Mean;
  throw std::invalid_argument("reducer must be one of max, min, mean");
}

void rasterize(const double* xyz, int64_t n, double x_left, double y_top, double res, int64_t nrows,
               int64_t ncols, Reducer reducer, float* grid, int32_t* count) {
  const int64_t cells = nrows * ncols;
  // Accumulate in double; one serial pass is memory bound and fast.
  std::vector<double> acc(cells, reducer == Reducer::Mean ? 0.0
                                 : reducer == Reducer::Max ? -std::numeric_limits<double>::infinity()
                                                           : std::numeric_limits<double>::infinity());
  for (int64_t c = 0; c < cells; ++c) count[c] = 0;
  const double inv = 1.0 / res;
  for (int64_t i = 0; i < n; ++i) {
    const double x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
    if (!std::isfinite(z)) continue;
    const double fc = std::floor((x - x_left) * inv);
    const double fr = std::floor((y_top - y) * inv);
    if (fc < 0 || fr < 0 || fc >= static_cast<double>(ncols) || fr >= static_cast<double>(nrows)) continue;
    const int64_t k = static_cast<int64_t>(fr) * ncols + static_cast<int64_t>(fc);
    count[k] += 1;
    switch (reducer) {
      case Reducer::Max: if (z > acc[k]) acc[k] = z; break;
      case Reducer::Min: if (z < acc[k]) acc[k] = z; break;
      case Reducer::Mean: acc[k] += z; break;
    }
  }
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (int64_t c = 0; c < cells; ++c) {
    if (count[c] == 0) {
      grid[c] = nan;
    } else {
      grid[c] = static_cast<float>(reducer == Reducer::Mean ? acc[c] / count[c] : acc[c]);
    }
  }
}

void fill_nodata(float* grid, int64_t nrows, int64_t ncols, int iterations) {
  std::vector<float> src(grid, grid + nrows * ncols);
  for (int it = 0; it < iterations; ++it) {
    int64_t updated = 0, remaining = 0;
#pragma omp parallel for reduction(+ : updated, remaining) schedule(static)
    for (int64_t r = 0; r < nrows; ++r) {
      for (int64_t c = 0; c < ncols; ++c) {
        const int64_t k = r * ncols + c;
        if (!std::isnan(src[k])) continue;
        float s = 0.f, w = 0.f;
        for (int dr = -1; dr <= 1; ++dr) {
          const int64_t rr = r + dr;
          if (rr < 0 || rr >= nrows) continue;
          for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) continue;
            const int64_t cc = c + dc;
            if (cc < 0 || cc >= ncols) continue;
            const float v = src[rr * ncols + cc];
            if (!std::isnan(v)) { s += v; w += 1.f; }
          }
        }
        if (w > 0.f) { grid[k] = s / w; ++updated; } else { ++remaining; }
      }
    }
    if (updated == 0) break;
    std::copy(grid, grid + nrows * ncols, src.begin());
    if (remaining == 0) break;
  }
}

}  // namespace topolux
