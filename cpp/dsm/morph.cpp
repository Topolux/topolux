#include "morph.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace topolux {
namespace {

// 1-D running min/max over a window of 2r+1 with stride access.
void line_filter(float* data, int64_t n, int64_t stride, int r, bool take_max, std::vector<float>& f,
                 std::vector<float>& g, std::vector<float>& h) {
  const int64_t k = 2 * (int64_t)r + 1;
  const int64_t len = ((n + 2 * r + k - 1) / k) * k;
  const float ident = take_max ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
  f.assign(len, ident);
  for (int64_t i = 0; i < n; ++i) f[i + r] = data[i * stride];
  g.resize(len);
  h.resize(len);
  auto op = [take_max](float a, float b) { return take_max ? std::max(a, b) : std::min(a, b); };
  for (int64_t b = 0; b < len; b += k) {
    g[b] = f[b];
    for (int64_t i = b + 1; i < b + k; ++i) g[i] = op(g[i - 1], f[i]);
    h[b + k - 1] = f[b + k - 1];
    for (int64_t i = b + k - 2; i >= b; --i) h[i] = op(h[i + 1], f[i]);
  }
  // window of output i covers f[i .. i + 2r]
  for (int64_t i = 0; i < n; ++i) data[i * stride] = op(h[i], g[i + 2 * r]);
}

}  // namespace

void minmax_filter(float* grid, int64_t nrows, int64_t ncols, int radius, bool take_max) {
  if (radius <= 0 || nrows <= 0 || ncols <= 0) return;
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    std::vector<float> f, g, h;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t r = 0; r < nrows; ++r) line_filter(grid + r * ncols, ncols, 1, radius, take_max, f, g, h);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t c = 0; c < ncols; ++c) line_filter(grid + c, nrows, ncols, radius, take_max, f, g, h);
  }
}

}  // namespace topolux
