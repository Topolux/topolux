#include "ortho.hpp"

#include <algorithm>
#include <cmath>

#include "../common/brown.hpp"

namespace topolux {

int64_t ortho_update(const OrthoGrid& g, const double* brown, const double* R, const double* t,
                     const OrthoImage& im, float* best, uint8_t* out, double edge_margin) {
  const Brown cam(brown);
  const int64_t w = im.width, h = im.height, ch = im.channels;
  const double mu = std::max(edge_margin * w, 0.0), mv = std::max(edge_margin * h, 0.0);
  const double umax = std::min(w - 1 - mu, static_cast<double>(w - 1));
  const double vmax = std::min(h - 1 - mv, static_cast<double>(h - 1));
  const double hw = 0.5 * w, hh = 0.5 * h;
  int64_t updated = 0;

#pragma omp parallel for reduction(+ : updated) schedule(dynamic, 16)
  for (int64_t r = 0; r < g.nrows; ++r) {
    const double Y = g.y_top - (r + 0.5) * g.res;
    for (int64_t c = 0; c < g.ncols; ++c) {
      const int64_t k = r * g.ncols + c;
      const float zf = g.dsm[k];
      if (!std::isfinite(zf)) continue;
      const double X = g.x_left + (c + 0.5) * g.res, Z = zf;
      const double xc = R[0] * X + R[1] * Y + R[2] * Z + t[0];
      const double yc = R[3] * X + R[4] * Y + R[5] * Z + t[1];
      const double zc = R[6] * X + R[7] * Y + R[8] * Z + t[2];
      if (zc <= 0) continue;
      double u, v;
      cam.project(xc / zc, yc / zc, u, v);
      u -= 0.5;  // pixel-center indexing
      v -= 0.5;
      if (!(u >= mu && u <= umax && v >= mv && v <= vmax)) continue;
      const double du = (u + 0.5 - hw) / hw, dv = (v + 0.5 - hh) / hh;
      const float score = static_cast<float>(std::sqrt((du * du + dv * dv) / 2.0));
      if (!(score < best[k])) continue;
      int64_t u0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(u)), 0, std::max<int64_t>(w - 2, 0));
      int64_t v0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(v)), 0, std::max<int64_t>(h - 2, 0));
      const int64_t u1 = std::min(u0 + 1, w - 1), v1 = std::min(v0 + 1, h - 1);
      const double fu = u - u0, fv = v - v0;
      const uint8_t* p00 = im.data + (v0 * w + u0) * ch;
      const uint8_t* p01 = im.data + (v0 * w + u1) * ch;
      const uint8_t* p10 = im.data + (v1 * w + u0) * ch;
      const uint8_t* p11 = im.data + (v1 * w + u1) * ch;
      uint8_t* o = out + k * ch;
      for (int64_t q = 0; q < ch; ++q) {
        const double val = p00[q] * (1 - fu) * (1 - fv) + p01[q] * fu * (1 - fv) + p10[q] * (1 - fu) * fv +
                           p11[q] * fu * fv;
        o[q] = static_cast<uint8_t>(std::clamp(std::nearbyint(val), 0.0, 255.0));
      }
      best[k] = score;
      ++updated;
    }
  }
  return updated;
}

}  // namespace topolux
