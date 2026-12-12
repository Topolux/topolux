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

#include <atomic>
#include <cstring>
#include <limits>
#include <vector>

namespace topolux {
namespace {

inline void atomic_min_float(std::atomic<uint32_t>& a, float v) {
  // valid for non-negative floats: their bit patterns sort like the values
  uint32_t nv;
  std::memcpy(&nv, &v, 4);
  uint32_t cur = a.load(std::memory_order_relaxed);
  while (nv < cur && !a.compare_exchange_weak(cur, nv, std::memory_order_relaxed)) {
  }
}

struct Projected {
  double u, v, z;
};

inline bool project_cell(const OrthoGrid& g, const Brown& cam, const double* R, const double* t, int64_t r,
                         int64_t c, Projected& out) {
  const float zf = g.dsm[r * g.ncols + c];
  if (!std::isfinite(zf)) return false;
  const double X = g.x_left + (c + 0.5) * g.res, Y = g.y_top - (r + 0.5) * g.res, Z = zf;
  const double xc = R[0] * X + R[1] * Y + R[2] * Z + t[0];
  const double yc = R[3] * X + R[4] * Y + R[5] * Z + t[1];
  const double zc = R[6] * X + R[7] * Y + R[8] * Z + t[2];
  if (zc <= 0) return false;
  cam.project(xc / zc, yc / zc, out.u, out.v);
  out.z = zc;
  return true;
}

}  // namespace

int64_t ortho_accumulate(const OrthoGrid& g, const double* brown, const double* R, const double* t,
                         const OrthoImage& im, const TrueOrthoParams& p, float* best, float* wsum, float* acc) {
  const Brown cam(brown);
  const int64_t w = im.width, h = im.height, ch = im.channels;
  const double mu = std::max(p.edge_margin * w, 0.0), mv = std::max(p.edge_margin * h, 0.0);
  const double hw = 0.5 * w, hh = 0.5 * h;
  const double bs = std::max(1.0, p.buffer_scale);
  const int64_t bw = (int64_t)std::ceil(w / bs), bh = (int64_t)std::ceil(h / bs);

  std::vector<std::atomic<uint32_t>> depth;
  if (p.visibility) {
    depth = std::vector<std::atomic<uint32_t>>(bw * bh);
    const float inf = std::numeric_limits<float>::infinity();
    uint32_t inf_bits;
    std::memcpy(&inf_bits, &inf, 4);
    for (auto& d : depth) d.store(inf_bits, std::memory_order_relaxed);
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t r = 0; r < g.nrows; ++r) {
      Projected q;
      for (int64_t c = 0; c < g.ncols; ++c) {
        if (!project_cell(g, cam, R, t, r, c, q)) continue;
        if (!(q.u >= 0 && q.u < w && q.v >= 0 && q.v < h)) continue;
        const int64_t bu = (int64_t)(q.u / bs), bv = (int64_t)(q.v / bs);
        atomic_min_float(depth[bv * bw + bu], (float)q.z);
      }
    }
  }
  const double tau = p.blend;
  const double cutoff = tau > 0 ? 8.0 * tau : 0.0;
  int64_t used = 0;
#pragma omp parallel for reduction(+ : used) schedule(dynamic, 16)
  for (int64_t r = 0; r < g.nrows; ++r) {
    Projected q;
    for (int64_t c = 0; c < g.ncols; ++c) {
      if (!project_cell(g, cam, R, t, r, c, q)) continue;
      if (!(q.u >= mu && q.u <= w - mu && q.v >= mv && q.v <= h - mv)) continue;
      if (p.visibility) {
        const int64_t bu = std::min<int64_t>((int64_t)(q.u / bs), bw - 1);
        const int64_t bv = std::min<int64_t>((int64_t)(q.v / bs), bh - 1);
        uint32_t bits = depth[bv * bw + bu].load(std::memory_order_relaxed);
        float zb;
        std::memcpy(&zb, &bits, 4);
        if (q.z > zb + p.occlusion_tol) continue;
      }
      const double du = (q.u - hw) / hw, dv = (q.v - hh) / hh;
      const float score = (float)std::sqrt((du * du + dv * dv) / 2.0);
      // bilinear sample at pixel-centre coordinates
      const double uc = q.u - 0.5, vc = q.v - 0.5;
      int64_t u0 = std::clamp<int64_t>((int64_t)std::floor(uc), 0, std::max<int64_t>(w - 2, 0));
      int64_t v0 = std::clamp<int64_t>((int64_t)std::floor(vc), 0, std::max<int64_t>(h - 2, 0));
      const int64_t u1 = std::min(u0 + 1, w - 1), v1 = std::min(v0 + 1, h - 1);
      const double fu = std::clamp(uc - u0, 0.0, 1.0), fv = std::clamp(vc - v0, 0.0, 1.0);
      const int64_t i00 = (v0 * w + u0) * ch, i01 = (v0 * w + u1) * ch;
      const int64_t i10 = (v1 * w + u0) * ch, i11 = (v1 * w + u1) * ch;
      const double w00 = (1 - fu) * (1 - fv), w01 = fu * (1 - fv), w10 = (1 - fu) * fv, w11 = fu * fv;
      if (im.fdata) {  // masked float pixel: leave the cell to other images
        const float* d = im.fdata;
        bool finite = true;
        for (int64_t s = 0; s < ch && finite; ++s)
          finite = std::isfinite(d[i00 + s]) && std::isfinite(d[i01 + s]) && std::isfinite(d[i10 + s]) &&
                   std::isfinite(d[i11 + s]);
        if (!finite) continue;
      }
      const int64_t k = r * g.ncols + c;
      float* a = acc + k * ch;
      if (tau <= 0) {
        if (!(score < best[k])) continue;
        best[k] = score;
        wsum[k] = 0.0f;
        // the bilinear sample below adds the colour with weight 1
        for (int64_t s = 0; s < ch; ++s) a[s] = 0.0f;
      } else {
        if (score - best[k] > cutoff) continue;
        if (score < best[k]) {
          if (std::isfinite(best[k])) {
            const float f = (float)std::exp(-(best[k] - score) / tau);
            wsum[k] *= f;
            for (int64_t s = 0; s < ch; ++s) a[s] *= f;
          }
          best[k] = score;
        }
      }
      const float wgt = tau <= 0 ? 1.0f : (float)std::exp(-(score - best[k]) / tau);
      if (im.fdata) {
        const float* d = im.fdata;
        for (int64_t s = 0; s < ch; ++s)
          a[s] += wgt * (float)(d[i00 + s] * w00 + d[i01 + s] * w01 + d[i10 + s] * w10 + d[i11 + s] * w11);
      } else {
        const uint8_t* d = im.data;
        for (int64_t s = 0; s < ch; ++s)
          a[s] += wgt * (float)(d[i00 + s] * w00 + d[i01 + s] * w01 + d[i10 + s] * w10 + d[i11 + s] * w11);
      }
      wsum[k] += wgt;
      ++used;
    }
  }
  return used;
}

}  // namespace topolux
