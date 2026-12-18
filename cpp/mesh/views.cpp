#include "views.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "../common/brown.hpp"

namespace topolux {
namespace {

inline void atomic_min_float(std::atomic<uint32_t>& a, float v) {
  uint32_t nv;
  std::memcpy(&nv, &v, 4);
  uint32_t cur = a.load(std::memory_order_relaxed);
  while (nv < cur && !a.compare_exchange_weak(cur, nv, std::memory_order_relaxed)) {
  }
}

inline float as_float(uint32_t bits) {
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline double edge(double ax, double ay, double bx, double by, double px, double py) {
  return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

}  // namespace

int64_t face_views(const double* V, int64_t nv, const int32_t* F, int64_t nf, const double* brown, const double* R,
                   const double* t, int64_t width, int64_t height, const FaceViewParams& p, float* score, float* uv) {
  const Brown cam(brown);
  std::vector<double> pu(nv), pv(nv), pz(nv);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < nv; ++i) {
    const double X = V[3 * i], Y = V[3 * i + 1], Z = V[3 * i + 2];
    const double xc = R[0] * X + R[1] * Y + R[2] * Z + t[0];
    const double yc = R[3] * X + R[4] * Y + R[5] * Z + t[1];
    const double zc = R[6] * X + R[7] * Y + R[8] * Z + t[2];
    pz[i] = zc;
    if (zc > 0) {
      cam.project(xc / zc, yc / zc, pu[i], pv[i]);
    } else {
      pu[i] = pv[i] = std::numeric_limits<double>::quiet_NaN();
    }
  }
  const double bs = std::max(1.0, p.buffer_scale);
  const int64_t bw = static_cast<int64_t>(std::ceil(width / bs)), bh = static_cast<int64_t>(std::ceil(height / bs));
  float inf = std::numeric_limits<float>::infinity();
  uint32_t inf_bits;
  std::memcpy(&inf_bits, &inf, 4);
  std::vector<std::atomic<uint32_t>> zbuf(static_cast<size_t>(bw * bh));
  for (auto& z : zbuf) z.store(inf_bits, std::memory_order_relaxed);

  auto front = [&](int64_t f) {
    const int32_t a = F[3 * f], b = F[3 * f + 1], c = F[3 * f + 2];
    return pz[a] > 0 && pz[b] > 0 && pz[c] > 0 && std::isfinite(pu[a]) && std::isfinite(pu[b]) &&
           std::isfinite(pu[c]);
  };

  // rasterize faces into the depth buffer, interpolating 1/z in screen space
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t f = 0; f < nf; ++f) {
    if (!front(f)) continue;
    const int32_t a = F[3 * f], b = F[3 * f + 1], c = F[3 * f + 2];
    const double ax = pu[a] / bs, ay = pv[a] / bs, bx = pu[b] / bs, by = pv[b] / bs, cx = pu[c] / bs,
                 cy = pv[c] / bs;
    const double area = edge(ax, ay, bx, by, cx, cy);
    if (std::abs(area) < 1e-12) continue;
    const int64_t x0 = std::max<int64_t>(0, static_cast<int64_t>(std::floor(std::min({ax, bx, cx}))));
    const int64_t x1 = std::min<int64_t>(bw - 1, static_cast<int64_t>(std::ceil(std::max({ax, bx, cx}))));
    const int64_t y0 = std::max<int64_t>(0, static_cast<int64_t>(std::floor(std::min({ay, by, cy}))));
    const int64_t y1 = std::min<int64_t>(bh - 1, static_cast<int64_t>(std::ceil(std::max({ay, by, cy}))));
    const double ia = 1.0 / pz[a], ib = 1.0 / pz[b], ic = 1.0 / pz[c];
    for (int64_t y = y0; y <= y1; ++y) {
      const double py = y + 0.5;
      for (int64_t x = x0; x <= x1; ++x) {
        const double px = x + 0.5;
        const double wa = edge(bx, by, cx, cy, px, py) / area;
        const double wb = edge(cx, cy, ax, ay, px, py) / area;
        const double wc = 1.0 - wa - wb;
        if (wa < -1e-9 || wb < -1e-9 || wc < -1e-9) continue;
        const double inv = wa * ia + wb * ib + wc * ic;
        if (inv <= 0) continue;
        atomic_min_float(zbuf[y * bw + x], static_cast<float>(1.0 / inv));
      }
    }
  }

  const double mu = std::max(p.edge_margin * width, 0.0), mv = std::max(p.edge_margin * height, 0.0);
  // camera center C = -R^T t
  const double C[3] = {-(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]), -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
                       -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2])};
  int64_t usable = 0;
#pragma omp parallel for reduction(+ : usable) schedule(dynamic, 256)
  for (int64_t f = 0; f < nf; ++f) {
    score[f] = 0.0f;
    if (!front(f)) continue;
    const int32_t idx[3] = {F[3 * f], F[3 * f + 1], F[3 * f + 2]};
    bool inside = true;
    for (int q = 0; q < 3; ++q) {
      const double u = pu[idx[q]], v = pv[idx[q]];
      inside &= u >= mu && u <= width - mu && v >= mv && v <= height - mv;
    }
    if (!inside) continue;
    const double* A = V + 3 * idx[0];
    const double* B = V + 3 * idx[1];
    const double* Cc = V + 3 * idx[2];
    const double e1[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]};
    const double e2[3] = {Cc[0] - A[0], Cc[1] - A[1], Cc[2] - A[2]};
    const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    const double g[3] = {(A[0] + B[0] + Cc[0]) / 3, (A[1] + B[1] + Cc[1]) / 3, (A[2] + B[2] + Cc[2]) / 3};
    if (n[0] * (C[0] - g[0]) + n[1] * (C[1] - g[1]) + n[2] * (C[2] - g[2]) <= 0) continue;
    // depth test at the centroid and at three points between it and the corners
    bool visible = true;
    for (int s = 0; s < 4 && visible; ++s) {
      double P[3];
      for (int k = 0; k < 3; ++k) P[k] = s == 0 ? g[k] : 0.4 * g[k] + 0.6 * V[3 * idx[s - 1] + k];
      const double xc = R[0] * P[0] + R[1] * P[1] + R[2] * P[2] + t[0];
      const double yc = R[3] * P[0] + R[4] * P[1] + R[5] * P[2] + t[1];
      const double zc = R[6] * P[0] + R[7] * P[1] + R[8] * P[2] + t[2];
      double u, v;
      cam.project(xc / zc, yc / zc, u, v);
      if (!(std::isfinite(u) && std::isfinite(v))) {
        visible = false;
        break;
      }
      const int64_t bx = std::clamp<int64_t>(static_cast<int64_t>(u / bs), 0, bw - 1);
      const int64_t by = std::clamp<int64_t>(static_cast<int64_t>(v / bs), 0, bh - 1);
      const float zb = as_float(zbuf[by * bw + bx].load(std::memory_order_relaxed));
      visible = zc <= zb + p.depth_tol * zc;
    }
    if (!visible) continue;
    const double area = 0.5 * std::abs(edge(pu[idx[0]], pv[idx[0]], pu[idx[1]], pv[idx[1]], pu[idx[2]], pv[idx[2]]));
    score[f] = static_cast<float>(std::max(area, 1e-6));
    for (int q = 0; q < 3; ++q) {
      uv[6 * f + 2 * q] = static_cast<float>(pu[idx[q]]);
      uv[6 * f + 2 * q + 1] = static_cast<float>(pv[idx[q]]);
    }
    ++usable;
  }
  return usable;
}

}  // namespace topolux
