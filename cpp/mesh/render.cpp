#include "render.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace topolux {

namespace {

struct Vert {
  double x, y, z;  // camera coordinates
  double u, v;     // texture coordinates
};

struct Tri {
  double sx[3], sy[3], iz[3], uz[3], vz[3];
  int32_t face;
  int32_t ymin, ymax;
};

inline Vert lerp(const Vert& a, const Vert& b, double s) {
  return {a.x + s * (b.x - a.x), a.y + s * (b.y - a.y), a.z + s * (b.z - a.z), a.u + s * (b.u - a.u),
          a.v + s * (b.v - a.v)};
}

// Clip a triangle against z >= near; returns the number of polygon corners (0, 3 or 4).
int clip_near(const Vert in[3], double near, Vert out[4]) {
  int n = 0;
  for (int i = 0; i < 3; ++i) {
    const Vert& a = in[i];
    const Vert& b = in[(i + 1) % 3];
    const bool ia = a.z >= near, ib = b.z >= near;
    if (ia) out[n++] = a;
    if (ia != ib) out[n++] = lerp(a, b, (near - a.z) / (b.z - a.z));
  }
  return n;
}

inline void sample(const TexturePages& tex, int32_t p, double u, double v, double out[3]) {
  const int32_t w = tex.width[p], h = tex.height[p];
  const uint8_t* img = tex.data + tex.offset[p];
  double x = u * w - 0.5, y = (1.0 - v) * h - 0.5;
  x = std::min(std::max(x, 0.0), static_cast<double>(w - 1));
  y = std::min(std::max(y, 0.0), static_cast<double>(h - 1));
  const int32_t x0 = static_cast<int32_t>(x), y0 = static_cast<int32_t>(y);
  const int32_t x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
  const double fx = x - x0, fy = y - y0;
  for (int c = 0; c < 3; ++c) {
    const double a = img[(static_cast<int64_t>(y0) * w + x0) * 3 + c], b = img[(static_cast<int64_t>(y0) * w + x1) * 3 + c];
    const double d = img[(static_cast<int64_t>(y1) * w + x0) * 3 + c], e = img[(static_cast<int64_t>(y1) * w + x1) * 3 + c];
    out[c] = (a * (1 - fx) + b * fx) * (1 - fy) + (d * (1 - fx) + e * fx) * fy;
  }
}

}  // namespace

void render_mesh(const double* V, int64_t nv, const int32_t* F, int64_t nf, const float* uv, const int32_t* page,
                 const TexturePages& tex, const uint8_t* face_rgb, const RenderView& view, uint8_t* rgb, float* depth,
                 int32_t* face) {
  (void)nv;
  const int64_t W = view.width, H = view.height;
  for (int64_t i = 0; i < W * H; ++i) {
    depth[i] = std::numeric_limits<float>::infinity();
    face[i] = -1;
    for (int c = 0; c < 3; ++c) rgb[3 * i + c] = view.background[c];
  }
  if (nf == 0 || W <= 0 || H <= 0) return;
  const double* R = view.R;
  // 1. clip and project every face (one or two screen triangles)
  std::vector<int8_t> count(nf, 0);
  std::vector<Tri> tris0(2 * nf);
#pragma omp parallel for schedule(static)
  for (int64_t f = 0; f < nf; ++f) {
    Vert c[3];
    for (int k = 0; k < 3; ++k) {
      const double* p = V + 3 * static_cast<int64_t>(F[3 * f + k]);
      const double d[3] = {p[0] - view.cam[0], p[1] - view.cam[1], p[2] - view.cam[2]};
      c[k].x = R[0] * d[0] + R[1] * d[1] + R[2] * d[2];
      c[k].y = R[3] * d[0] + R[4] * d[1] + R[5] * d[2];
      c[k].z = R[6] * d[0] + R[7] * d[1] + R[8] * d[2];
      c[k].u = uv ? uv[6 * f + 2 * k] : 0.0;
      c[k].v = uv ? uv[6 * f + 2 * k + 1] : 0.0;
    }
    Vert poly[4];
    const int n = clip_near(c, view.near_z, poly);
    int m = 0;
    for (int s = 0; s + 2 < n; ++s, ++m) {  // fan: (0, 1, 2) and (0, 2, 3)
      const Vert* q[3] = {&poly[0], &poly[s + 1], &poly[s + 2]};
      Tri& t = tris0[2 * f + m];
      double y0 = 1e300, y1 = -1e300;
      for (int k = 0; k < 3; ++k) {
        const double iz = 1.0 / q[k]->z;
        t.sx[k] = view.f * q[k]->x * iz + view.cx;
        t.sy[k] = view.f * q[k]->y * iz + view.cy;
        t.iz[k] = iz;
        t.uz[k] = q[k]->u * iz;
        t.vz[k] = q[k]->v * iz;
        y0 = std::min(y0, t.sy[k]);
        y1 = std::max(y1, t.sy[k]);
      }
      t.face = static_cast<int32_t>(f);
      t.ymin = static_cast<int32_t>(std::max(0.0, std::ceil(y0 - 0.5)));
      t.ymax = static_cast<int32_t>(std::min(static_cast<double>(H - 1), std::floor(y1 - 0.5)));
    }
    count[f] = static_cast<int8_t>(m);
  }
  std::vector<Tri> tris;
  tris.reserve(nf);
  for (int64_t f = 0; f < nf; ++f)
    for (int m = 0; m < count[f]; ++m)
      if (tris0[2 * f + m].ymin <= tris0[2 * f + m].ymax) tris.push_back(tris0[2 * f + m]);
  std::vector<Tri>().swap(tris0);
  // 2. rasterize in bands of rows, each band by one thread
  const int64_t band = 16;
  const int64_t nbands = (H + band - 1) / band;
  std::vector<std::vector<int32_t>> bins(nbands);
  for (size_t i = 0; i < tris.size(); ++i)
    for (int64_t b = tris[i].ymin / band; b <= tris[i].ymax / band; ++b) bins[b].push_back(static_cast<int32_t>(i));
#pragma omp parallel for schedule(dynamic, 1)
  for (int64_t b = 0; b < nbands; ++b) {
    const int64_t r0 = b * band, r1 = std::min(H, r0 + band);
    for (const int32_t ti : bins[b]) {
      const Tri& t = tris[ti];
      const double area = (t.sx[1] - t.sx[0]) * (t.sy[2] - t.sy[0]) - (t.sx[2] - t.sx[0]) * (t.sy[1] - t.sy[0]);
      if (std::fabs(area) < 1e-12) continue;
      const double xmin = std::min({t.sx[0], t.sx[1], t.sx[2]}), xmax = std::max({t.sx[0], t.sx[1], t.sx[2]});
      const int64_t c0 = std::max<int64_t>(0, static_cast<int64_t>(std::ceil(xmin - 0.5)));
      const int64_t c1 = std::min<int64_t>(W - 1, static_cast<int64_t>(std::floor(xmax - 0.5)));
      const int64_t y0 = std::max<int64_t>(r0, t.ymin), y1 = std::min<int64_t>(r1 - 1, t.ymax);
      const int32_t f = t.face;
      double flat[3] = {200, 200, 200};
      double shade = 1.0;
      const bool textured = uv != nullptr && page != nullptr && page[f] >= 0 && page[f] < tex.n;
      if (!textured) {
        if (face_rgb)
          for (int c = 0; c < 3; ++c) flat[c] = face_rgb[3 * f + c];
        const double* A = V + 3 * static_cast<int64_t>(F[3 * f]);
        const double* B = V + 3 * static_cast<int64_t>(F[3 * f + 1]);
        const double* C = V + 3 * static_cast<int64_t>(F[3 * f + 2]);
        const double e1[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]}, e2[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
        double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double ln = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        const double cosv = ln > 0 ? std::fabs(n[0] * R[6] + n[1] * R[7] + n[2] * R[8]) / ln : 1.0;
        shade = 0.45 + 0.55 * cosv;
      }
      for (int64_t y = y0; y <= y1; ++y) {
        const double py = y + 0.5;
        for (int64_t x = c0; x <= c1; ++x) {
          const double px = x + 0.5;
          const double w0 = ((t.sx[1] - px) * (t.sy[2] - py) - (t.sx[2] - px) * (t.sy[1] - py)) / area;
          const double w1 = ((t.sx[2] - px) * (t.sy[0] - py) - (t.sx[0] - px) * (t.sy[2] - py)) / area;
          const double w2 = 1.0 - w0 - w1;
          if (w0 < 0 || w1 < 0 || w2 < 0) continue;
          const double iz = w0 * t.iz[0] + w1 * t.iz[1] + w2 * t.iz[2];
          const float z = static_cast<float>(1.0 / iz);
          const int64_t k = y * W + x;
          if (!(z < depth[k])) continue;
          depth[k] = z;
          face[k] = f;
          double col[3];
          if (textured) {
            const double u = (w0 * t.uz[0] + w1 * t.uz[1] + w2 * t.uz[2]) / iz;
            const double v = (w0 * t.vz[0] + w1 * t.vz[1] + w2 * t.vz[2]) / iz;
            sample(tex, page[f], u, v, col);
          } else {
            for (int c = 0; c < 3; ++c) col[c] = flat[c] * shade;
          }
          for (int c = 0; c < 3; ++c)
            rgb[3 * k + c] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, std::round(col[c]))));
        }
      }
    }
  }
}

}  // namespace topolux
