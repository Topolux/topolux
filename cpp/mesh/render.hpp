// Software rendering of a (textured) triangle mesh: colour, depth and face id
// per pixel. Needs no OpenGL, so the 3D drawing view runs on every computer.
#pragma once

#include <cstdint>

namespace topolux {

struct RenderView {
  double cam[3];  // camera centre
  double R[9];    // world to camera rotation, rows: right, down, forward
  double f;       // focal length in pixels
  double cx, cy;  // principal point in pixels (pixel centres at i + 0.5)
  int64_t width, height;
  double near_z;  // near clipping distance
  uint8_t background[3];
};

struct TexturePages {
  const uint8_t* data = nullptr;   // all pages, RGB, one after the other
  const int64_t* offset = nullptr;  // byte offset of each page
  const int32_t* width = nullptr;
  const int32_t* height = nullptr;
  int64_t n = 0;
};

// V: nv x 3, F: nf x 3; uv: nf x 3 x 2 (OBJ convention, v = 0 at the bottom)
// and page: nf, or null for an untextured mesh; face_rgb: nf x 3 or null
// (light grey). Faces without texture are shaded by their angle to the view.
// rgb: height x width x 3, depth: height x width (distance along the view
// axis, +inf where empty), face: height x width (-1 where empty).
void render_mesh(const double* V, int64_t nv, const int32_t* F, int64_t nf, const float* uv, const int32_t* page,
                 const TexturePages& tex, const uint8_t* face_rgb, const RenderView& view, uint8_t* rgb, float* depth,
                 int32_t* face);

}  // namespace topolux
