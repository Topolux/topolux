// Which mesh faces an image sees, and how well (for texturing).
#pragma once

#include <cstdint>

namespace topolux {

struct FaceViewParams {
  double buffer_scale = 1.0;  // depth-buffer pixel size in image pixels
  double depth_tol = 0.01;    // relative depth tolerance of the visibility test
  double edge_margin = 0.01;  // fraction of the image border not used
};

// V: nv x 3 vertices (world), F: nf x 3 vertex indices. For every face that is
// in front of the camera, inside the image, facing it and not hidden by other
// faces, score[f] = projected area in pixels and uv[f] = the 3 corners in pixel
// coordinates (u, v); otherwise score[f] = 0. Returns the number of usable faces.
int64_t face_views(const double* V, int64_t nv, const int32_t* F, int64_t nf, const double* brown, const double* R,
                   const double* t, int64_t width, int64_t height, const FaceViewParams& p, float* score, float* uv);

}  // namespace topolux
