// Orthomosaic colouring: project DSM cells into one image and keep the
// colour from the image that sees each cell closest to its center.
#pragma once
#include <cstdint>

#include "../common/rolling.hpp"

namespace topolux {

struct OrthoGrid {
  const float* dsm;
  int64_t nrows, ncols;
  double x_left, y_top, res;
};

struct OrthoImage {
  const uint8_t* data;  // h x w x channels, row-major
  int64_t height, width, channels;
  const float* fdata = nullptr;  // float pixels instead of ``data`` (e.g. reflectance); NaN = no data
  RollingShutter shutter;        // motion during the readout (rolling shutter poses)
};

// brown: 12 parameters; R: 3x3 row-major world-to-camera; t: 3.
// best (nrows x ncols) and out (nrows x ncols x channels) are updated in place.
// Returns the number of updated cells.
int64_t ortho_update(const OrthoGrid& grid, const double* brown, const double* R, const double* t,
                     const OrthoImage& image, float* best, uint8_t* out, double edge_margin);

}  // namespace topolux

namespace topolux {

struct TrueOrthoParams {
  double edge_margin = 0.02;   // fraction of the image border not used
  double blend = 0.05;         // softness of the seams in score units; 0 = hard seams
  bool visibility = true;      // occlusion test with a depth buffer of the DSM
  double buffer_scale = 1.0;   // image pixels per depth-buffer pixel (>= 1)
  double occlusion_tol = 1.0;  // m; a cell is hidden when it lies this much behind the buffer
};

// True-orthophoto accumulation of one image. For every visible DSM cell the
// image colour is added with weight exp(-(score - best) / blend), where the
// score is the normalized distance from the image centre and ``best`` the
// lowest score seen so far (the running reference of the weights).
// acc: nrows x ncols x channels float; wsum, best: nrows x ncols.
// Returns the number of cells that received a non-zero weight.
int64_t ortho_accumulate(const OrthoGrid& grid, const double* brown, const double* R, const double* t,
                         const OrthoImage& image, const TrueOrthoParams& p, float* best, float* wsum, float* acc);

}  // namespace topolux
