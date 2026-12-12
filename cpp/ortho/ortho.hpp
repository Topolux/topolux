// Orthomosaic colouring: project DSM cells into one image and keep the
// colour from the image that sees each cell closest to its center.
#pragma once
#include <cstdint>

namespace topolux {

struct OrthoGrid {
  const float* dsm;
  int64_t nrows, ncols;
  double x_left, y_top, res;
};

struct OrthoImage {
  const uint8_t* data;  // h x w x channels, row-major
  int64_t height, width, channels;
};

// brown: 12 parameters; R: 3x3 row-major world-to-camera; t: 3.
// best (nrows x ncols) and out (nrows x ncols x channels) are updated in place.
// Returns the number of updated cells.
int64_t ortho_update(const OrthoGrid& grid, const double* brown, const double* R, const double* t,
                     const OrthoImage& image, float* best, uint8_t* out, double edge_margin);

}  // namespace topolux
