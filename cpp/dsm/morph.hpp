// Grayscale morphology on float grids (square structuring element).
#pragma once
#include <cstdint>

namespace topolux {

// In-place minimum (erosion) or maximum (dilation) over a (2r+1)^2 window.
// Cells outside the grid are ignored. O(1) per cell (van Herk / Gil-Werman).
void minmax_filter(float* grid, int64_t nrows, int64_t ncols, int radius, bool take_max);

}  // namespace topolux
