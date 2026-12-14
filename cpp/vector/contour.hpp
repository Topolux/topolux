// Contour lines of a float grid (marching squares) and polygon tests.
#pragma once
#include <cstdint>
#include <vector>

namespace topolux {

// Contour lines of ``grid`` (row-major, NaN = no data) at each level.
// Points are in grid index units: x = column, y = row of the grid nodes.
// Lines keep the higher ground on their right-hand side (x right, y down).
// Output: per line its level index, closed flag and point range
// [offsets[i], offsets[i+1]) into ``xy`` (x, y pairs).
void contour_lines(const float* grid, int64_t nrows, int64_t ncols, const double* levels, int64_t n_levels,
                   std::vector<int32_t>& line_level, std::vector<uint8_t>& line_closed,
                   std::vector<int64_t>& offsets, std::vector<double>& xy);

// Cells whose centres lie inside the polygon (even-odd rule over all rings).
// Rings are ``xy`` vertices [ring_offsets[k], ring_offsets[k+1]), implicitly closed.
void polygon_mask(const double* xy, const int64_t* ring_offsets, int64_t n_rings, double x_left, double y_top,
                  double res, int64_t nrows, int64_t ncols, uint8_t* mask);

// Points inside the polygon (same rule as polygon_mask).
void points_in_polygon(const double* pts, int64_t n, const double* xy, const int64_t* ring_offsets,
                       int64_t n_rings, uint8_t* inside);

}  // namespace topolux
