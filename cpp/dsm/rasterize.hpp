// Point-to-grid rasterization and hole filling for DSM generation.
#pragma once
#include <cstdint>
#include <string>

namespace topolux {

enum class Reducer { Max, Min, Mean };

Reducer parse_reducer(const std::string& name);

// xyz: n x 3 row-major. grid: nrows x ncols (NaN = nodata). count: nrows x ncols.
void rasterize(const double* xyz, int64_t n, double x_left, double y_top, double res, int64_t nrows,
               int64_t ncols, Reducer reducer, float* grid, int32_t* count);

// Fill NaN cells with the mean of valid 8-neighbours, one ring per iteration.
void fill_nodata(float* grid, int64_t nrows, int64_t ncols, int iterations);

}  // namespace topolux
