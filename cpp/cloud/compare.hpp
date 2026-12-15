// Distances between two point clouds: nearest point (C2C) and the multiscale
// model-to-model distance along local normals (M3C2, Lague et al. 2013).
#pragma once

#include <cstdint>

namespace topolux {

// Distance from every query point to the nearest reference point, and that
// point's index; NaN and -1 when none is within `max_dist`. The reference is
// indexed by a voxel grid of side `cell`; the search grows ring by ring until
// the nearest point found is closer than the rings searched.
void nearest_distances(const double* ref, int64_t n_ref, const double* query, int64_t n_query, double cell,
                       double max_dist, double* dist, int64_t* index);

// Unit normal (smallest eigenvector of the covariance, z >= 0) of the points
// of `pts` within `radius` of each core point, and their number; a zero normal
// where fewer than 3 points are in reach.
void normals_at(const double* pts, int64_t n, const double* core, int64_t n_core, double radius, double* normal,
                int32_t* count);

// For each core point with unit `normal`: the points of `pts` inside the
// cylinder of `radius` around the normal line, within `half_length` of the core
// point along it. Returns their number, the mean and the standard deviation of
// their position along the normal (NaN where the cylinder is empty).
void cylinder_stats(const double* pts, int64_t n, const double* core, const double* normal, int64_t n_core,
                    double radius, double half_length, int32_t* count, double* mean, double* stdev);

}  // namespace topolux
