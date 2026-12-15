// Plane segmentation of a point cloud by region growing (roofs and walls of buildings).
#pragma once

#include <cstdint>
#include <vector>

namespace topolux {

// Neighbours of every point within `radius` (itself included), found through a
// voxel grid of cell `radius`. Points are visited cell by cell (x, then y,
// then z offset from -1 to 1) and by index within a cell, so the order is
// fixed. Returns CSR offsets (n + 1) and indices.
void radius_neighbours(const double* xyz, int64_t n, double radius, std::vector<int64_t>& offsets,
                       std::vector<int64_t>& index);

// Normal (smallest eigenvector of the neighbourhood covariance, canonical
// sign: z >= 0, then y, then x) and curvature (smallest eigenvalue over the
// sum) of every point; points with fewer than 3 neighbours get a zero normal
// and curvature 1.
void point_normals(const double* xyz, int64_t n, const int64_t* offsets, const int64_t* index, double* normal,
                   double* curvature);

// Region growing. Seeds are taken by rising curvature (rounded to 1e-9, then
// by index); a neighbour joins when its normal is within `max_angle` (radians)
// of the region's plane normal and it lies within `max_dist` of the plane. The
// plane is fitted again whenever the region doubles (8, 16, ... points).
// Regions of fewer than `min_points` points give their points back. Returns
// the label of every point (-1: no plane) and the planes (a, b, c, d) with
// a x + b y + c z + d = 0, unit normal in canonical sign.
void segment_planes(const double* xyz, int64_t n, double radius, double max_angle, double max_dist,
                    int64_t min_points, int32_t* labels, std::vector<double>& planes, double* normal,
                    double* curvature);

}  // namespace topolux
