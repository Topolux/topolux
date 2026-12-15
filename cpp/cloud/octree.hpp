// Octree levels for COPC (Cloud Optimized Point Cloud) files.
#pragma once
#include <cstdint>

namespace topolux {

// Level of each point in a COPC octree. `cells` holds the point positions as
// integer cells of the finest grid (128 * 2^max_depth per axis), in the order
// in which points claim cells: at level L each node has 128^3 cells, a point
// stays at the first level where its cell is still free, and the points left
// at max_depth stay there. Writes one level per point to `level`.
void octree_levels(const int32_t* cells, int64_t n, int max_depth, uint8_t* level);

}  // namespace topolux
