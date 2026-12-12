// Shape features of a point cloud from voxel neighbourhoods (3 x 3 x 3 voxels).
#pragma once

#include <cstdint>

namespace topolux {

// keys: m sorted voxel keys, (i << 2b) | (j << b) | k with b = bits.
// cnt, s1 (m x 3), s2 (m x 6: xx xy xz yy yz zz) and sv (m, or null) are the
// point count and sums of each voxel. For every voxel, over itself and its 26
// neighbours: feat (m x 5) = count, linearity, planarity, scattering,
// verticality; normal (m x 3, z >= 0); mv = mean of the extra value (if sv).
void voxel_features(const int64_t* keys, int64_t m, int bits, const double* cnt, const double* s1, const double* s2,
                    const double* sv, double* feat, double* normal, double* mv);

}  // namespace topolux
