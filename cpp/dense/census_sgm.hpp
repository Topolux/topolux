// Census semi-global matching on the CPU; the GPU runs the same kernels (sgm_kernels.cuh).
#pragma once

#include <cstdint>

namespace topolux {

// The 8 path directions, in the order both builds use.
extern const int kSgmDirections[8][2];

// Disparity in 1/16 pixel (-32768 where invalid) of rectified grey images of
// equal size; disparity = left column - right column, searched over
// dmin .. dmin + nd - 1 (nd <= 512). Costs are 5 x 5 window sums of census
// Hamming distances, so (25 * 64 + p2) * 8 must stay below 65536.
void census_sgm(const uint8_t* left, const uint8_t* right, int w, int h, int dmin, int nd, int p1, int p2,
                int uniqueness, int max_diff, int16_t* disp16);

}  // namespace topolux
