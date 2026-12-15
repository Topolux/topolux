#include "census_sgm.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "sgm_kernels.cuh"

namespace topolux {

const int kSgmDirections[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};

void census_sgm(const uint8_t* left, const uint8_t* right, int w, int h, int dmin, int nd, int p1, int p2,
                int uniqueness, int max_diff, int16_t* disp16) {
  if (w <= 0 || h <= 0) return;
  if (nd < 1 || nd > TX_MAX_DISP) throw std::invalid_argument("census_sgm: nd must be in 1..512");
  const int64_t n = (int64_t)w * h;
  std::vector<uint64_t> cl(n), cr(n);
  if ((25 * TX_OUT_COST + p2) * 8 > 65535 || p1 < 0 || p2 < 0)
    throw std::invalid_argument("census_sgm: penalties too large for 16-bit sums");
  std::vector<uint16_t> work((size_t)n * nd), cost((size_t)n * nd);
  std::vector<int32_t> dint(n), dright(n);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    tx_census_one(i, left, w, h, cl.data());
    tx_census_one(i, right, w, h, cr.data());
  }
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) tx_cost_h_one(i, cl.data(), cr.data(), w, dmin, nd, work.data());
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) tx_cost_v_one(i, work.data(), w, h, nd, cost.data());
  std::vector<uint16_t>& sum = work;  // the row sums are no longer needed
  std::fill(sum.begin(), sum.end(), (uint16_t)0);
  for (const auto& r : kSgmDirections) {
    const int64_t lines = tx_lines(w, h, r[0], r[1]);
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t k = 0; k < lines; ++k)
      tx_aggregate_line(k, cost.data(), w, h, nd, p1, p2, r[0], r[1], sum.data());
  }
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    tx_wta_one(i, sum.data(), nd, dmin, uniqueness, disp16, dint.data());
    tx_wta_right_one(i, sum.data(), w, nd, dmin, dright.data());
  }
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) tx_lr_one(i, w, dint.data(), dright.data(), max_diff, disp16);
}

}  // namespace topolux
