// GPU entry points of census semi-global matching (see ../dense/sgm_kernels.cuh).
// Compiled to PTX by tools/build_ptx.py; the PTX ships in the package and is
// loaded through the CUDA driver, so no CUDA toolkit is needed at run time.
#include "../dense/sgm_kernels.cuh"

#define TX_GID ((tx_i64)blockIdx.x * blockDim.x + threadIdx.x)

extern "C" __global__ void tx_census(const tx_u8* img, int w, int h, tx_u64* out) {
  const tx_i64 i = TX_GID;
  if (i < (tx_i64)w * h) tx_census_one(i, img, w, h, out);
}

extern "C" __global__ void tx_cost_h(const tx_u64* cl, const tx_u64* cr, int w, int h, int dmin, int nd, tx_u16* tmp) {
  const tx_i64 i = TX_GID;
  if (i < (tx_i64)w * h) tx_cost_h_one(i, cl, cr, w, dmin, nd, tmp);
}

extern "C" __global__ void tx_cost_v(const tx_u16* tmp, int w, int h, int nd, tx_u16* cost) {
  const tx_i64 i = TX_GID;
  if (i < (tx_i64)w * h) tx_cost_v_one(i, tmp, w, h, nd, cost);
}

extern "C" __global__ void tx_aggregate(const tx_u16* cost, int w, int h, int nd, int p1, int p2, int dx, int dy,
                                        tx_u16* sum) {
  const tx_i64 line = TX_GID;
  if (line < tx_lines(w, h, dx, dy)) tx_aggregate_line(line, cost, w, h, nd, p1, p2, dx, dy, sum);
}

extern "C" __global__ void tx_wta(const tx_u16* sum, int w, int h, int nd, int dmin, int uniqueness, tx_i16* disp16,
                                  tx_i32* dint) {
  const tx_i64 i = TX_GID;
  if (i < (tx_i64)w * h) tx_wta_one(i, sum, nd, dmin, uniqueness, disp16, dint);
}

extern "C" __global__ void tx_wta_right(const tx_u16* sum, int w, int h, int nd, int dmin, tx_i32* dright) {
  const tx_i64 i = TX_GID;
  if (i < (tx_i64)w * h) tx_wta_right_one(i, sum, w, nd, dmin, dright);
}

extern "C" __global__ void tx_lr(int w, int h, const tx_i32* dint, const tx_i32* dright, int max_diff,
                                 tx_i16* disp16) {
  const tx_i64 i = TX_GID;
  if (i < (tx_i64)w * h) tx_lr_one(i, w, dint, dright, max_diff, disp16);
}
