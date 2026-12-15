// Census semi-global matching: one source for the CPU (C++, OpenMP) and the GPU (CUDA).
//
// Every kernel is written as a function of one thread index. The CPU build
// (census_sgm.cpp) calls it in an OpenMP loop; the GPU build wraps it in a
// __global__ function (sgm_cuda.cu, compiled to PTX by tools/build_ptx.py).
// The arithmetic is integer only, so both give the same disparities bit for
// bit; the NumPy twin in topolux.accel._numpy does too.
//
// Cost: Hamming distance of 9 x 7 census codes (63 bits), 64 outside the right
// image, summed over a 5 x 5 window (border extended). Aggregation: 8 paths, L(p, d) = C(p, d) + min(L(p-r, d),
// L(p-r, d-1) + P1, L(p-r, d+1) + P1, min_k L(p-r, k) + P2) - min_k L(p-r, k),
// one thread per path line, summed into a 16-bit volume. Disparity: winner
// takes all, uniqueness test, parabola sub-pixel step in 1/16 pixel (the
// OpenCV formula), left-right check against the right image's winners.
#ifndef TOPOLUX_SGM_KERNELS_CUH
#define TOPOLUX_SGM_KERNELS_CUH

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define TX_FN __device__ __forceinline__
typedef unsigned char tx_u8;
typedef unsigned short tx_u16;
typedef short tx_i16;
typedef int tx_i32;
typedef long long tx_i64;
typedef unsigned long long tx_u64;
TX_FN int tx_popc(tx_u64 v) { return __popcll(v); }
#else
#include <cstdint>
#define TX_FN static inline
typedef uint8_t tx_u8;
typedef uint16_t tx_u16;
typedef int16_t tx_i16;
typedef int32_t tx_i32;
typedef int64_t tx_i64;
typedef uint64_t tx_u64;
TX_FN int tx_popc(tx_u64 v) {
  v = v - ((v >> 1) & 0x5555555555555555ULL);
  v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
  v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
  return (int)((v * 0x0101010101010101ULL) >> 56);
}
#endif

#define TX_CENSUS_RX 4
#define TX_CENSUS_RY 3
#define TX_MAX_DISP 512
#define TX_OUT_COST 64
#define TX_INVALID (-32768)
#define TX_BIG (1 << 28)
#define TX_BOX_R 2

TX_FN int tx_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Census code of pixel i: one bit per neighbour (rows, then columns), set when
// the neighbour is darker than the centre; the border is extended.
TX_FN void tx_census_one(tx_i64 i, const tx_u8* img, int w, int h, tx_u64* out) {
  const int x = (int)(i % w), y = (int)(i / w);
  const int c = img[i];
  tx_u64 bits = 0;
  for (int dy = -TX_CENSUS_RY; dy <= TX_CENSUS_RY; ++dy) {
    const tx_i64 row = (tx_i64)tx_clampi(y + dy, 0, h - 1) * w;
    for (int dx = -TX_CENSUS_RX; dx <= TX_CENSUS_RX; ++dx) {
      if (dx == 0 && dy == 0) continue;
      bits = (bits << 1) | (tx_u64)(img[row + tx_clampi(x + dx, 0, w - 1)] < c ? 1 : 0);
    }
  }
  out[i] = bits;
}

// Matching cost of left pixel (x, row) at disparity dmin + d (right column x - dmin - d).
TX_FN int tx_cost(const tx_u64* cl, const tx_u64* cr, tx_i64 row, int x, int w, int dmin, int d) {
  const int xr = x - dmin - d;
  if (xr < 0 || xr >= w) return TX_OUT_COST;
  return tx_popc(cl[row + x] ^ cr[row + xr]);
}

// Window sums of the costs: first along rows into `tmp`, then along columns into `cost`.
TX_FN void tx_cost_h_one(tx_i64 i, const tx_u64* cl, const tx_u64* cr, int w, int dmin, int nd, tx_u16* tmp) {
  const int x = (int)(i % w);
  const tx_i64 row = i - x;
  for (int d = 0; d < nd; ++d) {
    int s = 0;
    for (int k = -TX_BOX_R; k <= TX_BOX_R; ++k) s += tx_cost(cl, cr, row, tx_clampi(x + k, 0, w - 1), w, dmin, d);
    tmp[i * nd + d] = (tx_u16)s;
  }
}

TX_FN void tx_cost_v_one(tx_i64 i, const tx_u16* tmp, int w, int h, int nd, tx_u16* cost) {
  const int x = (int)(i % w), y = (int)(i / w);
  for (int d = 0; d < nd; ++d) {
    int s = 0;
    for (int k = -TX_BOX_R; k <= TX_BOX_R; ++k) s += tmp[((tx_i64)tx_clampi(y + k, 0, h - 1) * w + x) * nd + d];
    cost[i * nd + d] = (tx_u16)s;
  }
}

// Path lines of direction (dx, dy): rows, columns, or for a diagonal the
// starts along the first row and then along the first column.
TX_FN tx_i64 tx_lines(int w, int h, int dx, int dy) {
  if (dy == 0) return h;
  if (dx == 0) return w;
  return (tx_i64)w + h - 1;
}

TX_FN void tx_aggregate_line(tx_i64 line, const tx_u16* cost, int w, int h, int nd, int p1, int p2, int dx, int dy,
                             tx_u16* sum) {
  int x, y;
  if (dy == 0) {
    y = (int)line;
    x = dx > 0 ? 0 : w - 1;
  } else if (dx == 0) {
    x = (int)line;
    y = dy > 0 ? 0 : h - 1;
  } else {
    const int ys = dy > 0 ? 0 : h - 1;
    if (line < w) {
      x = (int)line;
      y = ys;
    } else {
      x = dx > 0 ? 0 : w - 1;
      y = ys + (int)(line - w + 1) * dy;
    }
  }
  tx_u16 L[TX_MAX_DISP];
  int min_prev = 0;
  int first = 1;
  while (x >= 0 && x < w && y >= 0 && y < h) {
    const tx_i64 row = (tx_i64)y * w;
    tx_u16* s = sum + (row + x) * nd;
    const tx_u16* c = cost + (row + x) * nd;
    int new_min = TX_BIG;
    if (first) {
      for (int d = 0; d < nd; ++d) {
        const int v = c[d];
        L[d] = (tx_u16)v;
        s[d] = (tx_u16)(s[d] + v);
        if (v < new_min) new_min = v;
      }
    } else {
      int left = TX_BIG;
      for (int d = 0; d < nd; ++d) {
        const int cur = L[d];
        const int right = d + 1 < nd ? (int)L[d + 1] : TX_BIG;
        int m = cur;
        int t = left + p1;
        if (t < m) m = t;
        t = right + p1;
        if (t < m) m = t;
        t = min_prev + p2;
        if (t < m) m = t;
        const int v = c[d] + m - min_prev;
        left = cur;
        L[d] = (tx_u16)v;
        s[d] = (tx_u16)(s[d] + v);
        if (v < new_min) new_min = v;
      }
    }
    min_prev = new_min;
    first = 0;
    x += dx;
    y += dy;
  }
}

// Winner of left pixel i: disparity in 1/16 pixel (TX_INVALID when not
// unique) and its whole-pixel value for the left-right check.
TX_FN void tx_wta_one(tx_i64 i, const tx_u16* sum, int nd, int dmin, int uniqueness, tx_i16* disp16,
                      tx_i32* dint) {
  const tx_u16* s = sum + i * nd;
  int best = 0, bv = s[0];
  for (int d = 1; d < nd; ++d)
    if (s[d] < bv) {
      bv = s[d];
      best = d;
    }
  int second = TX_BIG;
  for (int d = 0; d < nd; ++d)
    if ((d < best - 1 || d > best + 1) && s[d] < second) second = s[d];
  if (second < TX_BIG && second * (100 - uniqueness) < bv * 100) {
    disp16[i] = (tx_i16)TX_INVALID;
    dint[i] = TX_INVALID;
    return;
  }
  int v = (dmin + best) * 16;
  if (best > 0 && best < nd - 1) {
    const int num = (int)s[best - 1] - (int)s[best + 1];
    int den = (int)s[best - 1] + (int)s[best + 1] - 2 * bv;
    if (den < 1) den = 1;
    v += (num * 16 + den) / (den * 2);
  }
  disp16[i] = (tx_i16)v;
  dint[i] = dmin + best;
}

// Winner of right pixel i along the diagonal of the summed volume.
TX_FN void tx_wta_right_one(tx_i64 i, const tx_u16* sum, int w, int nd, int dmin, tx_i32* dright) {
  const int xr = (int)(i % w);
  const tx_i64 row = i - xr;
  int best = -1, bv = TX_BIG;
  for (int d = 0; d < nd; ++d) {
    const int x = xr + dmin + d;
    if (x < 0 || x >= w) continue;
    const int v = sum[(row + x) * nd + d];
    if (v < bv) {
      bv = v;
      best = d;
    }
  }
  dright[i] = best < 0 ? TX_INVALID : dmin + best;
}

TX_FN void tx_lr_one(tx_i64 i, int w, const tx_i32* dint, const tx_i32* dright, int max_diff, tx_i16* disp16) {
  if (disp16[i] == TX_INVALID) return;
  const int x = (int)(i % w);
  const int xr = x - dint[i];
  if (xr < 0 || xr >= w) {
    disp16[i] = (tx_i16)TX_INVALID;
    return;
  }
  const int dr = dright[i - x + xr];
  const int diff = dr - dint[i];
  if (dr == TX_INVALID || diff > max_diff || diff < -max_diff) disp16[i] = (tx_i16)TX_INVALID;
}

#endif
