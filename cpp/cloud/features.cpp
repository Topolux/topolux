#include "features.hpp"

#include <algorithm>
#include <cmath>

namespace topolux {
namespace {

// Eigen decomposition of a symmetric 3 x 3 matrix by cyclic Jacobi rotations.
// a is overwritten; w gets the eigenvalues, v the eigenvectors as columns.
void jacobi3(double a[3][3], double w[3], double v[3][3]) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) v[i][j] = i == j ? 1.0 : 0.0;
  for (int sweep = 0; sweep < 32; ++sweep) {
    const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    const double scale = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
    if (off <= 1e-30 * (scale + 1e-300)) break;
    for (int p = 0; p < 2; ++p) {
      for (int q = p + 1; q < 3; ++q) {
        if (std::fabs(a[p][q]) < 1e-300) continue;
        const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < 3; ++k) {  // A = J^T A J
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          const double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; ++k) {
          const double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  for (int i = 0; i < 3; ++i) w[i] = a[i][i];
}

}  // namespace

void voxel_features(const int64_t* keys, int64_t m, int bits, const double* cnt, const double* s1, const double* s2,
                    const double* sv, double* feat, double* normal, double* mv) {
  const int64_t mask = (int64_t(1) << bits) - 1;
#pragma omp parallel for schedule(static)
  for (int64_t v = 0; v < m; ++v) {
    const int64_t key = keys[v];
    const int64_t vi = (key >> (2 * bits)) & mask, vj = (key >> bits) & mask, vk = key & mask;
    double n = 0, a1[3] = {0, 0, 0}, a2[6] = {0, 0, 0, 0, 0, 0}, av = 0;
    for (int di = -1; di <= 1; ++di)
      for (int dj = -1; dj <= 1; ++dj)
        for (int dk = -1; dk <= 1; ++dk) {
          const int64_t nk = ((vi + di) << (2 * bits)) | ((vj + dj) << bits) | (vk + dk);
          const int64_t* it = std::lower_bound(keys, keys + m, nk);
          if (it == keys + m || *it != nk) continue;
          const int64_t u = it - keys;
          n += cnt[u];
          for (int c = 0; c < 3; ++c) a1[c] += s1[3 * u + c];
          for (int c = 0; c < 6; ++c) a2[c] += s2[6 * u + c];
          if (sv) av += sv[u];
        }
    const double mx = a1[0] / n, my = a1[1] / n, mz = a1[2] / n;
    double A[3][3] = {{a2[0] / n - mx * mx, a2[1] / n - mx * my, a2[2] / n - mx * mz},
                      {0, a2[3] / n - my * my, a2[4] / n - my * mz},
                      {0, 0, a2[5] / n - mz * mz}};
    A[1][0] = A[0][1];
    A[2][0] = A[0][2];
    A[2][1] = A[1][2];
    double w[3], V[3][3];
    jacobi3(A, w, V);
    int idx[3] = {0, 1, 2};  // ascending
    std::sort(idx, idx + 3, [&](int x, int y) { return w[x] < w[y]; });
    const double l3 = std::max(w[idx[0]], 0.0), l2 = std::max(w[idx[1]], 0.0);
    const double l1 = std::max(std::max(w[idx[2]], 0.0), 1e-12);
    double* f = feat + 5 * v;
    double* nrm = normal + 3 * v;
    const double sgn = V[2][idx[0]] < 0 ? -1.0 : 1.0;
    for (int c = 0; c < 3; ++c) nrm[c] = sgn * V[c][idx[0]];
    f[0] = n;
    if (n < 4) {  // too few points for a shape
      f[1] = 0.0;
      f[2] = 0.0;
      f[3] = 1.0;
    } else {
      f[1] = (l1 - l2) / l1;
      f[2] = (l2 - l3) / l1;
      f[3] = l3 / l1;
    }
    f[4] = 1.0 - std::fabs(nrm[2]);
    if (sv) mv[v] = av / n;
  }
}

}  // namespace topolux
