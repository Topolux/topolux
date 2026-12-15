#include "planes.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "../common/jacobi3.hpp"

namespace topolux {
namespace {

void canonical(double* v) {
  const double eps = 1e-12;
  const bool flip = v[2] < -eps || (std::fabs(v[2]) <= eps && (v[1] < -eps || (std::fabs(v[1]) <= eps && v[0] < 0)));
  if (flip)
    for (int k = 0; k < 3; ++k) v[k] = -v[k];
}

// Smallest eigenvector (unit, canonical sign) and the eigenvalues' smallest / sum of a covariance.
void smallest(double A[3][3], double* n, double* ratio) {
  double w[3], V[3][3];
  jacobi3(A, w, V);
  int k = 0;
  for (int i = 1; i < 3; ++i)
    if (w[i] < w[k]) k = i;
  const double ln = std::sqrt(V[0][k] * V[0][k] + V[1][k] * V[1][k] + V[2][k] * V[2][k]);
  for (int i = 0; i < 3; ++i) n[i] = ln > 0 ? V[i][k] / ln : 0.0;
  canonical(n);
  const double s = w[0] + w[1] + w[2];
  if (ratio) *ratio = s > 0 ? std::max(w[k], 0.0) / s : 1.0;
}

struct Sums {
  double cnt = 0, s1[3] = {0, 0, 0}, s2[6] = {0, 0, 0, 0, 0, 0};
  void add(const double* p) {
    cnt += 1;
    for (int c = 0; c < 3; ++c) s1[c] += p[c];
    s2[0] += p[0] * p[0];
    s2[1] += p[0] * p[1];
    s2[2] += p[0] * p[2];
    s2[3] += p[1] * p[1];
    s2[4] += p[1] * p[2];
    s2[5] += p[2] * p[2];
  }
  // plane through the mean, normal of the smallest spread
  void fit(double* c, double* n) const {
    for (int k = 0; k < 3; ++k) c[k] = s1[k] / cnt;
    double A[3][3] = {{s2[0] / cnt - c[0] * c[0], s2[1] / cnt - c[0] * c[1], s2[2] / cnt - c[0] * c[2]},
                      {0, s2[3] / cnt - c[1] * c[1], s2[4] / cnt - c[1] * c[2]},
                      {0, 0, s2[5] / cnt - c[2] * c[2]}};
    A[1][0] = A[0][1];
    A[2][0] = A[0][2];
    A[2][1] = A[1][2];
    smallest(A, n, nullptr);
  }
};

}  // namespace

void radius_neighbours(const double* xyz, int64_t n, double radius, std::vector<int64_t>& offsets,
                       std::vector<int64_t>& index) {
  offsets.assign(n + 1, 0);
  index.clear();
  if (n == 0) return;
  std::vector<int64_t> cx(n), cy(n), cz(n);
  for (int64_t i = 0; i < n; ++i) {
    cx[i] = (int64_t)std::floor(xyz[3 * i] / radius);
    cy[i] = (int64_t)std::floor(xyz[3 * i + 1] / radius);
    cz[i] = (int64_t)std::floor(xyz[3 * i + 2] / radius);
  }
  const int64_t x0 = *std::min_element(cx.begin(), cx.end()), y0 = *std::min_element(cy.begin(), cy.end()),
                z0 = *std::min_element(cz.begin(), cz.end());
  const int64_t ny = *std::max_element(cy.begin(), cy.end()) - y0 + 3;
  const int64_t nz = *std::max_element(cz.begin(), cz.end()) - z0 + 3;
  std::vector<int64_t> key(n);
  for (int64_t i = 0; i < n; ++i) key[i] = ((cx[i] - x0 + 1) * ny + (cy[i] - y0 + 1)) * nz + (cz[i] - z0 + 1);
  std::vector<int64_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return key[a] < key[b]; });
  std::vector<int64_t> sorted(n);
  for (int64_t i = 0; i < n; ++i) sorted[i] = key[order[i]];
  const double r2 = radius * radius;
  std::vector<std::vector<int64_t>> lists(n);
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < n; ++i) {
    const double* p = xyz + 3 * i;
    auto& out = lists[i];
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz) {
          const int64_t k = key[i] + (dx * ny + dy) * nz + dz;
          auto lo = std::lower_bound(sorted.begin(), sorted.end(), k);
          auto hi = std::upper_bound(lo, sorted.end(), k);
          for (auto it = lo; it != hi; ++it) {
            const int64_t j = order[it - sorted.begin()];
            const double* q = xyz + 3 * j;
            const double ex = q[0] - p[0], ey = q[1] - p[1], ez = q[2] - p[2];
            if (ex * ex + ey * ey + ez * ez <= r2) out.push_back(j);
          }
        }
  }
  for (int64_t i = 0; i < n; ++i) offsets[i + 1] = offsets[i] + (int64_t)lists[i].size();
  index.resize(offsets[n]);
  for (int64_t i = 0; i < n; ++i) std::copy(lists[i].begin(), lists[i].end(), index.begin() + offsets[i]);
}

void point_normals(const double* xyz, int64_t n, const int64_t* offsets, const int64_t* index, double* normal,
                   double* curvature) {
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < n; ++i) {
    const int64_t a = offsets[i], b = offsets[i + 1], m = b - a;
    double* nn = normal + 3 * i;
    if (m < 3) {
      nn[0] = nn[1] = nn[2] = 0.0;
      curvature[i] = 1.0;
      continue;
    }
    double c[3] = {0, 0, 0};
    for (int64_t k = a; k < b; ++k)
      for (int d = 0; d < 3; ++d) c[d] += xyz[3 * index[k] + d];
    for (int d = 0; d < 3; ++d) c[d] /= (double)m;
    double A[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (int64_t k = a; k < b; ++k) {
      const double* q = xyz + 3 * index[k];
      const double e[3] = {q[0] - c[0], q[1] - c[1], q[2] - c[2]};
      for (int r = 0; r < 3; ++r)
        for (int s = 0; s < 3; ++s) A[r][s] += e[r] * e[s];
    }
    for (int r = 0; r < 3; ++r)
      for (int s = 0; s < 3; ++s) A[r][s] /= (double)m;
    double ratio = 1.0;
    smallest(A, nn, &ratio);
    curvature[i] = ratio;
  }
}

void segment_planes(const double* xyz, int64_t n, double radius, double max_angle, double max_dist,
                    int64_t min_points, int32_t* labels, std::vector<double>& planes, double* normal,
                    double* curvature) {
  planes.clear();
  std::vector<int64_t> off, idx;
  radius_neighbours(xyz, n, radius, off, idx);
  point_normals(xyz, n, off.data(), idx.data(), normal, curvature);
  for (int64_t i = 0; i < n; ++i) labels[i] = -1;
  std::vector<char> valid(n), visited(n, 0);
  for (int64_t i = 0; i < n; ++i)
    valid[i] = (off[i + 1] - off[i]) >= 3 && (normal[3 * i] != 0 || normal[3 * i + 1] != 0 || normal[3 * i + 2] != 0);
  std::vector<int64_t> rank(n);
  for (int64_t i = 0; i < n; ++i) rank[i] = (int64_t)std::floor(curvature[i] * 1e9 + 0.5);
  std::vector<int64_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return rank[a] < rank[b]; });
  const double cos_max = std::cos(max_angle);
  std::vector<int64_t> region;
  int32_t next_label = 0;
  for (int64_t s : order) {
    if (visited[s] || !valid[s]) continue;
    visited[s] = 1;
    region.assign(1, s);
    Sums sums;
    sums.add(xyz + 3 * s);
    double c[3] = {xyz[3 * s], xyz[3 * s + 1], xyz[3 * s + 2]};
    double pn[3] = {normal[3 * s], normal[3 * s + 1], normal[3 * s + 2]};
    size_t refit = 8;
    for (size_t q = 0; q < region.size(); ++q) {
      const int64_t i = region[q];
      for (int64_t k = off[i]; k < off[i + 1]; ++k) {
        const int64_t j = idx[k];
        if (visited[j] || !valid[j]) continue;
        const double* nj = normal + 3 * j;
        if (std::fabs(nj[0] * pn[0] + nj[1] * pn[1] + nj[2] * pn[2]) < cos_max) continue;
        const double* p = xyz + 3 * j;
        if (std::fabs((p[0] - c[0]) * pn[0] + (p[1] - c[1]) * pn[1] + (p[2] - c[2]) * pn[2]) > max_dist) continue;
        visited[j] = 1;
        region.push_back(j);
        sums.add(p);
        if (region.size() >= refit) {
          sums.fit(c, pn);
          refit *= 2;
        }
      }
    }
    if ((int64_t)region.size() < min_points) {
      for (size_t q = 1; q < region.size(); ++q) visited[region[q]] = 0;
      continue;
    }
    sums.fit(c, pn);
    for (int64_t i : region) labels[i] = next_label;
    planes.insert(planes.end(), {pn[0], pn[1], pn[2], -(pn[0] * c[0] + pn[1] * c[1] + pn[2] * c[2])});
    ++next_label;
  }
}

}  // namespace topolux
