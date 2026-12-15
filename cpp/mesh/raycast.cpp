#include "raycast.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace topolux {

namespace {

constexpr int kLeaf = 4;

inline bool hit_triangle(const double* A, const double* B, const double* C, const double* o, const double* d,
                         double& s, double& u, double& v) {
  // Moeller-Trumbore, both sides
  const double e1[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]};
  const double e2[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
  const double p[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
  const double det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
  const double scale = std::sqrt((e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]) *
                                 (e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]));
  if (std::fabs(det) <= 1e-14 * scale) return false;
  const double inv = 1.0 / det;
  const double tv[3] = {o[0] - A[0], o[1] - A[1], o[2] - A[2]};
  u = (tv[0] * p[0] + tv[1] * p[1] + tv[2] * p[2]) * inv;
  if (u < 0.0 || u > 1.0) return false;
  const double q[3] = {tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0]};
  v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
  if (v < 0.0 || u + v > 1.0) return false;
  s = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
  return true;
}

inline bool hit_box(const double* lo, const double* hi, const double* o, const double* inv, double tmin, double tmax,
                    double& enter) {
  for (int k = 0; k < 3; ++k) {
    double a = (lo[k] - o[k]) * inv[k], b = (hi[k] - o[k]) * inv[k];
    if (a > b) std::swap(a, b);
    if (std::isnan(a)) a = -std::numeric_limits<double>::infinity();  // 0 * inf: origin on the slab plane
    if (std::isnan(b)) b = std::numeric_limits<double>::infinity();
    tmin = std::max(tmin, a);
    tmax = std::min(tmax, b);
    if (tmin > tmax) return false;
  }
  enter = tmin;
  return true;
}

}  // namespace

MeshBvh::MeshBvh(const double* V, int64_t nv, const int32_t* F, int64_t nf)
    : V_(V, V + 3 * nv), F_(F, F + 3 * nf) {
  for (int64_t i = 0; i < 3 * nf; ++i)
    if (F[i] < 0 || F[i] >= nv) throw std::invalid_argument("MeshBvh: face index out of range");
  order_.resize(nf);
  if (nf == 0) return;
  std::vector<double> cen(3 * nf), blo(3 * nf), bhi(3 * nf);
  for (int64_t f = 0; f < nf; ++f) {
    order_[f] = static_cast<int32_t>(f);
    for (int k = 0; k < 3; ++k) {
      const double a = V_[3 * F_[3 * f] + k], b = V_[3 * F_[3 * f + 1] + k], c = V_[3 * F_[3 * f + 2] + k];
      blo[3 * f + k] = std::min({a, b, c});
      bhi[3 * f + k] = std::max({a, b, c});
      cen[3 * f + k] = 0.5 * (blo[3 * f + k] + bhi[3 * f + k]);
    }
  }
  nodes_.reserve(2 * (nf / kLeaf + 1));
  struct Job {
    int32_t node, first, count;
  };
  std::vector<Job> stack;
  nodes_.push_back(Node{});
  stack.push_back({0, 0, static_cast<int32_t>(nf)});
  while (!stack.empty()) {
    const Job j = stack.back();
    stack.pop_back();
    Node nd{};
    double clo[3], chi[3];
    for (int k = 0; k < 3; ++k) {
      nd.lo[k] = clo[k] = std::numeric_limits<double>::infinity();
      nd.hi[k] = chi[k] = -std::numeric_limits<double>::infinity();
    }
    for (int32_t i = j.first; i < j.first + j.count; ++i) {
      const int32_t f = order_[i];
      for (int k = 0; k < 3; ++k) {
        nd.lo[k] = std::min(nd.lo[k], blo[3 * f + k]);
        nd.hi[k] = std::max(nd.hi[k], bhi[3 * f + k]);
        clo[k] = std::min(clo[k], cen[3 * f + k]);
        chi[k] = std::max(chi[k], cen[3 * f + k]);
      }
    }
    int axis = 0;
    for (int k = 1; k < 3; ++k)
      if (chi[k] - clo[k] > chi[axis] - clo[axis]) axis = k;
    if (j.count <= kLeaf || chi[axis] - clo[axis] <= 0.0) {
      nd.first = j.first;
      nd.count = j.count;
      nodes_[j.node] = nd;
      continue;
    }
    const int32_t half = j.count / 2;
    std::nth_element(order_.begin() + j.first, order_.begin() + j.first + half, order_.begin() + j.first + j.count,
                     [&](int32_t a, int32_t b) { return cen[3 * a + axis] < cen[3 * b + axis]; });
    nd.left = static_cast<int32_t>(nodes_.size());
    nd.count = 0;
    nodes_[j.node] = nd;
    nodes_.push_back(Node{});
    nodes_.push_back(Node{});
    stack.push_back({nd.left, j.first, half});
    stack.push_back({nd.left + 1, j.first + half, j.count - half});
  }
}

int64_t MeshBvh::intersect(const double* o, const double* d, double tmin, double tmax, double& s, double& u,
                           double& v) const {
  if (nodes_.empty()) return -1;
  const double inv[3] = {1.0 / d[0], 1.0 / d[1], 1.0 / d[2]};
  int64_t best = -1;
  double best_s = tmax;
  int32_t stack[128];
  int top = 0;
  double enter;
  if (!hit_box(nodes_[0].lo, nodes_[0].hi, o, inv, tmin, best_s, enter)) return -1;
  stack[top++] = 0;
  while (top > 0) {
    const Node& nd = nodes_[stack[--top]];
    if (!hit_box(nd.lo, nd.hi, o, inv, tmin, best_s, enter)) continue;
    if (nd.count > 0) {
      for (int32_t i = nd.first; i < nd.first + nd.count; ++i) {
        const int32_t f = order_[i];
        double ss, uu, vv;
        if (hit_triangle(&V_[3 * F_[3 * f]], &V_[3 * F_[3 * f + 1]], &V_[3 * F_[3 * f + 2]], o, d, ss, uu, vv) &&
            ss > tmin && ss < best_s) {
          best_s = ss;
          best = f;
          u = uu;
          v = vv;
        }
      }
      continue;
    }
    double ea, eb;
    const Node& a = nodes_[nd.left];
    const Node& b = nodes_[nd.left + 1];
    const bool ha = hit_box(a.lo, a.hi, o, inv, tmin, best_s, ea);
    const bool hb = hit_box(b.lo, b.hi, o, inv, tmin, best_s, eb);
    if (top + 2 > 128) throw std::runtime_error("MeshBvh: tree too deep");
    if (ha && hb) {  // nearer child on top of the stack
      if (ea <= eb) {
        stack[top++] = nd.left + 1;
        stack[top++] = nd.left;
      } else {
        stack[top++] = nd.left;
        stack[top++] = nd.left + 1;
      }
    } else if (ha) {
      stack[top++] = nd.left;
    } else if (hb) {
      stack[top++] = nd.left + 1;
    }
  }
  if (best >= 0) s = best_s;
  return best;
}

void MeshBvh::intersect_many(const double* O, const double* D, int64_t n, double tmin, double tmax, double* t,
                             int64_t* face, double* uv) const {
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < n; ++i) {
    double s = 0, u = 0, v = 0;
    const int64_t f = intersect(O + 3 * i, D + 3 * i, tmin, tmax, s, u, v);
    face[i] = f;
    t[i] = f >= 0 ? s : std::numeric_limits<double>::quiet_NaN();
    uv[2 * i] = f >= 0 ? u : std::numeric_limits<double>::quiet_NaN();
    uv[2 * i + 1] = f >= 0 ? v : std::numeric_limits<double>::quiet_NaN();
  }
}

std::vector<int64_t> MeshBvh::faces_near(const double* p, double r) const {
  std::vector<int64_t> out;
  if (nodes_.empty()) return out;
  std::vector<int32_t> stack{0};
  auto near = [&](const double* lo, const double* hi) {
    for (int k = 0; k < 3; ++k)
      if (p[k] < lo[k] - r || p[k] > hi[k] + r) return false;
    return true;
  };
  while (!stack.empty()) {
    const Node& nd = nodes_[stack.back()];
    stack.pop_back();
    if (!near(nd.lo, nd.hi)) continue;
    if (nd.count > 0) {
      for (int32_t i = nd.first; i < nd.first + nd.count; ++i) {
        const int32_t f = order_[i];
        double lo[3], hi[3];
        for (int k = 0; k < 3; ++k) {
          const double a = V_[3 * F_[3 * f] + k], b = V_[3 * F_[3 * f + 1] + k], c = V_[3 * F_[3 * f + 2] + k];
          lo[k] = std::min({a, b, c});
          hi[k] = std::max({a, b, c});
        }
        if (near(lo, hi)) out.push_back(f);
      }
    } else {
      stack.push_back(nd.left);
      stack.push_back(nd.left + 1);
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace topolux
