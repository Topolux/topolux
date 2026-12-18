// Bundle adjustment: Levenberg-Marquardt on the Schur-reduced camera system.
//
// Parameters per pose: a rotation increment w applied on the left
// (R <- exp([w]x) R) and a translation increment, followed by the rolling
// shutter motion when it is estimated; per camera group the intrinsics fx,
// fy, cx, cy, k1, k2, p1, p2, k3; per point its position. Jacobians come
// from forward-mode differentiation (Jet<18> up to Jet<30> with motion and
// rig sensors). With camera rigs a pose is a rig frame and every further
// sensor adds 6 shared parameters (its rotation and offset in the frame).
#include "ba.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "jet.hpp"

namespace topolux {
namespace {

constexpr int kJ = 30;  // largest jet: pose 0..5, motion 6..11, intrinsics 12..20, sensor 21..26, point 27..29
constexpr int kMaxPose = 12;
constexpr int kSensorDim = 6;
constexpr double kMinDiag = 1e-6;
constexpr double kMaxDiag = 1e32;
constexpr int64_t kPcgAutoMin = 500;
constexpr int64_t kPcgAutoMax = 10000;
constexpr double kMinDepth = 1e-9;

inline void atomic_add(double& target, double v) {
#ifdef _OPENMP
#pragma omp atomic
#endif
  target += v;
}

// exp([w]x) for a small rotation vector.
void rodrigues(const double w[3], double R[9]) {
  const double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
  double a, b;
  if (th2 < 1e-24) {
    a = 1.0;
    b = 0.5;
  } else {
    const double th = std::sqrt(th2);
    a = std::sin(th) / th;
    b = (1.0 - std::cos(th)) / th2;
  }
  const double x = w[0], y = w[1], z = w[2];
  R[0] = 1 - b * (y * y + z * z);
  R[1] = -a * z + b * x * y;
  R[2] = a * y + b * x * z;
  R[3] = a * z + b * x * y;
  R[4] = 1 - b * (x * x + z * z);
  R[5] = -a * x + b * y * z;
  R[6] = -a * y + b * x * z;
  R[7] = a * x + b * y * z;
  R[8] = 1 - b * (x * x + y * y);
}

void matmul3(const double A[9], const double B[9], double C[9]) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
}

// Rotation vector of R (inverse of rodrigues), for rotations below pi.
void rot_log(const double R[9], double w[3]) {
  const double c = std::clamp(0.5 * (R[0] + R[4] + R[8] - 1.0), -1.0, 1.0);
  const double th = std::acos(c);
  const double v[3] = {R[7] - R[5], R[2] - R[6], R[3] - R[1]};
  const double k = th < 1e-8 ? 0.5 : th / (2.0 * std::sin(th));
  for (int a = 0; a < 3; ++a) w[a] = k * v[a];
}

// Inverse of a symmetric 3x3 matrix; returns false if it is singular.
bool inverse3(const double M[9], double out[9]) {
  const double a = M[0], b = M[1], c = M[2], d = M[4], e = M[5], f = M[8];
  const double A = d * f - e * e, B = c * e - b * f, C = b * e - c * d;
  const double det = a * A + b * B + c * C;
  const double scale = std::abs(a) + std::abs(d) + std::abs(f);
  if (!(std::abs(det) > 1e-30 * scale * scale * scale) || !std::isfinite(det)) return false;
  const double inv = 1.0 / det;
  out[0] = A * inv;
  out[1] = B * inv;
  out[2] = C * inv;
  out[3] = out[1];
  out[4] = (a * f - c * c) * inv;
  out[5] = (b * c - a * e) * inv;
  out[6] = out[2];
  out[7] = out[5];
  out[8] = (a * d - b * b) * inv;
  return true;
}

// In-place Cholesky of a symmetric n x n matrix (lower triangle used).
bool cholesky(double* A, int n) {
  for (int j = 0; j < n; ++j) {
    double s = A[j * n + j];
    for (int k = 0; k < j; ++k) s -= A[j * n + k] * A[j * n + k];
    if (!(s > 0) || !std::isfinite(s)) return false;
    const double l = std::sqrt(s);
    A[j * n + j] = l;
    const double inv = 1.0 / l;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n - j > 256)
#endif
    for (int i = j + 1; i < n; ++i) {
      double v = A[i * n + j];
      const double* ri = A + (size_t)i * n;
      const double* rj = A + (size_t)j * n;
      for (int k = 0; k < j; ++k) v -= ri[k] * rj[k];
      A[i * n + j] = v * inv;
    }
  }
  return true;
}

void cholesky_solve(const double* L, int n, double* x) {
  for (int i = 0; i < n; ++i) {
    double v = x[i];
    for (int k = 0; k < i; ++k) v -= L[i * n + k] * x[k];
    x[i] = v / L[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    double v = x[i];
    for (int k = i + 1; k < n; ++k) v -= L[k * n + i] * x[k];
    x[i] = v / L[i * n + i];
  }
}

// --------------------------------------------------------------------------
// residual of one observation

struct ObsLin {
  bool valid = false;
  double r[2];
  double J[2][kJ];
  double cost;  // 0.5 * rho
};

double huber_rho(double z, double k, double* weight) {
  if (k > 0 && z > k * k) {
    const double s = std::sqrt(z);
    if (weight) *weight = k / s;
    return 2.0 * k * s - k * k;
  }
  if (weight) *weight = 1.0;
  return z;
}

// x = exp([w]x) R X + t + dt to first order in w (w is zero at evaluation).
template <typename T, typename U>
void rigid(const double* R, const double* t, const T w[3], const T dt[3], const U X[3], T xc[3]) {
  T y[3];
  for (int i = 0; i < 3; ++i) y[i] = R[3 * i] * X[0] + R[3 * i + 1] * X[1] + R[3 * i + 2] * X[2];
  xc[0] = y[0] + (w[1] * y[2] - w[2] * y[1]) + t[0] + dt[0];
  xc[1] = y[1] + (w[2] * y[0] - w[0] * y[2]) + t[1] + dt[1];
  xc[2] = y[2] + (w[0] * y[1] - w[1] * y[0]) + t[2] + dt[2];
}

// ``Rs``, ``ts`` (may be null) move the frame coordinates into a rig sensor
// with the increments ``ws``, ``dts``; ``mo`` (angular velocity, velocity;
// may be null) and the row time ``s`` apply the rolling shutter model
// x = (I + s [omega]x) (x0 - s v).
template <typename T>
bool project_obs(const double* R, const double* t, const double* in, const T w[3], const T dt[3], const T f[9],
                 const T X[3], const T* mo, double s, T uv[2], const double* Rs = nullptr,
                 const double* ts = nullptr, const T* ws = nullptr, const T* dts = nullptr) {
  T xc[3];
  rigid(R, t, w, dt, X, xc);
  if (Rs) {
    T xf[3] = {xc[0], xc[1], xc[2]};
    rigid(Rs, ts, ws, dts, xf, xc);
  }
  if (mo && s != 0.0) {
    const T z0 = xc[0] - s * mo[3], z1 = xc[1] - s * mo[4], z2 = xc[2] - s * mo[5];
    const T o0 = s * mo[0], o1 = s * mo[1], o2 = s * mo[2];
    xc[0] = z0 + (o1 * z2 - o2 * z1);
    xc[1] = z1 + (o2 * z0 - o0 * z2);
    xc[2] = z2 + (o0 * z1 - o1 * z0);
  }
  if (!(value_of(xc[2]) > kMinDepth)) return false;
  const T xn = xc[0] / xc[2], yn = xc[1] / xc[2];
  const T r2 = xn * xn + yn * yn, r4 = r2 * r2, r6 = r4 * r2;
  const T num = 1.0 + f[4] * r2 + f[5] * r4 + f[8] * r6;
  const T den = 1.0 + in[9] * r2 + in[10] * r4 + in[11] * r6;
  const T radial = num / den;
  const T xy = xn * yn;
  const T xd = xn * radial + 2.0 * f[6] * xy + f[7] * (r2 + 2.0 * xn * xn);
  const T yd = yn * radial + f[6] * (r2 + 2.0 * yn * yn) + 2.0 * f[7] * xy;
  uv[0] = f[0] * xd + f[2];
  uv[1] = f[1] * yd + f[3];
  return true;
}

class Solver {
 public:
  Solver(BaProblem& p, const BaOptions& o) : p_(p), o_(o) {
    N_ = p.n_poses;
    C_ = p.n_cams;
    P_ = p.n_points;
    bool motion_free = false;
    if (p.motion && p.motion_free && p.obs_time)
      for (int64_t u = 0; u < 6 * N_ && !motion_free; ++u) motion_free = p.motion_free[u] != 0;
    pd_ = motion_free ? kPoseDim + 6 : kPoseDim;
    bool sensor_free = false;
    if (p.n_sensors > 0 && p.sensor_free && p.obs_sensor)
      for (int64_t u = 0; u < kSensorDim * p.n_sensors && !sensor_free; ++u) sensor_free = p.sensor_free[u] != 0;
    sd_ = sensor_free ? kSensorDim : 0;
    NS_ = sensor_free ? p.n_sensors : 0;
    so_ = pd_ + kIntrDim;
    xo_ = so_ + sd_;
    if (p.n_sensors > 0) {
      sensor_R_ = p.sensor_R;
      sensor_t_ = p.sensor_t;
    }
    n_red_ = pd_ * N_ + kIntrDim * C_ + kSensorDim * NS_;
    build_point_index();
    build_structure();
  }

  BaSummary run();
  BaCovariance covariance(const std::vector<int64_t>& cols);
  double evaluate(const double* R, const double* t, const double* intr, const double* X, const double* motion,
                  const double* sR, const double* st) const;

 private:
  // -- structure ----------------------------------------------------------
  int64_t n_blocks() const { return N_ + C_ + NS_; }
  int64_t block_of_pose(int64_t i) const { return i; }
  int64_t block_of_cam(int64_t c) const { return N_ + c; }
  int64_t block_of_sensor(int64_t s) const { return N_ + C_ + s; }
  int block_dim(int64_t b) const { return b < N_ ? pd_ : (b < N_ + C_ ? kIntrDim : kSensorDim); }
  int64_t block_offset(int64_t b) const {
    if (b < N_) return pd_ * b;
    if (b < N_ + C_) return pd_ * N_ + kIntrDim * (b - N_);
    return pd_ * N_ + kIntrDim * C_ + kSensorDim * (b - N_ - C_);
  }
  uint64_t key(int64_t a, int64_t b) const { return (uint64_t)a * (uint64_t)n_blocks() + (uint64_t)b; }
  // rig sensor of observation k, or -1
  int64_t sensor_of(int64_t k) const { return (p_.n_sensors > 0 && p_.obs_sensor) ? p_.obs_sensor[k] : -1; }
  // camera (intrinsics) of observation k
  int64_t cam_of(int64_t k) const {
    const int64_t s = sensor_of(k);
    return s >= 0 ? p_.sensor_cam[s] : p_.pose_cam[p_.obs_pose[k]];
  }
  // depth of observation k's point at the given parameters
  double depth_of(int64_t k, const double* R, const double* t, const double* X, const double* sR,
                  const double* st) const {
    const int64_t i = p_.obs_pose[k], j = p_.obs_point[k], s = sensor_of(k);
    const double z0[3] = {0, 0, 0};
    double xc[3];
    rigid(R + 9 * i, t + 3 * i, z0, z0, X + 3 * j, xc);
    if (s >= 0) {
      double xf[3] = {xc[0], xc[1], xc[2]};
      rigid(sR + 9 * s, st + 3 * s, z0, z0, xf, xc);
    }
    return xc[2];
  }

  void build_point_index() {
    pt_start_.assign(P_ + 1, 0);
    for (int64_t k = 0; k < p_.n_obs; ++k) pt_start_[p_.obs_point[k] + 1]++;
    for (int64_t j = 0; j < P_; ++j) pt_start_[j + 1] += pt_start_[j];
    pt_obs_.resize(p_.n_obs);
    std::vector<int64_t> fill(pt_start_.begin(), pt_start_.end() - 1);
    for (int64_t k = 0; k < p_.n_obs; ++k) pt_obs_[fill[p_.obs_point[k]]++] = k;
  }

  void add_pair(int64_t a, int64_t b) {
    if (a > b) std::swap(a, b);
    auto it = pairs_.find(key(a, b));
    if (it != pairs_.end()) return;
    pairs_.emplace(key(a, b), (int64_t)S_size_);
    pair_list_.push_back({a, b, (int64_t)S_size_});
    S_size_ += (size_t)block_dim(a) * block_dim(b);
  }

  void build_structure() {
    const int64_t nb = n_blocks();
    for (int64_t b = 0; b < nb; ++b) add_pair(b, b);
    std::vector<int64_t> blocks;
    for (int64_t j = 0; j < P_; ++j) {
      blocks.clear();
      for (int64_t q = pt_start_[j]; q < pt_start_[j + 1]; ++q) {
        const int64_t k = pt_obs_[q];
        const int64_t i = p_.obs_pose[k];
        blocks.push_back(block_of_pose(i));
        blocks.push_back(block_of_cam(cam_of(k)));
        if (sd_ && sensor_of(k) >= 0) blocks.push_back(block_of_sensor(sensor_of(k)));
      }
      std::sort(blocks.begin(), blocks.end());
      blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
      const bool free_pt = !p_.point_free || p_.point_free[j];
      if (free_pt) {
        for (size_t u = 0; u < blocks.size(); ++u)
          for (size_t v = u; v < blocks.size(); ++v) add_pair(blocks[u], blocks[v]);
      } else {
        for (int64_t q = pt_start_[j]; q < pt_start_[j + 1]; ++q) {
          const int64_t k = pt_obs_[q];
          const int64_t bp = block_of_pose(p_.obs_pose[k]), bc = block_of_cam(cam_of(k));
          add_pair(bp, bc);
          if (sd_ && sensor_of(k) >= 0) {
            add_pair(bp, block_of_sensor(sensor_of(k)));
            add_pair(bc, block_of_sensor(sensor_of(k)));
          }
        }
      }
    }
    // row lists for the matrix-vector product
    rows_.assign(nb, {});
    for (const auto& pr : pair_list_) {
      rows_[pr.a].push_back({pr.b, pr.off, false});
      if (pr.a != pr.b) rows_[pr.b].push_back({pr.a, pr.off, true});
    }
    S_.assign(S_size_, 0.0);
    locks_ = std::make_unique<std::mutex[]>(kLocks);
  }

  // -- linearization --------------------------------------------------------
  // Jacobian columns: pose (6, then 6 motion when PD = 12), intrinsics (9),
  // rig sensor (SD = 6 when sensors are solved), point (3).
  template <int PD, int SD>
  bool linearize_obs_t(int64_t k, const double* R, const double* t, const double* intr, const double* X,
                       ObsLin& out) const {
    constexpr int D = PD + 9 + SD + 3;
    using JT = Jet<D>;
    constexpr int pd = PD;
    const int64_t i = p_.obs_pose[k], j = p_.obs_point[k];
    const int64_t c = cam_of(k), sn = sensor_of(k);
    const uint8_t* pf = p_.pose_free + 6 * i;
    const uint8_t* cf = p_.intr_free + 9 * c;
    const bool xf = !p_.point_free || p_.point_free[j];
    const double* in = intr + 12 * c;
    const double s = p_.obs_time ? p_.obs_time[k] : 0.0;
    JT w[3], dt[3], f[9], Xj[3], mo[6], uv[2], ws[3], dts[3];
    for (int a = 0; a < 3; ++a) {
      w[a] = pf[a] ? JT(0.0, a) : JT(0.0);
      dt[a] = pf[3 + a] ? JT(0.0, 3 + a) : JT(0.0);
      Xj[a] = xf ? JT(X[3 * j + a], pd + 9 + SD + a) : JT(X[3 * j + a]);
    }
    if (sn >= 0) {
      const uint8_t* sf = p_.sensor_free + 6 * sn;
      for (int a = 0; a < 3; ++a) {
        ws[a] = (SD && sf[a]) ? JT(0.0, pd + 9 + a) : JT(0.0);
        dts[a] = (SD && sf[3 + a]) ? JT(0.0, pd + 12 + a) : JT(0.0);
      }
    }
    for (int a = 0; a < 9; ++a) f[a] = cf[a] ? JT(in[a], pd + a) : JT(in[a]);
    const bool moving = p_.motion && s != 0.0;
    if (moving) {
      const double* m = p_.motion + 6 * i;
      const uint8_t* mf = p_.motion_free ? p_.motion_free + 6 * i : nullptr;
      for (int a = 0; a < 6; ++a) mo[a] = (pd == 12 && mf && mf[a]) ? JT(m[a], 6 + a) : JT(m[a]);
    }
    const double* Rs = sn >= 0 ? sensor_R_ + 9 * sn : nullptr;
    const double* ts = sn >= 0 ? sensor_t_ + 3 * sn : nullptr;
    out.valid = project_obs(R + 9 * i, t + 3 * i, in, w, dt, f, Xj, moving ? mo : nullptr, s, uv, Rs, ts,
                            sn >= 0 ? ws : nullptr, sn >= 0 ? dts : nullptr);
    if (!out.valid) {
      out.cost = 0;
      return false;
    }
    const double inv = 1.0 / p_.obs_sigma[k];
    double r0 = (uv[0].a - p_.obs_uv[2 * k]) * inv;
    double r1 = (uv[1].a - p_.obs_uv[2 * k + 1]) * inv;
    double weight;
    out.cost = 0.5 * huber_rho(r0 * r0 + r1 * r1, o_.huber, &weight);
    const double sw = std::sqrt(weight) * inv;
    out.r[0] = r0 * std::sqrt(weight);
    out.r[1] = r1 * std::sqrt(weight);
    for (int a = 0; a < D; ++a) {
      out.J[0][a] = uv[0].v[a] * sw;
      out.J[1][a] = uv[1].v[a] * sw;
    }
    return true;
  }

  bool linearize_obs(int64_t k, const double* R, const double* t, const double* intr, const double* X,
                     ObsLin& out) const {
    if (sd_) return pd_ == kMaxPose ? linearize_obs_t<12, 6>(k, R, t, intr, X, out)
                                    : linearize_obs_t<6, 6>(k, R, t, intr, X, out);
    return pd_ == kMaxPose ? linearize_obs_t<12, 0>(k, R, t, intr, X, out)
                           : linearize_obs_t<6, 0>(k, R, t, intr, X, out);
  }

  struct Touch {
    int64_t block;
    double W[kMaxPose * 3];  // dim x 3
  };

  struct PointLin {
    double V[9], gx[3], Dx[3];
    double cost;
    double gmax;
    std::vector<Touch> touch;
  };

  Touch& touch_of(PointLin& pl, int64_t block) const {
    for (auto& tt : pl.touch)
      if (tt.block == block) return tt;
    pl.touch.push_back(Touch{block, {}});
    return pl.touch.back();
  }

  // Linearizes point j and its observations. With ``global`` the camera
  // terms (U, gc, diag) are added to the shared system.
  void linearize_point(int64_t j, PointLin& pl, bool global) {
    std::memset(pl.V, 0, sizeof pl.V);
    std::memset(pl.gx, 0, sizeof pl.gx);
    pl.cost = 0;
    pl.gmax = 0;
    pl.touch.clear();
    ObsLin ol;
    for (int64_t q = pt_start_[j]; q < pt_start_[j + 1]; ++q) {
      const int64_t k = pt_obs_[q];
      if (!linearize_obs(k, p_.R, p_.t, p_.intr, p_.X, ol)) continue;
      pl.cost += ol.cost;
      const int64_t i = p_.obs_pose[k];
      const int64_t bp = block_of_pose(i), bc = block_of_cam(cam_of(k));
      const int64_t bs = (sd_ && sensor_of(k) >= 0) ? block_of_sensor(sensor_of(k)) : -1;
      // point terms
      const int xo = xo_, io = pd_;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b)
          pl.V[3 * a + b] += ol.J[0][xo + a] * ol.J[0][xo + b] + ol.J[1][xo + a] * ol.J[1][xo + b];
        pl.gx[a] += ol.J[0][xo + a] * ol.r[0] + ol.J[1][xo + a] * ol.r[1];
      }
      Touch& tp = touch_of(pl, bp);
      for (int a = 0; a < pd_; ++a)
        for (int b = 0; b < 3; ++b) tp.W[3 * a + b] += ol.J[0][a] * ol.J[0][xo + b] + ol.J[1][a] * ol.J[1][xo + b];
      Touch& tc = touch_of(pl, bc);
      for (int a = 0; a < 9; ++a)
        for (int b = 0; b < 3; ++b)
          tc.W[3 * a + b] += ol.J[0][io + a] * ol.J[0][xo + b] + ol.J[1][io + a] * ol.J[1][xo + b];
      if (bs >= 0) {
        Touch& ts = touch_of(pl, bs);
        for (int a = 0; a < kSensorDim; ++a)
          for (int b = 0; b < 3; ++b)
            ts.W[3 * a + b] += ol.J[0][so_ + a] * ol.J[0][xo + b] + ol.J[1][so_ + a] * ol.J[1][xo + b];
      }
      if (global) add_camera_terms(bp, bc, bs, ol);
    }
    // control point prior
    if (p_.point_prior) {
      for (int a = 0; a < 3; ++a) {
        const double sg = p_.point_sigma[3 * j + a];
        if (!(sg > 0)) continue;
        const double r = (p_.X[3 * j + a] - p_.point_prior[3 * j + a]) / sg;
        pl.cost += 0.5 * r * r;
        pl.V[4 * a] += 1.0 / (sg * sg);
        pl.gx[a] += r / sg;
      }
    }
    const bool xf = !p_.point_free || p_.point_free[j];
    for (int a = 0; a < 3; ++a) {
      pl.Dx[a] = xf ? std::clamp(pl.V[4 * a], kMinDiag, kMaxDiag) : 0.0;
      if (xf) pl.gmax = std::max(pl.gmax, std::abs(pl.gx[a]));
    }
    std::sort(pl.touch.begin(), pl.touch.end(), [](const Touch& x, const Touch& y) { return x.block < y.block; });
  }

  void add_block(int64_t a, int64_t b, const double* M, int da, int db) {
    // M is da x db for the ordered pair (a, b) with a <= b
    const int64_t off = pairs_.at(key(a, b));
    std::lock_guard<std::mutex> g(locks_[(size_t)off % kLocks]);
    double* S = S_.data() + off;
    for (int u = 0; u < da * db; ++u) S[u] += M[u];
  }

  // Adds one observation's terms to the pose, camera and (bs >= 0) sensor
  // blocks; the block indices increase in that order.
  void add_camera_terms(int64_t bp, int64_t bc, int64_t bs, const ObsLin& ol) {
    const int64_t blk[3] = {bp, bc, bs};
    const int col[3] = {0, pd_, so_};
    const int dim[3] = {pd_, kIntrDim, kSensorDim};
    const int nblk = bs >= 0 ? 3 : 2;
    double M[kMaxPose * kMaxPose];
    for (int u = 0; u < nblk; ++u)
      for (int v = u; v < nblk; ++v) {
        const int du = dim[u], dv = dim[v], cu = col[u], cv = col[v];
        for (int a = 0; a < du; ++a)
          for (int b = 0; b < dv; ++b)
            M[dv * a + b] = ol.J[0][cu + a] * ol.J[0][cv + b] + ol.J[1][cu + a] * ol.J[1][cv + b];
        add_block(blk[u], blk[v], M, du, dv);
        if (u == v) {
          const int64_t ob = block_offset(blk[u]);
          for (int a = 0; a < du; ++a) {
            atomic_add(gc_[ob + a], ol.J[0][cu + a] * ol.r[0] + ol.J[1][cu + a] * ol.r[1]);
            atomic_add(diag_[ob + a], M[(du + 1) * a]);
          }
        }
      }
  }

  // Priors on the rig sensor constants (rotation residual from the rotation
  // vector of R_s R0^T, Jacobian taken as the identity).
  void add_sensor_priors(double& cost) {
    if (!sd_ || !p_.sensor_sigma || !p_.sensor_prior_R || !p_.sensor_prior_t) return;
    for (int64_t s = 0; s < NS_; ++s) {
      double r[6];
      sensor_residual(s, sensor_R_, sensor_t_, r);
      const uint8_t* sf = p_.sensor_free + 6 * s;
      double U[36] = {};
      bool any = false;
      const int64_t ob = block_offset(block_of_sensor(s));
      for (int a = 0; a < 6; ++a) {
        const double sg = p_.sensor_sigma[6 * s + a];
        if (!sf[a] || !(sg > 0)) continue;
        const double ra = r[a] / sg;
        cost += 0.5 * ra * ra;
        U[7 * a] = 1.0 / (sg * sg);
        gc_[ob + a] += ra / sg;
        diag_[ob + a] += U[7 * a];
        any = true;
      }
      if (any) add_block(block_of_sensor(s), block_of_sensor(s), U, 6, 6);
    }
  }

  void sensor_residual(int64_t s, const double* sR, const double* st, double r[6]) const {
    const double* R = sR + 9 * s;
    const double* R0 = p_.sensor_prior_R + 9 * s;
    double E[9];  // R R0^T
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) E[3 * a + b] = R[3 * a] * R0[3 * b] + R[3 * a + 1] * R0[3 * b + 1] + R[3 * a + 2] * R0[3 * b + 2];
    rot_log(E, r);
    for (int a = 0; a < 3; ++a) r[3 + a] = st[3 * s + a] - p_.sensor_prior_t[3 * s + a];
  }

  // Camera position priors and, with free motion, the motion priors.
  void add_pose_priors(double& cost) {
    const bool motion = pd_ == kMaxPose && p_.motion_sigma && p_.motion_prior;
    if (!p_.center_prior && !motion) return;
    const int pd = pd_;
    for (int64_t i = 0; i < N_; ++i) {
      double U[kMaxPose * kMaxPose] = {};
      bool any = false;
      const int64_t op = block_offset(block_of_pose(i));
      const double* cs = p_.center_prior ? p_.center_sigma + 3 * i : nullptr;
      if (cs && ((cs[0] > 0) || (cs[1] > 0) || (cs[2] > 0))) {
        const uint8_t* pf = p_.pose_free + 6 * i;
        using J6 = Jet<6>;
        J6 w[3], tt[3];
        for (int a = 0; a < 3; ++a) {
          w[a] = pf[a] ? J6(0.0, a) : J6(0.0);
          // The prior holds the antenna position A = C + R^T L = -R^T (t - L).
          const double ta = p_.t[3 * i + a] - (p_.lever_arm ? p_.lever_arm[3 * i + a] : 0.0);
          tt[a] = pf[3 + a] ? J6(ta, 3 + a) : J6(ta);
        }
        // A = -R^T ((t - L) - w x (t - L))
        J6 v[3];
        v[0] = tt[0] - (w[1] * tt[2] - w[2] * tt[1]);
        v[1] = tt[1] - (w[2] * tt[0] - w[0] * tt[2]);
        v[2] = tt[2] - (w[0] * tt[1] - w[1] * tt[0]);
        const double* R = p_.R + 9 * i;
        double J[3][6], r[3];
        int rows = 0;
        for (int a = 0; a < 3; ++a) {
          if (!(cs[a] > 0)) continue;
          J6 Ca = -(R[a] * v[0] + R[3 + a] * v[1] + R[6 + a] * v[2]);
          r[rows] = (Ca.a - p_.center_prior[3 * i + a]) / cs[a];
          for (int b = 0; b < 6; ++b) J[rows][b] = Ca.v[b] / cs[a];
          rows++;
        }
        for (int q = 0; q < rows; ++q) {
          cost += 0.5 * r[q] * r[q];
          for (int a = 0; a < 6; ++a) {
            for (int b = 0; b < 6; ++b) U[pd * a + b] += J[q][a] * J[q][b];
            gc_[op + a] += J[q][a] * r[q];
          }
        }
        any = rows > 0;
      }
      if (motion) {
        const uint8_t* mf = p_.motion_free + 6 * i;
        for (int a = 0; a < 6; ++a) {
          const double sg = p_.motion_sigma[6 * i + a];
          if (!mf[a] || !(sg > 0)) continue;
          const double r = (p_.motion[6 * i + a] - p_.motion_prior[6 * i + a]) / sg;
          cost += 0.5 * r * r;
          U[(pd + 1) * (6 + a)] += 1.0 / (sg * sg);
          gc_[op + 6 + a] += r / sg;
          any = true;
        }
      }
      if (!any) continue;
      for (int a = 0; a < pd; ++a) diag_[op + a] += U[(pd + 1) * a];
      add_block(i, i, U, pd, pd);
    }
  }

  // Builds S and rhs for damping lambda; returns the cost at the current
  // parameters and sets gmax_.
  double assemble(double lambda) {
    std::fill(S_.begin(), S_.end(), 0.0);
    gc_.assign(n_red_, 0.0);
    diag_.assign(n_red_, 0.0);
    rhs_.assign(n_red_, 0.0);
    double cost = 0;
    add_pose_priors(cost);
    add_sensor_priors(cost);
    double gmax = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(+ : cost)
#endif
    {
      PointLin pl;
      std::vector<double> T;
      double gmax_local = 0;  // max reductions need OpenMP 3.1; MSVC has 2.0
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
      for (int64_t j = 0; j < P_; ++j) {
        linearize_point(j, pl, true);
        cost += pl.cost;
        gmax_local = std::max(gmax_local, pl.gmax);
        const bool xf = !p_.point_free || p_.point_free[j];
        if (!xf || pl.touch.empty()) continue;
        double Vd[9], Vi[9];
        std::memcpy(Vd, pl.V, sizeof Vd);
        const double ridge = v_ridge_ * (pl.V[0] + pl.V[4] + pl.V[8]) / 3.0;
        for (int a = 0; a < 3; ++a) Vd[4 * a] += lambda * pl.Dx[a] + ridge;
        if (!inverse3(Vd, Vi)) continue;
        // T_a = W_a Vi  (dim x 3)
        const size_t nt = pl.touch.size();
        T.resize(nt * 36);
        for (size_t u = 0; u < nt; ++u) {
          const int da = block_dim(pl.touch[u].block);
          const double* W = pl.touch[u].W;
          double* Tu = T.data() + 36 * u;
          for (int a = 0; a < da; ++a)
            for (int b = 0; b < 3; ++b)
              Tu[3 * a + b] = W[3 * a] * Vi[b] + W[3 * a + 1] * Vi[3 + b] + W[3 * a + 2] * Vi[6 + b];
          const int64_t oa = block_offset(pl.touch[u].block);
          for (int a = 0; a < da; ++a)
            atomic_add(rhs_[oa + a], Tu[3 * a] * pl.gx[0] + Tu[3 * a + 1] * pl.gx[1] + Tu[3 * a + 2] * pl.gx[2]);
        }
        double M[kMaxPose * kMaxPose];
        for (size_t u = 0; u < nt; ++u) {
          const int da = block_dim(pl.touch[u].block);
          const double* Tu = T.data() + 36 * u;
          for (size_t v = u; v < nt; ++v) {
            const int db = block_dim(pl.touch[v].block);
            const double* Wv = pl.touch[v].W;
            for (int a = 0; a < da; ++a)
              for (int b = 0; b < db; ++b)
                M[db * a + b] = -(Tu[3 * a] * Wv[3 * b] + Tu[3 * a + 1] * Wv[3 * b + 1] + Tu[3 * a + 2] * Wv[3 * b + 2]);
            add_block(pl.touch[u].block, pl.touch[v].block, M, da, db);
          }
        }
      }
#ifdef _OPENMP
#pragma omp critical(topolux_gmax)
#endif
      gmax = std::max(gmax, gmax_local);
    }
    // damping, fixed or unobserved dimensions, right-hand side
    for (int64_t b = 0; b < n_blocks(); ++b) {
      const int d = block_dim(b);
      const int64_t ob = block_offset(b);
      double* S = S_.data() + pairs_.at(key(b, b));
      for (int a = 0; a < d; ++a) {
        const double dg = diag_[ob + a];
        if (dg > 0) {
          S[d * a + a] += lambda * std::clamp(dg, kMinDiag, kMaxDiag);
          rhs_[ob + a] -= gc_[ob + a];
          gmax = std::max(gmax, std::abs(gc_[ob + a]));
        } else {
          for (int c = 0; c < d; ++c) S[d * a + c] = S[d * c + a] = 0.0;
          S[d * a + a] = 1.0;
          rhs_[ob + a] = 0.0;
          zero_dims_.push_back(ob + a);
        }
      }
    }
    // a dimension without diagonal has no off-diagonal terms either, but be safe
    if (!zero_dims_.empty()) clear_zero_dims();
    gmax_ = gmax;
    return cost;
  }

  void clear_zero_dims() {
    std::vector<uint8_t> zero(n_red_, 0);
    for (auto z : zero_dims_) zero[z] = 1;
    zero_dims_.clear();
    for (const auto& pr : pair_list_) {
      if (pr.a == pr.b) continue;
      const int da = block_dim(pr.a), db = block_dim(pr.b);
      const int64_t oa = block_offset(pr.a), ob = block_offset(pr.b);
      double* S = S_.data() + pr.off;
      for (int a = 0; a < da; ++a)
        for (int b = 0; b < db; ++b)
          if (zero[oa + a] || zero[ob + b]) S[db * a + b] = 0.0;
    }
  }

  // -- linear solvers ------------------------------------------------------
  bool solve_dense(std::vector<double>& x) {
    std::vector<double> A;
    if (!factor_dense(A)) return false;
    x = rhs_;
    cholesky_solve(A.data(), (int)n_red_, x.data());
    return true;
  }

  // Dense copy of the reduced system, Cholesky factorized in place.
  bool factor_dense(std::vector<double>& A) const {
    const int n = (int)n_red_;
    A.assign((size_t)n * n, 0.0);
    for (const auto& pr : pair_list_) {
      const int da = block_dim(pr.a), db = block_dim(pr.b);
      const int64_t oa = block_offset(pr.a), ob = block_offset(pr.b);
      const double* S = S_.data() + pr.off;
      for (int a = 0; a < da; ++a)
        for (int b = 0; b < db; ++b) {
          A[(oa + a) * n + (ob + b)] = S[db * a + b];
          A[(ob + b) * n + (oa + a)] = S[db * a + b];
        }
    }
    return cholesky(A.data(), n);
  }

  void matvec(const double* x, double* y) const {
    const int64_t nb = n_blocks();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int64_t a = 0; a < nb; ++a) {
      const int da = block_dim(a);
      const int64_t oa = block_offset(a);
      double acc[kMaxPose] = {};
      for (const auto& e : rows_[a]) {
        const int db = block_dim(e.b);
        const int64_t ob = block_offset(e.b);
        const double* S = S_.data() + e.off;
        if (!e.transposed) {
          for (int u = 0; u < da; ++u)
            for (int v = 0; v < db; ++v) acc[u] += S[db * u + v] * x[ob + v];
        } else {
          // stored block is (e.b, a): db x da
          for (int u = 0; u < da; ++u)
            for (int v = 0; v < db; ++v) acc[u] += S[da * v + u] * x[ob + v];
        }
      }
      for (int u = 0; u < da; ++u) y[oa + u] = acc[u];
    }
  }

  int pcg_limit() const {
    if (o_.pcg_max_iterations > 0) return o_.pcg_max_iterations;
    return (int)std::clamp<int64_t>(n_red_, kPcgAutoMin, kPcgAutoMax);
  }

  bool solve_pcg(std::vector<double>& x, int& iters) {
    std::vector<double> Pf;
    std::vector<int64_t> poff;
    block_jacobi(Pf, poff);
    return pcg(rhs_.data(), x, iters, Pf, poff);
  }

  // block-Jacobi preconditioner: Cholesky factors of the diagonal blocks
  void block_jacobi(std::vector<double>& Pf, std::vector<int64_t>& poff) const {
    const int64_t nb = n_blocks();
    Pf.assign(S_size_diag(), 0.0);
    poff.assign(nb, 0);
    {
      int64_t o = 0;
      for (int64_t b = 0; b < nb; ++b) {
        poff[b] = o;
        const int d = block_dim(b);
        const double* S = S_.data() + pairs_.at(key(b, b));
        std::memcpy(Pf.data() + o, S, sizeof(double) * d * d);
        if (!cholesky(Pf.data() + o, d)) {
          // fall back to the diagonal
          std::fill(Pf.data() + o, Pf.data() + o + d * d, 0.0);
          for (int a = 0; a < d; ++a) Pf[o + d * a + a] = std::sqrt(std::max(S[d * a + a], kMinDiag));
        }
        o += d * d;
      }
    }
  }

  // Preconditioned conjugate gradients for S x = b (b has n_red_ entries).
  bool pcg(const double* b, std::vector<double>& x, int& iters, const std::vector<double>& Pf,
           const std::vector<int64_t>& poff) const {
    const int64_t n = n_red_, nb = n_blocks();
    auto precond = [&](const double* r, double* z) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for (int64_t b = 0; b < nb; ++b) {
        const int d = block_dim(b);
        const int64_t ob = block_offset(b);
        std::memcpy(z + ob, r + ob, sizeof(double) * d);
        cholesky_solve(Pf.data() + poff[b], d, z + ob);
      }
    };
    x.assign(n, 0.0);
    std::vector<double> r(b, b + n), z(n), pv(n), q(n);
    precond(r.data(), z.data());
    pv = z;
    double rz = 0, bn = 0;
    for (int64_t u = 0; u < n; ++u) {
      rz += r[u] * z[u];
      bn += rhs_[u] * rhs_[u];
    }
    bn = std::sqrt(bn);
    if (bn == 0) {
      iters = 0;
      return true;
    }
    iters = 0;
    const int limit = pcg_limit();
    for (int it = 0; it < limit; ++it) {
      matvec(pv.data(), q.data());
      double pq = 0;
      for (int64_t u = 0; u < n; ++u) pq += pv[u] * q[u];
      if (!(pq > 0)) return it > 0;
      const double alpha = rz / pq;
      double rn = 0;
      for (int64_t u = 0; u < n; ++u) {
        x[u] += alpha * pv[u];
        r[u] -= alpha * q[u];
        rn += r[u] * r[u];
      }
      iters = it + 1;
      if (std::sqrt(rn) <= o_.pcg_tolerance * bn) break;
      precond(r.data(), z.data());
      double rz_new = 0;
      for (int64_t u = 0; u < n; ++u) rz_new += r[u] * z[u];
      const double beta = rz_new / rz;
      rz = rz_new;
      for (int64_t u = 0; u < n; ++u) pv[u] = z[u] + beta * pv[u];
    }
    return true;
  }

  size_t S_size_diag() const {
    return (size_t)pd_ * pd_ * N_ + (size_t)kIntrDim * kIntrDim * C_ + (size_t)kSensorDim * kSensorDim * NS_;
  }

  // -- back substitution -----------------------------------------------------
  // Computes point steps and the model's predicted reduction.
  double back_substitute(double lambda, const std::vector<double>& dc, std::vector<double>& dx) {
    dx.assign(3 * P_, 0.0);
    double pred = 0;
    for (int64_t u = 0; u < n_red_; ++u) {
      if (diag_[u] > 0) pred += -gc_[u] * dc[u] + lambda * std::clamp(diag_[u], kMinDiag, kMaxDiag) * dc[u] * dc[u];
    }
#ifdef _OPENMP
#pragma omp parallel reduction(+ : pred)
#endif
    {
      PointLin pl;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
      for (int64_t j = 0; j < P_; ++j) {
        const bool xf = !p_.point_free || p_.point_free[j];
        if (!xf) continue;
        linearize_point(j, pl, false);
        double Vd[9], Vi[9];
        std::memcpy(Vd, pl.V, sizeof Vd);
        const double ridge = v_ridge_ * (pl.V[0] + pl.V[4] + pl.V[8]) / 3.0;
        for (int a = 0; a < 3; ++a) Vd[4 * a] += lambda * pl.Dx[a] + ridge;
        if (!inverse3(Vd, Vi)) continue;
        double rhs[3] = {-pl.gx[0], -pl.gx[1], -pl.gx[2]};
        for (const auto& tt : pl.touch) {
          const int d = block_dim(tt.block);
          const int64_t ob = block_offset(tt.block);
          for (int a = 0; a < d; ++a)
            for (int b = 0; b < 3; ++b) rhs[b] -= tt.W[3 * a + b] * dc[ob + a];
        }
        for (int a = 0; a < 3; ++a) {
          const double v = Vi[3 * a] * rhs[0] + Vi[3 * a + 1] * rhs[1] + Vi[3 * a + 2] * rhs[2];
          dx[3 * j + a] = v;
          pred += -pl.gx[a] * v + lambda * pl.Dx[a] * v * v;
        }
      }
    }
    return 0.5 * pred;
  }

  void apply_step(const std::vector<double>& dc, const std::vector<double>& dx, std::vector<double>& R,
                  std::vector<double>& t, std::vector<double>& intr, std::vector<double>& X,
                  std::vector<double>& M, std::vector<double>& SR, std::vector<double>& St) const {
    R.assign(p_.R, p_.R + 9 * N_);
    t.assign(p_.t, p_.t + 3 * N_);
    intr.assign(p_.intr, p_.intr + 12 * C_);
    X.assign(p_.X, p_.X + 3 * P_);
    if (p_.motion)
      M.assign(p_.motion, p_.motion + 6 * N_);
    else
      M.clear();
    for (int64_t i = 0; i < N_; ++i) {
      const double* d = dc.data() + pd_ * i;
      double dR[9], Rn[9];
      rodrigues(d, dR);
      matmul3(dR, p_.R + 9 * i, Rn);
      std::memcpy(R.data() + 9 * i, Rn, sizeof Rn);
      for (int a = 0; a < 3; ++a) t[3 * i + a] += d[3 + a];
      if (pd_ == kMaxPose)
        for (int a = 0; a < 6; ++a) M[6 * i + a] += d[6 + a];
    }
    for (int64_t c = 0; c < C_; ++c)
      for (int a = 0; a < kIntrDim; ++a) intr[12 * c + a] += dc[pd_ * N_ + kIntrDim * c + a];
    for (int64_t u = 0; u < 3 * P_; ++u) X[u] += dx[u];
    SR.assign(sensor_R_, sensor_R_ + 9 * p_.n_sensors);
    St.assign(sensor_t_, sensor_t_ + 3 * p_.n_sensors);
    for (int64_t s = 0; s < NS_; ++s) {
      const double* d = dc.data() + block_offset(block_of_sensor(s));
      double dR[9], Rn[9];
      rodrigues(d, dR);
      matmul3(dR, sensor_R_ + 9 * s, Rn);
      std::memcpy(SR.data() + 9 * s, Rn, sizeof Rn);
      for (int a = 0; a < 3; ++a) St[3 * s + a] += d[3 + a];
    }
  }

  double param_norm() const {
    double s = 0;
    for (int64_t u = 0; u < 3 * N_; ++u) s += p_.t[u] * p_.t[u];
    for (int64_t c = 0; c < C_; ++c)
      for (int a = 0; a < kIntrDim; ++a) s += p_.intr[12 * c + a] * p_.intr[12 * c + a];
    for (int64_t u = 0; u < 3 * P_; ++u) s += p_.X[u] * p_.X[u];
    for (int64_t u = 0; u < 3 * NS_; ++u) s += sensor_t_[u] * sensor_t_[u];
    return std::sqrt(s);
  }

  struct Pair {
    int64_t a, b, off;
  };
  struct RowEntry {
    int64_t b, off;
    bool transposed;
  };
  static constexpr size_t kLocks = 4096;

  BaProblem& p_;
  BaOptions o_;
  int64_t N_, C_, P_, NS_ = 0, n_red_;
  int pd_ = kPoseDim;  // parameters per pose block
  int sd_ = 0;         // parameters per sensor block (0 when no sensor is solved)
  int so_ = kPoseDim + kIntrDim;  // first sensor derivative in the observation Jacobian
  int xo_ = kPoseDim + kIntrDim;  // first point derivative in the observation Jacobian
  double* sensor_R_ = nullptr;
  double* sensor_t_ = nullptr;
  std::vector<int64_t> pt_start_, pt_obs_;
  std::unordered_map<uint64_t, int64_t> pairs_;
  std::vector<Pair> pair_list_;
  std::vector<std::vector<RowEntry>> rows_;
  size_t S_size_ = 0;
  std::vector<double> S_, gc_, diag_, rhs_;
  std::vector<int64_t> zero_dims_;
  std::unique_ptr<std::mutex[]> locks_;
  double gmax_ = 0;
  double v_ridge_ = 0;
};

double Solver::evaluate(const double* R, const double* t, const double* intr, const double* X,
                        const double* motion, const double* sR, const double* st) const {
  double cost = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : cost) schedule(static)
#endif
  for (int64_t k = 0; k < p_.n_obs; ++k) {
    const int64_t i = p_.obs_pose[k], j = p_.obs_point[k];
    const int64_t c = cam_of(k), sn = sensor_of(k);
    const double* in = intr + 12 * c;
    const double w[3] = {0, 0, 0};
    const double s = p_.obs_time ? p_.obs_time[k] : 0.0;
    const double* mo = motion ? motion + 6 * i : nullptr;
    double uv[2];
    if (!project_obs<double>(R + 9 * i, t + 3 * i, in, w, w, in, X + 3 * j, mo, s, uv, sn >= 0 ? sR + 9 * sn : nullptr,
                             sn >= 0 ? st + 3 * sn : nullptr, w, w))
      continue;
    const double inv = 1.0 / p_.obs_sigma[k];
    const double r0 = (uv[0] - p_.obs_uv[2 * k]) * inv, r1 = (uv[1] - p_.obs_uv[2 * k + 1]) * inv;
    cost += 0.5 * huber_rho(r0 * r0 + r1 * r1, o_.huber, nullptr);
  }
  if (p_.center_prior) {
    for (int64_t i = 0; i < N_; ++i) {
      const double* Ri = R + 9 * i;
      const double* Li = p_.lever_arm ? p_.lever_arm + 3 * i : nullptr;
      double ti[3];
      for (int a = 0; a < 3; ++a) ti[a] = t[3 * i + a] - (Li ? Li[a] : 0.0);
      for (int a = 0; a < 3; ++a) {
        const double sg = p_.center_sigma[3 * i + a];
        if (!(sg > 0)) continue;
        const double C = -(Ri[a] * ti[0] + Ri[3 + a] * ti[1] + Ri[6 + a] * ti[2]);
        const double r = (C - p_.center_prior[3 * i + a]) / sg;
        cost += 0.5 * r * r;
      }
    }
  }
  if (p_.point_prior) {
    for (int64_t j = 0; j < P_; ++j)
      for (int a = 0; a < 3; ++a) {
        const double sg = p_.point_sigma[3 * j + a];
        if (!(sg > 0)) continue;
        const double r = (X[3 * j + a] - p_.point_prior[3 * j + a]) / sg;
        cost += 0.5 * r * r;
      }
  }
  if (pd_ == kMaxPose && motion && p_.motion_sigma && p_.motion_prior) {
    for (int64_t u = 0; u < 6 * N_; ++u) {
      const double sg = p_.motion_sigma[u];
      if (!p_.motion_free[u] || !(sg > 0)) continue;
      const double r = (motion[u] - p_.motion_prior[u]) / sg;
      cost += 0.5 * r * r;
    }
  }
  if (sd_ && p_.sensor_sigma && p_.sensor_prior_R && p_.sensor_prior_t) {
    for (int64_t s = 0; s < NS_; ++s) {
      double r[6];
      sensor_residual(s, sR, st, r);
      for (int a = 0; a < 6; ++a) {
        const double sg = p_.sensor_sigma[6 * s + a];
        if (!p_.sensor_free[6 * s + a] || !(sg > 0)) continue;
        cost += 0.5 * (r[a] / sg) * (r[a] / sg);
      }
    }
  }
  return cost;
}

BaSummary Solver::run() {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  BaSummary s;
  s.reduced_dim = n_red_;
  const bool dense = n_red_ <= o_.dense_max_dim;
  s.solver = dense ? "dense_schur" : "iterative_schur";
  s.pcg_limit = dense ? 0 : pcg_limit();
  double lambda = o_.initial_lambda;
  double nu = 2.0;
  double cost = evaluate(p_.R, p_.t, p_.intr, p_.X, p_.motion, sensor_R_, sensor_t_);
  s.initial_cost = cost;
  std::vector<double> dc, dx, Rn, tn, In, Xn, Mn, SRn, Stn;
  s.termination = "max_iterations";
  for (int it = 0; it < o_.max_iterations; ++it) {
    const double lin_cost = assemble(lambda);
    (void)lin_cost;
    if (gmax_ <= o_.gradient_tolerance) {
      s.termination = "gradient_tolerance";
      break;
    }
    int lin_iters = 0;
    bool ok = dense ? solve_dense(dc) : solve_pcg(dc, lin_iters);
    s.linear_iterations += lin_iters;
    if (!dense && lin_iters >= pcg_limit()) s.linear_solves_at_limit++;
    BaIteration rec{it, cost, lambda, 0.0, lin_iters, false};
    if (!ok) {
      lambda *= nu;
      nu *= 2;
      s.trace.push_back(rec);
      s.iterations++;
      if (lambda > 1e16) {
        s.termination = "linear_solver_failure";
        break;
      }
      continue;
    }
    const double pred = back_substitute(lambda, dc, dx);
    double step2 = 0;
    for (double v : dc) step2 += v * v;
    for (double v : dx) step2 += v * v;
    const double step = std::sqrt(step2);
    rec.step_norm = step;
    const double pnorm = param_norm();
    if (step <= o_.parameter_tolerance * (pnorm + o_.parameter_tolerance)) {
      s.trace.push_back(rec);
      s.iterations++;
      s.termination = "parameter_tolerance";
      break;
    }
    apply_step(dc, dx, Rn, tn, In, Xn, Mn, SRn, Stn);
    const double new_cost = evaluate(Rn.data(), tn.data(), In.data(), Xn.data(), p_.motion ? Mn.data() : nullptr,
                                     SRn.data(), Stn.data());
    const double actual = cost - new_cost;
    const double rho = pred > 0 ? actual / pred : -1.0;
    s.iterations++;
    if (std::isfinite(new_cost) && rho > 0) {
      std::memcpy(p_.R, Rn.data(), sizeof(double) * Rn.size());
      std::memcpy(p_.t, tn.data(), sizeof(double) * tn.size());
      std::memcpy(p_.intr, In.data(), sizeof(double) * In.size());
      std::memcpy(p_.X, Xn.data(), sizeof(double) * Xn.size());
      if (p_.motion) std::memcpy(p_.motion, Mn.data(), sizeof(double) * Mn.size());
      if (NS_ > 0) {
        std::memcpy(p_.sensor_R, SRn.data(), sizeof(double) * SRn.size());
        std::memcpy(p_.sensor_t, Stn.data(), sizeof(double) * Stn.size());
      }
      rec.accepted = true;
      rec.cost = new_cost;
      s.accepted++;
      s.trace.push_back(rec);
      const double tmp = 2 * rho - 1;
      lambda *= std::max(1.0 / 3.0, 1.0 - tmp * tmp * tmp);
      lambda = std::max(lambda, 1e-12);
      nu = 2.0;
      const double rel = actual / std::max(cost, 1e-300);
      cost = new_cost;
      if (rel < o_.function_tolerance) {
        s.termination = "function_tolerance";
        break;
      }
    } else {
      s.trace.push_back(rec);
      lambda *= nu;
      nu *= 2;
      if (lambda > 1e16) {
        s.termination = "no_progress";
        break;
      }
    }
  }
  s.final_cost = cost;
  // observations behind the camera at the end
  int64_t skipped = 0;
  for (int64_t k = 0; k < p_.n_obs; ++k)
    if (!(depth_of(k, p_.R, p_.t, p_.X, sensor_R_, sensor_t_) > kMinDepth)) skipped++;
  s.skipped_observations = skipped;
  s.seconds = std::chrono::duration<double>(clock::now() - t0).count();
  return s;
}

BaCovariance Solver::covariance(const std::vector<int64_t>& cols) {
  BaCovariance out;
  // A point seen by too few rays has a singular normal block; the tiny ridge
  // acts as its pseudo-inverse (its coupling to the cameras lies in the range).
  v_ridge_ = 1e-10;
  out.cost = assemble(0.0);
  v_ridge_ = 0.0;
  out.free.assign(n_red_, 0);
  for (int64_t u = 0; u < n_red_; ++u) out.free[u] = diag_[u] > 0 ? 1 : 0;
  for (int64_t k = 0; k < p_.n_obs; ++k)
    if (depth_of(k, p_.R, p_.t, p_.X, sensor_R_, sensor_t_) > kMinDepth) out.valid_obs++;
  const int64_t k = (int64_t)cols.size();
  out.columns.assign((size_t)k * n_red_, 0.0);
  const bool dense = n_red_ <= o_.dense_max_dim;
  out.solver = dense ? "dense_cholesky" : "pcg";
  std::vector<double> A;
  if (dense && !factor_dense(A)) {
    out.ok = false;
    return out;
  }
  for (int64_t c = 0; c < k; ++c)
    if (cols[c] < 0 || cols[c] >= n_red_) throw std::invalid_argument("bundle_covariance: column out of range");
  std::vector<double> Pf;
  std::vector<int64_t> poff;
  if (!dense) block_jacobi(Pf, poff);
  int64_t lin_iters = 0;
  bool ok = true;
  // the columns are independent: one per thread (the inner loops then run serially)
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : lin_iters) reduction(&& : ok)
#endif
  for (int64_t c = 0; c < k; ++c) {
    std::vector<double> e(n_red_, 0.0), x;
    e[cols[c]] = 1.0;
    if (dense) {
      x = e;
      cholesky_solve(A.data(), (int)n_red_, x.data());
    } else {
      int iters = 0;
      if (!pcg(e.data(), x, iters, Pf, poff)) ok = false;
      lin_iters += iters;
    }
    std::memcpy(out.columns.data() + (size_t)c * n_red_, x.data(), sizeof(double) * n_red_);
  }
  out.linear_iterations = lin_iters;
  if (!ok) out.ok = false;
  return out;
}

}  // namespace

BaCovariance bundle_covariance(BaProblem& p, const BaOptions& opt, const std::vector<int64_t>& cols) {
  Solver solver(p, opt);
  return solver.covariance(cols);
}

BaSummary bundle_adjust(BaProblem& p, const BaOptions& opt) {
  Solver solver(p, opt);
  return solver.run();
}

void reprojection_errors(const BaProblem& p, double* out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t k = 0; k < p.n_obs; ++k) {
    const int64_t i = p.obs_pose[k], j = p.obs_point[k];
    const int64_t sn = (p.n_sensors > 0 && p.obs_sensor) ? p.obs_sensor[k] : -1;
    const double* in = p.intr + 12 * (sn >= 0 ? p.sensor_cam[sn] : p.pose_cam[i]);
    const double w[3] = {0, 0, 0};
    const double s = p.obs_time ? p.obs_time[k] : 0.0;
    const double* mo = p.motion ? p.motion + 6 * i : nullptr;
    double uv[2];
    if (!project_obs<double>(p.R + 9 * i, p.t + 3 * i, in, w, w, in, p.X + 3 * j, mo, s, uv,
                             sn >= 0 ? p.sensor_R + 9 * sn : nullptr, sn >= 0 ? p.sensor_t + 3 * sn : nullptr, w, w)) {
      out[k] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    out[k] = std::hypot(uv[0] - p.obs_uv[2 * k], uv[1] - p.obs_uv[2 * k + 1]);
  }
}

}  // namespace topolux
