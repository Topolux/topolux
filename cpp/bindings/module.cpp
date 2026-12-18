// Python bindings of the Topolux compiled core (module topolux._core).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>

#include <stdexcept>
#include <string>
#include <type_traits>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../ba/ba.hpp"
#include "../cloud/compare.hpp"
#include "../cloud/features.hpp"
#include "../cloud/planes.hpp"
#include "../cloud/octree.hpp"
#include "../dense/census_sgm.hpp"
#include "../dense/fusion.hpp"
#include "../dsm/morph.hpp"
#include "../dsm/rasterize.hpp"
#include "../mesh/raycast.hpp"
#include "../mesh/render.hpp"
#include "../mesh/views.hpp"
#include "../ortho/ortho.hpp"
#include "../vector/contour.hpp"

namespace nb = nanobind;
using namespace nb::literals;

template <typename T, typename... S>
using CArray = nb::ndarray<T, nb::numpy, nb::c_contig, nb::device::cpu, S...>;

static nb::tuple py_rasterize(CArray<const double, nb::shape<-1, 3>> xyz, double x_left, double y_top,
                              double res, int64_t nrows, int64_t ncols, const std::string& reducer) {
  if (res <= 0 || nrows <= 0 || ncols <= 0) throw std::invalid_argument("invalid grid");
  const auto red = topolux::parse_reducer(reducer);
  const size_t cells = static_cast<size_t>(nrows * ncols);
  float* grid = new float[cells];
  int32_t* count = new int32_t[cells];
  {
    nb::gil_scoped_release release;
    topolux::rasterize(xyz.data(), static_cast<int64_t>(xyz.shape(0)), x_left, y_top, res, nrows, ncols, red,
                       grid, count);
  }
  nb::capsule g_owner(grid, [](void* p) noexcept { delete[] static_cast<float*>(p); });
  nb::capsule c_owner(count, [](void* p) noexcept { delete[] static_cast<int32_t*>(p); });
  size_t shape[2] = {static_cast<size_t>(nrows), static_cast<size_t>(ncols)};
  return nb::make_tuple(nb::ndarray<nb::numpy, float, nb::ndim<2>>(grid, 2, shape, g_owner),
                        nb::ndarray<nb::numpy, int32_t, nb::ndim<2>>(count, 2, shape, c_owner));
}

static nb::object py_fill_nodata(CArray<const float, nb::ndim<2>> grid, int iterations) {
  const int64_t nrows = grid.shape(0), ncols = grid.shape(1);
  const size_t cells = static_cast<size_t>(nrows * ncols);
  float* out = new float[cells];
  std::copy(grid.data(), grid.data() + cells, out);
  {
    nb::gil_scoped_release release;
    topolux::fill_nodata(out, nrows, ncols, iterations);
  }
  nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<float*>(p); });
  size_t shape[2] = {static_cast<size_t>(nrows), static_cast<size_t>(ncols)};
  return nb::cast(nb::ndarray<nb::numpy, float, nb::ndim<2>>(out, 2, shape, owner));
}

static nb::object py_minmax_filter(CArray<const float, nb::ndim<2>> grid, int radius, bool take_max) {
  const int64_t nrows = grid.shape(0), ncols = grid.shape(1);
  const size_t cells = static_cast<size_t>(nrows * ncols);
  float* out = new float[cells];
  std::copy(grid.data(), grid.data() + cells, out);
  {
    nb::gil_scoped_release release;
    topolux::minmax_filter(out, nrows, ncols, radius, take_max);
  }
  nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<float*>(p); });
  size_t shape[2] = {static_cast<size_t>(nrows), static_cast<size_t>(ncols)};
  return nb::cast(nb::ndarray<nb::numpy, float, nb::ndim<2>>(out, 2, shape, owner));
}

// Rolling shutter motion (omega, velocity in the camera frame; None = global shutter)
static topolux::RollingShutter make_shutter(const nb::object& motion, double readout, int64_t height) {
  topolux::RollingShutter rs;
  if (motion.is_none() || !(readout > 0)) return rs;
  auto m = nb::cast<CArray<const double, nb::shape<6>>>(motion);
  for (int i = 0; i < 6; ++i) rs.motion[i] = m.data()[i];
  rs.readout = readout;
  rs.height = (double)height;
  return rs;
}

static int64_t py_ortho_update(CArray<const float, nb::ndim<2>> dsm, double x_left, double y_top, double res,
                               CArray<const double, nb::shape<12>> brown, CArray<const double, nb::shape<3, 3>> R,
                               CArray<const double, nb::shape<3>> t, CArray<const uint8_t, nb::ndim<3>> image,
                               CArray<float, nb::ndim<2>> best, CArray<uint8_t, nb::ndim<3>> out,
                               double edge_margin, nb::object motion, double readout) {
  const int64_t nrows = dsm.shape(0), ncols = dsm.shape(1);
  if (best.shape(0) != (size_t)nrows || best.shape(1) != (size_t)ncols || out.shape(0) != (size_t)nrows ||
      out.shape(1) != (size_t)ncols || out.shape(2) != image.shape(2))
    throw std::invalid_argument("ortho_update: best/out must match the DSM shape and image channels");
  topolux::OrthoGrid g{dsm.data(), nrows, ncols, x_left, y_top, res};
  topolux::OrthoImage im{image.data(), (int64_t)image.shape(0), (int64_t)image.shape(1), (int64_t)image.shape(2)};
  im.shutter = make_shutter(motion, readout, im.height);
  nb::gil_scoped_release release;
  return topolux::ortho_update(g, brown.data(), R.data(), t.data(), im, best.data(), out.data(), edge_margin);
}

template <typename A>
static void check_rows(const A& a, size_t rows, const char* name) {
  if (a.shape(0) != rows) throw std::invalid_argument(std::string("bundle_adjust: wrong length of ") + name);
}

// Rig sensor arrays (kept alive for the duration of the call).
struct RigArrays {
  CArray<const int32_t, nb::ndim<1>> obs_sensor;
  CArray<double, nb::shape<-1, 3, 3>> R;
  CArray<double, nb::shape<-1, 3>> t;
  CArray<const int32_t, nb::ndim<1>> cam;
  CArray<const uint8_t, nb::shape<-1, 6>> free;
  CArray<const double, nb::shape<-1, 3, 3>> prior_R;
  CArray<const double, nb::shape<-1, 3>> prior_t;
  CArray<const double, nb::shape<-1, 6>> sigma;
  bool used = false;
};

// ``rig`` is None or a tuple (obs_sensor, sensor_R, sensor_t, sensor_cam,
// sensor_free, sensor_prior_R, sensor_prior_t, sensor_sigma).
static void attach_rig(topolux::BaProblem& p, const nb::object& rig, RigArrays& ra) {
  if (rig.is_none()) return;
  nb::tuple tp = nb::cast<nb::tuple>(rig);
  if (tp.size() != 8) throw std::invalid_argument("bundle_adjust: rig needs 8 arrays");
  ra.obs_sensor = nb::cast<decltype(ra.obs_sensor)>(tp[0]);
  ra.R = nb::cast<decltype(ra.R)>(tp[1]);
  ra.t = nb::cast<decltype(ra.t)>(tp[2]);
  ra.cam = nb::cast<decltype(ra.cam)>(tp[3]);
  ra.free = nb::cast<decltype(ra.free)>(tp[4]);
  ra.prior_R = nb::cast<decltype(ra.prior_R)>(tp[5]);
  ra.prior_t = nb::cast<decltype(ra.prior_t)>(tp[6]);
  ra.sigma = nb::cast<decltype(ra.sigma)>(tp[7]);
  const int64_t S = (int64_t)ra.R.shape(0);
  check_rows(ra.obs_sensor, p.n_obs, "obs_sensor");
  check_rows(ra.t, S, "sensor_t");
  check_rows(ra.cam, S, "sensor_cam");
  check_rows(ra.free, S, "sensor_free");
  check_rows(ra.prior_R, S, "sensor_prior_R");
  check_rows(ra.prior_t, S, "sensor_prior_t");
  check_rows(ra.sigma, S, "sensor_sigma");
  for (int64_t s = 0; s < S; ++s)
    if (ra.cam.data()[s] < 0 || ra.cam.data()[s] >= p.n_cams)
      throw std::invalid_argument("bundle_adjust: sensor camera out of range");
  for (int64_t k = 0; k < p.n_obs; ++k)
    if (ra.obs_sensor.data()[k] < -1 || ra.obs_sensor.data()[k] >= S)
      throw std::invalid_argument("bundle_adjust: observation sensor out of range");
  p.n_sensors = S;
  p.obs_sensor = ra.obs_sensor.data();
  p.sensor_R = ra.R.data();
  p.sensor_t = ra.t.data();
  p.sensor_cam = ra.cam.data();
  p.sensor_free = ra.free.data();
  p.sensor_prior_R = ra.prior_R.data();
  p.sensor_prior_t = ra.prior_t.data();
  p.sensor_sigma = ra.sigma.data();
  ra.used = true;
}

static topolux::BaProblem make_problem(CArray<double, nb::shape<-1, 3, 3>> R, CArray<double, nb::shape<-1, 3>> t,
                                 CArray<double, nb::shape<-1, 12>> intr, CArray<const int32_t, nb::ndim<1>> pose_cam,
                                 CArray<const uint8_t, nb::shape<-1, 6>> pose_free,
                                 CArray<const uint8_t, nb::shape<-1, 9>> intr_free, CArray<double, nb::shape<-1, 3>> X,
                                 CArray<const uint8_t, nb::ndim<1>> point_free,
                                 CArray<const int32_t, nb::ndim<1>> obs_pose, CArray<const int32_t, nb::ndim<1>> obs_point,
                                 CArray<const double, nb::shape<-1, 2>> obs_uv, CArray<const double, nb::ndim<1>> obs_sigma,
                                 CArray<const double, nb::shape<-1, 3>> center_prior,
                                 CArray<const double, nb::shape<-1, 3>> center_sigma,
                                 CArray<const double, nb::shape<-1, 3>> lever_arm,
                                 CArray<const double, nb::shape<-1, 3>> point_prior,
                                 CArray<const double, nb::shape<-1, 3>> point_sigma,
                                 CArray<const double, nb::ndim<1>> obs_time, CArray<double, nb::shape<-1, 6>> motion,
                                 CArray<const uint8_t, nb::shape<-1, 6>> motion_free,
                                 CArray<const double, nb::shape<-1, 6>> motion_prior,
                                 CArray<const double, nb::shape<-1, 6>> motion_sigma) {
  topolux::BaProblem p;
  p.n_poses = (int64_t)R.shape(0);
  p.n_cams = (int64_t)intr.shape(0);
  p.n_points = (int64_t)X.shape(0);
  p.n_obs = (int64_t)obs_pose.shape(0);
  check_rows(t, p.n_poses, "t");
  check_rows(pose_cam, p.n_poses, "pose_cam");
  check_rows(pose_free, p.n_poses, "pose_free");
  check_rows(intr_free, p.n_cams, "intr_free");
  check_rows(point_free, p.n_points, "point_free");
  check_rows(obs_point, p.n_obs, "obs_point");
  check_rows(obs_uv, p.n_obs, "obs_uv");
  check_rows(obs_sigma, p.n_obs, "obs_sigma");
  check_rows(center_prior, p.n_poses, "center_prior");
  check_rows(center_sigma, p.n_poses, "center_sigma");
  check_rows(lever_arm, p.n_poses, "lever_arm");
  check_rows(point_prior, p.n_points, "point_prior");
  check_rows(point_sigma, p.n_points, "point_sigma");
  check_rows(obs_time, p.n_obs, "obs_time");
  check_rows(motion, p.n_poses, "motion");
  check_rows(motion_free, p.n_poses, "motion_free");
  check_rows(motion_prior, p.n_poses, "motion_prior");
  check_rows(motion_sigma, p.n_poses, "motion_sigma");
  for (int64_t i = 0; i < p.n_poses; ++i)
    if (pose_cam.data()[i] < 0 || pose_cam.data()[i] >= p.n_cams)
      throw std::invalid_argument("bundle_adjust: camera index out of range");
  for (int64_t k = 0; k < p.n_obs; ++k) {
    const int32_t i = obs_pose.data()[k], j = obs_point.data()[k];
    if (i < 0 || i >= p.n_poses || j < 0 || j >= p.n_points)
      throw std::invalid_argument("bundle_adjust: observation index out of range");
    if (!(obs_sigma.data()[k] > 0)) throw std::invalid_argument("bundle_adjust: observation sigma must be > 0");
  }
  p.R = R.data();
  p.t = t.data();
  p.intr = intr.data();
  p.X = X.data();
  p.pose_cam = pose_cam.data();
  p.pose_free = pose_free.data();
  p.intr_free = intr_free.data();
  p.point_free = point_free.data();
  p.obs_pose = obs_pose.data();
  p.obs_point = obs_point.data();
  p.obs_uv = obs_uv.data();
  p.obs_sigma = obs_sigma.data();
  p.center_prior = center_prior.data();
  p.center_sigma = center_sigma.data();
  p.lever_arm = lever_arm.data();
  p.point_prior = point_prior.data();
  p.point_sigma = point_sigma.data();
  p.obs_time = obs_time.data();
  p.motion = motion.data();
  p.motion_free = motion_free.data();
  p.motion_prior = motion_prior.data();
  p.motion_sigma = motion_sigma.data();
  return p;
}

static nb::dict py_bundle_adjust(CArray<double, nb::shape<-1, 3, 3>> R, CArray<double, nb::shape<-1, 3>> t,
                                 CArray<double, nb::shape<-1, 12>> intr, CArray<const int32_t, nb::ndim<1>> pose_cam,
                                 CArray<const uint8_t, nb::shape<-1, 6>> pose_free,
                                 CArray<const uint8_t, nb::shape<-1, 9>> intr_free, CArray<double, nb::shape<-1, 3>> X,
                                 CArray<const uint8_t, nb::ndim<1>> point_free,
                                 CArray<const int32_t, nb::ndim<1>> obs_pose, CArray<const int32_t, nb::ndim<1>> obs_point,
                                 CArray<const double, nb::shape<-1, 2>> obs_uv, CArray<const double, nb::ndim<1>> obs_sigma,
                                 CArray<const double, nb::shape<-1, 3>> center_prior,
                                 CArray<const double, nb::shape<-1, 3>> center_sigma,
                                 CArray<const double, nb::shape<-1, 3>> lever_arm,
                                 CArray<const double, nb::shape<-1, 3>> point_prior,
                                 CArray<const double, nb::shape<-1, 3>> point_sigma,
                                 CArray<const double, nb::ndim<1>> obs_time, CArray<double, nb::shape<-1, 6>> motion,
                                 CArray<const uint8_t, nb::shape<-1, 6>> motion_free,
                                 CArray<const double, nb::shape<-1, 6>> motion_prior,
                                 CArray<const double, nb::shape<-1, 6>> motion_sigma, int max_iterations, double huber,
                                 double function_tolerance, double parameter_tolerance, int dense_max_dim,
                                 int pcg_max_iterations, double pcg_tolerance, nb::object rig) {
  topolux::BaProblem p = make_problem(R, t, intr, pose_cam, pose_free, intr_free, X, point_free, obs_pose, obs_point,
                                      obs_uv, obs_sigma, center_prior, center_sigma, lever_arm, point_prior,
                                      point_sigma, obs_time, motion, motion_free, motion_prior, motion_sigma);
  RigArrays ra;
  attach_rig(p, rig, ra);
  topolux::BaOptions o;
  o.max_iterations = max_iterations;
  o.huber = huber;
  o.function_tolerance = function_tolerance;
  o.parameter_tolerance = parameter_tolerance;
  o.dense_max_dim = dense_max_dim;
  o.pcg_max_iterations = pcg_max_iterations;
  o.pcg_tolerance = pcg_tolerance;
  topolux::BaSummary s;
  double* err = new double[p.n_obs > 0 ? p.n_obs : 1];
  {
    nb::gil_scoped_release release;
    s = topolux::bundle_adjust(p, o);
    topolux::reprojection_errors(p, err);
  }
  nb::capsule owner(err, [](void* q) noexcept { delete[] static_cast<double*>(q); });
  size_t shape[1] = {static_cast<size_t>(p.n_obs)};
  nb::dict d;
  d["initial_cost"] = s.initial_cost;
  d["final_cost"] = s.final_cost;
  d["iterations"] = s.iterations;
  d["accepted"] = s.accepted;
  d["reduced_dim"] = s.reduced_dim;
  d["linear_iterations"] = s.linear_iterations;
  d["pcg_limit"] = s.pcg_limit;
  d["linear_solves_at_limit"] = s.linear_solves_at_limit;
  d["skipped_observations"] = s.skipped_observations;
  d["solver"] = s.solver;
  d["termination"] = s.termination;
  d["seconds"] = s.seconds;
  nb::list trace;
  for (const auto& r : s.trace) {
    nb::dict e;
    e["iteration"] = r.iteration;
    e["cost"] = r.cost;
    e["lambda"] = r.lambda;
    e["step_norm"] = r.step_norm;
    e["linear_iterations"] = r.linear_iterations;
    e["accepted"] = r.accepted;
    trace.append(e);
  }
  d["trace"] = trace;
  d["reprojection_errors"] = nb::ndarray<nb::numpy, double, nb::ndim<1>>(err, 1, shape, owner);
  return d;
}

static nb::dict py_bundle_covariance(CArray<double, nb::shape<-1, 3, 3>> R, CArray<double, nb::shape<-1, 3>> t,
                                 CArray<double, nb::shape<-1, 12>> intr, CArray<const int32_t, nb::ndim<1>> pose_cam,
                                 CArray<const uint8_t, nb::shape<-1, 6>> pose_free,
                                 CArray<const uint8_t, nb::shape<-1, 9>> intr_free, CArray<double, nb::shape<-1, 3>> X,
                                 CArray<const uint8_t, nb::ndim<1>> point_free,
                                 CArray<const int32_t, nb::ndim<1>> obs_pose, CArray<const int32_t, nb::ndim<1>> obs_point,
                                 CArray<const double, nb::shape<-1, 2>> obs_uv, CArray<const double, nb::ndim<1>> obs_sigma,
                                 CArray<const double, nb::shape<-1, 3>> center_prior,
                                 CArray<const double, nb::shape<-1, 3>> center_sigma,
                                 CArray<const double, nb::shape<-1, 3>> lever_arm,
                                 CArray<const double, nb::shape<-1, 3>> point_prior,
                                 CArray<const double, nb::shape<-1, 3>> point_sigma,
                                 CArray<const double, nb::ndim<1>> obs_time, CArray<double, nb::shape<-1, 6>> motion,
                                 CArray<const uint8_t, nb::shape<-1, 6>> motion_free,
                                 CArray<const double, nb::shape<-1, 6>> motion_prior,
                                 CArray<const double, nb::shape<-1, 6>> motion_sigma, CArray<const int64_t, nb::ndim<1>> cols, double huber,
                                     int dense_max_dim, int pcg_max_iterations, double pcg_tolerance, nb::object rig) {
  topolux::BaProblem p = make_problem(R, t, intr, pose_cam, pose_free, intr_free, X, point_free, obs_pose, obs_point,
                                      obs_uv, obs_sigma, center_prior, center_sigma, lever_arm, point_prior,
                                      point_sigma, obs_time, motion, motion_free, motion_prior, motion_sigma);
  RigArrays ra;
  attach_rig(p, rig, ra);
  topolux::BaOptions o;
  o.huber = huber;
  o.dense_max_dim = dense_max_dim;
  o.pcg_max_iterations = pcg_max_iterations;
  o.pcg_tolerance = pcg_tolerance;
  std::vector<int64_t> c(cols.data(), cols.data() + cols.shape(0));
  topolux::BaCovariance r;
  {
    nb::gil_scoped_release release;
    r = topolux::bundle_covariance(p, o, c);
  }
  const size_t n = r.free.size(), k = c.size();
  double* cv = new double[k * n > 0 ? k * n : 1];
  std::copy(r.columns.begin(), r.columns.end(), cv);
  nb::capsule own_c(cv, [](void* q) noexcept { delete[] static_cast<double*>(q); });
  uint8_t* fr = new uint8_t[n > 0 ? n : 1];
  std::copy(r.free.begin(), r.free.end(), fr);
  nb::capsule own_f(fr, [](void* q) noexcept { delete[] static_cast<uint8_t*>(q); });
  size_t shape_c[2] = {k, n};
  size_t shape_f[1] = {n};
  nb::dict d;
  d["columns"] = nb::ndarray<nb::numpy, double, nb::ndim<2>>(cv, 2, shape_c, own_c);
  d["free"] = nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(fr, 1, shape_f, own_f);
  d["cost"] = r.cost;
  d["valid_obs"] = r.valid_obs;
  d["linear_iterations"] = r.linear_iterations;
  d["solver"] = r.solver;
  d["ok"] = r.ok;
  return d;
}

template <typename Pix>
static int64_t ortho_accumulate_impl(CArray<const float, nb::ndim<2>> dsm, double x_left, double y_top, double res,
                                     CArray<const double, nb::shape<12>> brown,
                                     CArray<const double, nb::shape<3, 3>> R, CArray<const double, nb::shape<3>> t,
                                     CArray<const Pix, nb::ndim<3>> image, CArray<float, nb::ndim<2>> best,
                                     CArray<float, nb::ndim<2>> wsum, CArray<float, nb::ndim<3>> acc,
                                     double edge_margin, double blend, bool visibility, double buffer_scale,
                                     double occlusion_tol, nb::object motion, double readout) {
  const int64_t nrows = dsm.shape(0), ncols = dsm.shape(1);
  if (best.shape(0) != (size_t)nrows || best.shape(1) != (size_t)ncols || wsum.shape(0) != (size_t)nrows ||
      wsum.shape(1) != (size_t)ncols || acc.shape(0) != (size_t)nrows || acc.shape(1) != (size_t)ncols ||
      acc.shape(2) != image.shape(2))
    throw std::invalid_argument("ortho_accumulate: best/wsum/acc must match the DSM shape and image channels");
  topolux::OrthoGrid g{dsm.data(), nrows, ncols, x_left, y_top, res};
  topolux::OrthoImage im{nullptr, (int64_t)image.shape(0), (int64_t)image.shape(1), (int64_t)image.shape(2)};
  if constexpr (std::is_same_v<Pix, float>)
    im.fdata = image.data();
  else
    im.data = image.data();
  im.shutter = make_shutter(motion, readout, im.height);
  topolux::TrueOrthoParams p;
  p.edge_margin = edge_margin;
  p.blend = blend;
  p.visibility = visibility;
  p.buffer_scale = buffer_scale;
  p.occlusion_tol = occlusion_tol;
  nb::gil_scoped_release release;
  return topolux::ortho_accumulate(g, brown.data(), R.data(), t.data(), im, p, best.data(), wsum.data(), acc.data());
}


static int64_t py_face_views(CArray<const double, nb::shape<-1, 3>> V, CArray<const int32_t, nb::shape<-1, 3>> F,
                             CArray<const double, nb::shape<12>> brown, CArray<const double, nb::shape<3, 3>> R,
                             CArray<const double, nb::shape<3>> t, int64_t width, int64_t height,
                             CArray<float, nb::ndim<1>> score, CArray<float, nb::shape<-1, 6>> uv,
                             double buffer_scale, double depth_tol, double edge_margin) {
  const int64_t nv = V.shape(0), nf = F.shape(0);
  if (score.shape(0) != (size_t)nf || uv.shape(0) != (size_t)nf)
    throw std::invalid_argument("face_views: score and uv need one row per face");
  const int32_t* f = F.data();
  for (int64_t i = 0; i < 3 * nf; ++i)
    if (f[i] < 0 || f[i] >= nv) throw std::invalid_argument("face_views: face index out of range");
  topolux::FaceViewParams p;
  p.buffer_scale = buffer_scale;
  p.depth_tol = depth_tol;
  p.edge_margin = edge_margin;
  nb::gil_scoped_release release;
  return topolux::face_views(V.data(), nv, f, nf, brown.data(), R.data(), t.data(), width, height, p, score.data(),
                             uv.data());
}

// ---- 3D drawing: ray casting and software rendering of a mesh
static nb::tuple py_bvh_intersect(const topolux::MeshBvh& b, CArray<const double, nb::shape<-1, 3>> O,
                                  CArray<const double, nb::shape<-1, 3>> D, double tmin, double tmax) {
  const int64_t n = O.shape(0);
  if (D.shape(0) != O.shape(0)) throw std::invalid_argument("intersect: origins and directions differ in length");
  double* t = new double[n > 0 ? n : 1];
  int64_t* f = new int64_t[n > 0 ? n : 1];
  double* uv = new double[n > 0 ? 2 * n : 2];
  {
    nb::gil_scoped_release release;
    b.intersect_many(O.data(), D.data(), n, tmin, tmax, t, f, uv);
  }
  nb::capsule ot(t, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  nb::capsule of(f, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
  nb::capsule ouv(uv, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  size_t s1[1] = {static_cast<size_t>(n)}, s2[2] = {static_cast<size_t>(n), 2};
  return nb::make_tuple(nb::ndarray<nb::numpy, double, nb::ndim<1>>(t, 1, s1, ot),
                        nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(f, 1, s1, of),
                        nb::ndarray<nb::numpy, double, nb::ndim<2>>(uv, 2, s2, ouv));
}

static nb::object py_bvh_faces_near(const topolux::MeshBvh& b, CArray<const double, nb::shape<3>> p, double r) {
  std::vector<int64_t> out = b.faces_near(p.data(), r);
  int64_t* buf = new int64_t[out.size() > 0 ? out.size() : 1];
  std::copy(out.begin(), out.end(), buf);
  nb::capsule owner(buf, [](void* q) noexcept { delete[] static_cast<int64_t*>(q); });
  size_t shape[1] = {out.size()};
  return nb::cast(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(buf, 1, shape, owner));
}

static void py_render_mesh(CArray<const double, nb::shape<-1, 3>> V, CArray<const int32_t, nb::shape<-1, 3>> F,
                           nb::object uv_obj, nb::object page_obj, CArray<const uint8_t, nb::ndim<1>> tex_data,
                           CArray<const int64_t, nb::ndim<1>> tex_offset, CArray<const int32_t, nb::ndim<1>> tex_width,
                           CArray<const int32_t, nb::ndim<1>> tex_height, nb::object face_rgb_obj,
                           CArray<const double, nb::shape<3>> cam, CArray<const double, nb::shape<3, 3>> R, double f,
                           double cx, double cy, double near_z, CArray<const uint8_t, nb::shape<3>> background,
                           CArray<uint8_t, nb::ndim<3>> rgb, CArray<float, nb::ndim<2>> depth,
                           CArray<int32_t, nb::ndim<2>> face) {
  const int64_t nv = V.shape(0), nf = F.shape(0);
  const int64_t H = depth.shape(0), W = depth.shape(1);
  if (rgb.shape(0) != (size_t)H || rgb.shape(1) != (size_t)W || rgb.shape(2) != 3 || face.shape(0) != (size_t)H ||
      face.shape(1) != (size_t)W)
    throw std::invalid_argument("render_mesh: rgb, depth and face must have one shape");
  const int32_t* fi = F.data();
  for (int64_t i = 0; i < 3 * nf; ++i)
    if (fi[i] < 0 || fi[i] >= nv) throw std::invalid_argument("render_mesh: face index out of range");
  const float* uv = nullptr;
  const int32_t* page = nullptr;
  const uint8_t* face_rgb = nullptr;
  CArray<const float, nb::shape<-1, 3, 2>> uv_arr;
  CArray<const int32_t, nb::ndim<1>> page_arr;
  CArray<const uint8_t, nb::shape<-1, 3>> rgb_arr;
  if (!uv_obj.is_none()) {
    uv_arr = nb::cast<CArray<const float, nb::shape<-1, 3, 2>>>(uv_obj);
    page_arr = nb::cast<CArray<const int32_t, nb::ndim<1>>>(page_obj);
    if (uv_arr.shape(0) != (size_t)nf || page_arr.shape(0) != (size_t)nf)
      throw std::invalid_argument("render_mesh: uv and page need one entry per face");
    uv = uv_arr.data();
    page = page_arr.data();
  }
  if (!face_rgb_obj.is_none()) {
    rgb_arr = nb::cast<CArray<const uint8_t, nb::shape<-1, 3>>>(face_rgb_obj);
    if (rgb_arr.shape(0) != (size_t)nf) throw std::invalid_argument("render_mesh: face_rgb needs one row per face");
    face_rgb = rgb_arr.data();
  }
  topolux::TexturePages tex;
  tex.n = tex_offset.shape(0);
  if (tex_width.shape(0) != (size_t)tex.n || tex_height.shape(0) != (size_t)tex.n)
    throw std::invalid_argument("render_mesh: one width and height per texture page");
  for (int64_t p = 0; p < tex.n; ++p)
    if (tex_offset.data()[p] < 0 || tex_width.data()[p] <= 0 || tex_height.data()[p] <= 0 ||
        tex_offset.data()[p] + int64_t(tex_width.data()[p]) * tex_height.data()[p] * 3 > (int64_t)tex_data.shape(0))
      throw std::invalid_argument("render_mesh: texture page outside the data");
  tex.data = tex_data.data();
  tex.offset = tex_offset.data();
  tex.width = tex_width.data();
  tex.height = tex_height.data();
  topolux::RenderView view{};
  for (int k = 0; k < 3; ++k) view.cam[k] = cam.data()[k];
  for (int k = 0; k < 9; ++k) view.R[k] = R.data()[k];
  view.f = f;
  view.cx = cx;
  view.cy = cy;
  view.width = W;
  view.height = H;
  view.near_z = near_z;
  for (int k = 0; k < 3; ++k) view.background[k] = background.data()[k];
  nb::gil_scoped_release release;
  topolux::render_mesh(V.data(), nv, fi, nf, uv, page, tex, face_rgb, view, rgb.data(), depth.data(), face.data());
}

static void py_voxel_features(CArray<const int64_t, nb::ndim<1>> keys, int bits, CArray<const double, nb::ndim<1>> cnt,
                              CArray<const double, nb::shape<-1, 3>> s1, CArray<const double, nb::shape<-1, 6>> s2,
                              CArray<const double, nb::ndim<1>> sv, CArray<double, nb::shape<-1, 5>> feat,
                              CArray<double, nb::shape<-1, 3>> normal, CArray<double, nb::ndim<1>> mv) {
  const size_t m = keys.shape(0);
  if (cnt.shape(0) != m || s1.shape(0) != m || s2.shape(0) != m || feat.shape(0) != m || normal.shape(0) != m)
    throw std::invalid_argument("voxel_features: arrays need one row per voxel");
  const bool with_values = sv.shape(0) > 0;
  if (with_values && (sv.shape(0) != m || mv.shape(0) != m))
    throw std::invalid_argument("voxel_features: sv and mv need one value per voxel");
  if (bits < 1 || bits > 21) throw std::invalid_argument("voxel_features: bits must be in 1..21");
  nb::gil_scoped_release release;
  topolux::voxel_features(keys.data(), (int64_t)m, bits, cnt.data(), s1.data(), s2.data(),
                          with_values ? sv.data() : nullptr, feat.data(), normal.data(),
                          with_values ? mv.data() : nullptr);
}

static void py_set_num_threads(int n) {
#ifdef _OPENMP
  if (n > 0) omp_set_num_threads(n);
#else
  (void)n;
#endif
}

static bool py_has_openmp() {
#ifdef _OPENMP
  return true;
#else
  return false;
#endif
}

template <typename T, size_t N>
static nb::object to_numpy(std::vector<T>&& v) {
  auto* buf = new std::vector<T>(std::move(v));
  nb::capsule owner(buf, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  size_t shape[2] = {buf->size() / N, N};
  return nb::cast(nb::ndarray<nb::numpy, T>(buf->data(), N == 1 ? 1 : 2, shape, owner));
}

static int64_t py_fusion_add_disparity(topolux::VoxelFusion& f, CArray<const float, nb::ndim<2>> disp,
                                       CArray<const uint8_t, nb::shape<-1, -1, 3>> rgb, int vertical,
                                       CArray<const double, nb::shape<6>> intr,
                                       CArray<const double, nb::shape<3, 3>> M,
                                       CArray<const double, nb::shape<3>> b) {
  if (rgb.shape(0) != disp.shape(0) || rgb.shape(1) != disp.shape(1))
    throw std::invalid_argument("disparity and colour images differ in size");
  topolux::Rectification r{};
  r.vertical = vertical;
  r.fx = intr.data()[0];
  r.fy = intr.data()[1];
  r.cx = intr.data()[2];
  r.cy = intr.data()[3];
  r.dc = intr.data()[4];
  r.tf = intr.data()[5];
  for (int i = 0; i < 9; ++i) r.M[i] = M.data()[i];
  for (int i = 0; i < 3; ++i) r.b[i] = b.data()[i];
  nb::gil_scoped_release release;
  return f.add_disparity(disp.data(), static_cast<int64_t>(disp.shape(0)), static_cast<int64_t>(disp.shape(1)),
                         rgb.data(), r);
}

static int64_t py_fusion_add_points(topolux::VoxelFusion& f, CArray<const double, nb::shape<-1, 3>> xyz,
                                    CArray<const uint8_t, nb::shape<-1, 3>> rgb) {
  if (xyz.shape(0) != rgb.shape(0)) throw std::invalid_argument("points and colours differ in length");
  nb::gil_scoped_release release;
  return f.add_points(xyz.data(), rgb.data(), static_cast<int64_t>(xyz.shape(0)));
}

static nb::tuple py_fusion_result(const topolux::VoxelFusion& f, int min_support) {
  std::vector<double> xyz;
  std::vector<uint8_t> rgb;
  std::vector<int32_t> support;
  {
    nb::gil_scoped_release release;
    f.result(min_support, xyz, rgb, support);
  }
  return nb::make_tuple(to_numpy<double, 3>(std::move(xyz)), to_numpy<uint8_t, 3>(std::move(rgb)),
                        to_numpy<int32_t, 1>(std::move(support)));
}

static nb::tuple py_contour_lines(CArray<const float, nb::ndim<2>> grid, CArray<const double, nb::ndim<1>> levels) {
  std::vector<int32_t> level;
  std::vector<uint8_t> closed;
  std::vector<int64_t> offsets;
  std::vector<double> xy;
  {
    nb::gil_scoped_release release;
    topolux::contour_lines(grid.data(), (int64_t)grid.shape(0), (int64_t)grid.shape(1), levels.data(),
                           (int64_t)levels.shape(0), level, closed, offsets, xy);
  }
  return nb::make_tuple(to_numpy<int32_t, 1>(std::move(level)), to_numpy<uint8_t, 1>(std::move(closed)),
                        to_numpy<int64_t, 1>(std::move(offsets)), to_numpy<double, 2>(std::move(xy)));
}

static nb::tuple py_segment_planes(CArray<const double, nb::shape<-1, 3>> xyz, double radius, double max_angle,
                                   double max_dist, int64_t min_points) {
  if (radius <= 0) throw std::invalid_argument("segment_planes: radius must be positive");
  const int64_t n = (int64_t)xyz.shape(0);
  std::vector<int32_t> labels(n);
  std::vector<double> normal(3 * n), curvature(n), planes;
  {
    nb::gil_scoped_release release;
    topolux::segment_planes(xyz.data(), n, radius, max_angle, max_dist, min_points, labels.data(), planes,
                            normal.data(), curvature.data());
  }
  return nb::make_tuple(to_numpy<int32_t, 1>(std::move(labels)), to_numpy<double, 4>(std::move(planes)),
                        to_numpy<double, 3>(std::move(normal)), to_numpy<double, 1>(std::move(curvature)));
}

static nb::tuple py_nearest_distances(CArray<const double, nb::shape<-1, 3>> ref,
                                      CArray<const double, nb::shape<-1, 3>> query, double cell, double max_dist) {
  if (cell <= 0) throw std::invalid_argument("nearest_distances: cell must be positive");
  const int64_t n = (int64_t)query.shape(0);
  std::vector<double> dist(n);
  std::vector<int64_t> index(n);
  {
    nb::gil_scoped_release release;
    topolux::nearest_distances(ref.data(), (int64_t)ref.shape(0), query.data(), n, cell, max_dist, dist.data(),
                               index.data());
  }
  return nb::make_tuple(to_numpy<double, 1>(std::move(dist)), to_numpy<int64_t, 1>(std::move(index)));
}

static nb::tuple py_normals_at(CArray<const double, nb::shape<-1, 3>> pts, CArray<const double, nb::shape<-1, 3>> core,
                               double radius) {
  if (radius <= 0) throw std::invalid_argument("normals_at: radius must be positive");
  const int64_t n = (int64_t)core.shape(0);
  std::vector<double> normal(3 * n);
  std::vector<int32_t> count(n);
  {
    nb::gil_scoped_release release;
    topolux::normals_at(pts.data(), (int64_t)pts.shape(0), core.data(), n, radius, normal.data(), count.data());
  }
  return nb::make_tuple(to_numpy<double, 3>(std::move(normal)), to_numpy<int32_t, 1>(std::move(count)));
}

static nb::tuple py_cylinder_stats(CArray<const double, nb::shape<-1, 3>> pts,
                                   CArray<const double, nb::shape<-1, 3>> core,
                                   CArray<const double, nb::shape<-1, 3>> normal, double radius, double half_length) {
  if (radius <= 0 || half_length <= 0) throw std::invalid_argument("cylinder_stats: sizes must be positive");
  if (normal.shape(0) != core.shape(0)) throw std::invalid_argument("cylinder_stats: one normal per core point");
  const int64_t n = (int64_t)core.shape(0);
  std::vector<int32_t> count(n);
  std::vector<double> mean(n), stdev(n);
  {
    nb::gil_scoped_release release;
    topolux::cylinder_stats(pts.data(), (int64_t)pts.shape(0), core.data(), normal.data(), n, radius, half_length,
                            count.data(), mean.data(), stdev.data());
  }
  return nb::make_tuple(to_numpy<int32_t, 1>(std::move(count)), to_numpy<double, 1>(std::move(mean)),
                        to_numpy<double, 1>(std::move(stdev)));
}

static nb::object py_octree_levels(CArray<const int32_t, nb::shape<-1, 3>> cells, int max_depth) {
  const int64_t n = (int64_t)cells.shape(0);
  if (max_depth < 0 || max_depth > 14) throw std::invalid_argument("octree_levels: max_depth must be in 0..14");
  uint8_t* out = new uint8_t[std::max<int64_t>(n, 1)];
  {
    nb::gil_scoped_release release;
    topolux::octree_levels(cells.data(), n, max_depth, out);
  }
  nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
  size_t shape[1] = {(size_t)n};
  return nb::cast(nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(out, 1, shape, owner));
}

static nb::object py_census_sgm(CArray<const uint8_t, nb::ndim<2>> left, CArray<const uint8_t, nb::ndim<2>> right,
                                int dmin, int nd, int p1, int p2, int uniqueness, int max_diff) {
  if (left.shape(0) != right.shape(0) || left.shape(1) != right.shape(1))
    throw std::invalid_argument("census_sgm: images differ in size");
  if (nd < 1 || nd > 512) throw std::invalid_argument("census_sgm: nd must be in 1..512");
  const int h = (int)left.shape(0), w = (int)left.shape(1);
  const size_t cells = (size_t)w * h;
  int16_t* out = new int16_t[cells > 0 ? cells : 1];
  {
    nb::gil_scoped_release release;
    topolux::census_sgm(left.data(), right.data(), w, h, dmin, nd, p1, p2, uniqueness, max_diff, out);
  }
  nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<int16_t*>(p); });
  size_t shape[2] = {(size_t)h, (size_t)w};
  return nb::cast(nb::ndarray<nb::numpy, int16_t, nb::ndim<2>>(out, 2, shape, owner));
}

static void check_rings(const CArray<const double, nb::shape<-1, 2>>& xy,
                        const CArray<const int64_t, nb::ndim<1>>& ro) {
  if (ro.shape(0) < 1) throw std::invalid_argument("ring_offsets needs at least one entry");
  const int64_t* o = ro.data();
  for (size_t k = 0; k + 1 < ro.shape(0); ++k)
    if (o[k] < 0 || o[k + 1] < o[k] || o[k + 1] > (int64_t)xy.shape(0))
      throw std::invalid_argument("ring_offsets out of range");
}

static nb::object py_polygon_mask(CArray<const double, nb::shape<-1, 2>> xy, CArray<const int64_t, nb::ndim<1>> ro,
                                  double x_left, double y_top, double res, int64_t nrows, int64_t ncols) {
  if (res <= 0 || nrows < 0 || ncols < 0) throw std::invalid_argument("invalid grid");
  check_rings(xy, ro);
  const size_t cells = static_cast<size_t>(nrows * ncols);
  uint8_t* out = new uint8_t[cells > 0 ? cells : 1];
  {
    nb::gil_scoped_release release;
    topolux::polygon_mask(xy.data(), ro.data(), (int64_t)ro.shape(0) - 1, x_left, y_top, res, nrows, ncols, out);
  }
  nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
  size_t shape[2] = {static_cast<size_t>(nrows), static_cast<size_t>(ncols)};
  return nb::cast(nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(out, 2, shape, owner));
}

static nb::object py_points_in_polygon(CArray<const double, nb::shape<-1, 2>> pts,
                                       CArray<const double, nb::shape<-1, 2>> xy,
                                       CArray<const int64_t, nb::ndim<1>> ro) {
  check_rings(xy, ro);
  const size_t n = pts.shape(0);
  uint8_t* out = new uint8_t[n > 0 ? n : 1];
  {
    nb::gil_scoped_release release;
    topolux::points_in_polygon(pts.data(), (int64_t)n, xy.data(), ro.data(), (int64_t)ro.shape(0) - 1, out);
  }
  nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
  size_t shape[1] = {n};
  return nb::cast(nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(out, 1, shape, owner));
}

NB_MODULE(_core, m) {
  m.doc() = "Topolux compiled core";
  m.def("rasterize", &py_rasterize, "xyz"_a, "x_left"_a, "y_top"_a, "res"_a, "nrows"_a, "ncols"_a,
        "reducer"_a = "max");
  m.def("fill_nodata", &py_fill_nodata, "grid"_a, "iterations"_a);
  m.def("minmax_filter", &py_minmax_filter, "grid"_a, "radius"_a, "take_max"_a);
  m.def("ortho_update", &py_ortho_update, "dsm"_a, "x_left"_a, "y_top"_a, "res"_a, "brown"_a, "R"_a, "t"_a,
        "image"_a, "best"_a, "out"_a, "edge_margin"_a = 0.05, "motion"_a = nb::none(), "readout"_a = 0.0);
  m.def("bundle_adjust", &py_bundle_adjust, "R"_a, "t"_a, "intr"_a, "pose_cam"_a, "pose_free"_a, "intr_free"_a,
        "X"_a, "point_free"_a, "obs_pose"_a, "obs_point"_a, "obs_uv"_a, "obs_sigma"_a, "center_prior"_a,
        "center_sigma"_a, "lever_arm"_a, "point_prior"_a, "point_sigma"_a, "obs_time"_a, "motion"_a, "motion_free"_a,
        "motion_prior"_a, "motion_sigma"_a, "max_iterations"_a = 50, "huber"_a = 2.0,
        "function_tolerance"_a = 1e-7, "parameter_tolerance"_a = 1e-9, "dense_max_dim"_a = 1500,
        "pcg_max_iterations"_a = 0, "pcg_tolerance"_a = 1e-6, "rig"_a = nb::none());
  m.def("bundle_covariance", &py_bundle_covariance, "R"_a, "t"_a, "intr"_a, "pose_cam"_a, "pose_free"_a,
        "intr_free"_a, "X"_a, "point_free"_a, "obs_pose"_a, "obs_point"_a, "obs_uv"_a, "obs_sigma"_a,
        "center_prior"_a, "center_sigma"_a, "lever_arm"_a, "point_prior"_a, "point_sigma"_a, "obs_time"_a, "motion"_a,
        "motion_free"_a, "motion_prior"_a, "motion_sigma"_a, "cols"_a,
        "huber"_a = 2.0, "dense_max_dim"_a = 1500, "pcg_max_iterations"_a = 1000, "pcg_tolerance"_a = 1e-10,
        "rig"_a = nb::none());
  m.def("ortho_accumulate", &ortho_accumulate_impl<uint8_t>, "dsm"_a, "x_left"_a, "y_top"_a, "res"_a, "brown"_a, "R"_a, "t"_a,
        "image"_a, "best"_a, "wsum"_a, "acc"_a, "edge_margin"_a = 0.02, "blend"_a = 0.05, "visibility"_a = true,
        "buffer_scale"_a = 1.0, "occlusion_tol"_a = 1.0, "motion"_a = nb::none(), "readout"_a = 0.0);
  m.def("ortho_accumulate_f32", &ortho_accumulate_impl<float>, "dsm"_a, "x_left"_a, "y_top"_a, "res"_a, "brown"_a, "R"_a, "t"_a,
        "image"_a, "best"_a, "wsum"_a, "acc"_a, "edge_margin"_a = 0.02, "blend"_a = 0.05, "visibility"_a = true,
        "buffer_scale"_a = 1.0, "occlusion_tol"_a = 1.0, "motion"_a = nb::none(), "readout"_a = 0.0);
  m.def("octree_levels", &py_octree_levels, "cells"_a, "max_depth"_a,
        "COPC octree level of each point (cells in claim order, finest grid of 128 * 2^max_depth).");
  m.def("census_sgm", &py_census_sgm, "left"_a, "right"_a, "dmin"_a, "nd"_a, "p1"_a, "p2"_a, "uniqueness"_a,
        "max_diff"_a);
  m.def("nearest_distances", &py_nearest_distances, "ref"_a, "query"_a, "cell"_a, "max_dist"_a);
  m.def("normals_at", &py_normals_at, "pts"_a, "core"_a, "radius"_a);
  m.def("cylinder_stats", &py_cylinder_stats, "pts"_a, "core"_a, "normal"_a, "radius"_a, "half_length"_a);
  m.def("segment_planes", &py_segment_planes, "xyz"_a, "radius"_a, "max_angle"_a, "max_dist"_a, "min_points"_a);
  m.def("voxel_features", &py_voxel_features, "keys"_a, "bits"_a, "cnt"_a, "s1"_a, "s2"_a, "sv"_a, "feat"_a,
        "normal"_a, "mv"_a);
  m.def("face_views", &py_face_views, "V"_a, "F"_a, "brown"_a, "R"_a, "t"_a, "width"_a, "height"_a, "score"_a,
        "uv"_a, "buffer_scale"_a = 1.0, "depth_tol"_a = 0.01, "edge_margin"_a = 0.01);
  nb::class_<topolux::VoxelFusion>(m, "VoxelFusion")
      .def(nb::init<double, double, double, double>(), "ox"_a, "oy"_a, "oz"_a, "cell"_a)
      .def("add_disparity", &py_fusion_add_disparity, "disp"_a, "rgb"_a, "vertical"_a, "intr"_a, "M"_a, "b"_a)
      .def("add_points", &py_fusion_add_points, "xyz"_a, "rgb"_a)
      .def("result", &py_fusion_result, "min_support"_a)
      .def_prop_ro("voxels", &topolux::VoxelFusion::voxels)
      .def_prop_ro("pairs", &topolux::VoxelFusion::pairs);
  nb::class_<topolux::MeshBvh>(m, "MeshBvh")
      .def("__init__", [](topolux::MeshBvh* self, CArray<const double, nb::shape<-1, 3>> V,
                          CArray<const int32_t, nb::shape<-1, 3>> F) {
             if (F.shape(0) >= (size_t(1) << 31)) throw std::invalid_argument("MeshBvh: too many faces");
             nb::gil_scoped_release release;
             new (self) topolux::MeshBvh(V.data(), V.shape(0), F.data(), F.shape(0));
           }, "V"_a, "F"_a)
      .def_prop_ro("n_faces", &topolux::MeshBvh::n_faces)
      .def_prop_ro("n_nodes", &topolux::MeshBvh::n_nodes)
      .def("intersect", &py_bvh_intersect, "origins"_a, "directions"_a, "tmin"_a, "tmax"_a)
      .def("faces_near", &py_bvh_faces_near, "point"_a, "radius"_a);
  m.def("render_mesh", &py_render_mesh, "V"_a, "F"_a, "uv"_a.none(), "page"_a.none(), "tex_data"_a, "tex_offset"_a,
        "tex_width"_a, "tex_height"_a, "face_rgb"_a.none(), "cam"_a, "R"_a, "f"_a, "cx"_a, "cy"_a, "near_z"_a,
        "background"_a, "rgb"_a, "depth"_a, "face"_a);
  m.def("contour_lines", &py_contour_lines, "grid"_a, "levels"_a);
  m.def("polygon_mask", &py_polygon_mask, "xy"_a, "ring_offsets"_a, "x_left"_a, "y_top"_a, "res"_a, "nrows"_a,
        "ncols"_a);
  m.def("points_in_polygon", &py_points_in_polygon, "points"_a, "xy"_a, "ring_offsets"_a);
  m.def("set_num_threads", &py_set_num_threads, "n"_a);
  m.def("has_openmp", &py_has_openmp);
}
