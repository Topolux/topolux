// Bundle adjustment with self-calibration, camera position priors and
// control point priors. Levenberg-Marquardt on the reduced camera system
// (Schur complement over the 3D points), solved densely for small problems
// and with block-Jacobi preconditioned conjugate gradients otherwise.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace topolux {

// Optimizable intrinsics: fx, fy, cx, cy, k1, k2, p1, p2, k3.
// k4..k6 of the 12-element Brown vector are kept constant.
constexpr int kPoseDim = 6;
constexpr int kIntrDim = 9;

struct BaProblem {
  int64_t n_poses = 0, n_cams = 0, n_points = 0, n_obs = 0;
  // mutable parameters (updated in place)
  double* R = nullptr;      // n_poses * 9, world -> camera rotation, row-major
  double* t = nullptr;      // n_poses * 3
  double* intr = nullptr;   // n_cams * 12, Brown vector
  double* X = nullptr;      // n_points * 3
  // structure
  const int32_t* pose_cam = nullptr;   // n_poses, camera of each pose
  const uint8_t* pose_free = nullptr;  // n_poses * 6 (rotation 3, translation 3); 1 = free
  const uint8_t* intr_free = nullptr;  // n_cams * 9; 1 = free
  const uint8_t* point_free = nullptr; // n_points; 1 = free
  const int32_t* obs_pose = nullptr;   // n_obs
  const int32_t* obs_point = nullptr;  // n_obs
  const double* obs_uv = nullptr;      // n_obs * 2, pixels
  const double* obs_sigma = nullptr;   // n_obs, pixels
  // priors; a NaN sigma switches the prior off for that axis
  const double* center_prior = nullptr;   // n_poses * 3 (may be null)
  const double* center_sigma = nullptr;   // n_poses * 3
  const double* lever_arm = nullptr;      // n_poses * 3, antenna offset in the camera frame: A = C + R^T L
  const double* point_prior = nullptr;    // n_points * 3 (may be null)
  const double* point_sigma = nullptr;    // n_points * 3
  // Rolling shutter: time of each observation's image row relative to the
  // pose (s), and per pose the motion during the readout, angular velocity
  // (rad/s) and velocity (m/s) in the camera frame:
  // x = (I + s [omega]x) (R X + t - s v). With any motion_free set the pose
  // block of the reduced system has 12 parameters (pose, then motion).
  const double* obs_time = nullptr;       // n_obs (may be null)
  double* motion = nullptr;               // n_poses * 6 (may be null)
  const uint8_t* motion_free = nullptr;   // n_poses * 6 (may be null)
  const double* motion_prior = nullptr;   // n_poses * 6
  const double* motion_sigma = nullptr;   // n_poses * 6
  // Camera rigs: a pose is then a rig frame (the pose of its reference
  // camera), and an observation by another sensor s of the rig sees
  // x = R_s (R X + t) + t_s. The sensor constants R_s, t_s are shared by all
  // frames and, where sensor_free is set, solved as unknowns: 6 per sensor
  // after the intrinsics in the reduced vector (rotation increment on the
  // left, then translation). A prior ties them to sensor_prior_R/_t with
  // sensor_sigma (rotation in rad, translation in m; NaN = no prior).
  int64_t n_sensors = 0;
  const int32_t* obs_sensor = nullptr;      // n_obs, -1 = the pose's own camera
  double* sensor_R = nullptr;               // n_sensors * 9
  double* sensor_t = nullptr;               // n_sensors * 3
  const int32_t* sensor_cam = nullptr;      // n_sensors, camera (intrinsics) of each sensor
  const uint8_t* sensor_free = nullptr;     // n_sensors * 6
  const double* sensor_prior_R = nullptr;   // n_sensors * 9
  const double* sensor_prior_t = nullptr;   // n_sensors * 3
  const double* sensor_sigma = nullptr;     // n_sensors * 6
};

struct BaOptions {
  int max_iterations = 50;
  double huber = 2.0;               // in units of obs_sigma; <= 0 disables the robust loss
  double function_tolerance = 1e-7; // relative cost decrease
  double parameter_tolerance = 1e-9;
  double gradient_tolerance = 1e-12;
  double initial_lambda = 1e-4;
  int dense_max_dim = 1500;         // reduced system size solved with dense Cholesky
  // conjugate gradient steps per linear solve; <= 0 picks the size of the reduced system,
  // at least 500 and at most 10000. A step cut short of the global modes (focal length
  // against flying height, the tilt of the whole block) makes the solver crawl and stop early.
  int pcg_max_iterations = 0;
  double pcg_tolerance = 1e-6;
  bool verbose = false;
};

struct BaIteration {
  int iteration;
  double cost;
  double lambda;
  double step_norm;
  int linear_iterations;
  bool accepted;
};

struct BaSummary {
  double initial_cost = 0, final_cost = 0;
  int iterations = 0;
  int accepted = 0;
  int64_t reduced_dim = 0;
  int64_t linear_iterations = 0;
  int pcg_limit = 0;                 // conjugate gradient steps allowed per linear solve
  int linear_solves_at_limit = 0;    // linear solves that stopped at that limit before converging
  int64_t skipped_observations = 0;  // behind the camera at the final state
  std::string solver;
  std::string termination;
  double seconds = 0;
  std::vector<BaIteration> trace;
};

BaSummary bundle_adjust(BaProblem& p, const BaOptions& opt);

// Columns of the inverse of the reduced camera system (Gauss-Newton normal
// matrix with the points eliminated, no damping) at the current parameters.
// Scaled by the variance factor they are the covariance of the pose and
// intrinsic parameters. ``cols`` are indices into the reduced vector
// (6 per pose, 12 when motion is free, then 9 per camera, then 6 per rig
// sensor when any sensor is free). Dimensions that
// are fixed or unobserved have free = 0 and carry no meaning.
struct BaCovariance {
  std::vector<double> columns;  // cols.size() * reduced_dim, one column after another
  std::vector<uint8_t> free;    // reduced_dim
  double cost = 0;              // robust cost at the current parameters
  int64_t valid_obs = 0;        // observations in front of the camera
  int64_t linear_iterations = 0;
  std::string solver;
  bool ok = true;
};

BaCovariance bundle_covariance(BaProblem& p, const BaOptions& opt, const std::vector<int64_t>& cols);

// Reprojection errors (pixels, unweighted) at the current parameters; NaN
// for observations behind the camera.
void reprojection_errors(const BaProblem& p, double* out);

}  // namespace topolux
