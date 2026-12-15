// Rolling shutter projection shared by the kernels that map world points
// into images. The pose (R, t) holds the middle of the readout; a point seen
// on row v was exposed at s = readout * (v / height - 0.5) seconds, when the
// camera had moved: x = (I + s [omega]x) (R X + t - s d), with the angular
// velocity omega and the velocity d in the camera frame (motion = omega, d).
// The row of a point is found by fixed-point iteration, as in the Python
// twin topolux.core.rolling_shutter.project.
#pragma once
#include <cmath>

#include "brown.hpp"

namespace topolux {

struct RollingShutter {
  double motion[6] = {0, 0, 0, 0, 0, 0};
  double readout = 0.0;  // s; 0 = global shutter
  double height = 0.0;   // image rows
  bool on() const {
    if (!(readout > 0 && height > 0)) return false;
    for (double m : motion)
      if (m != 0) return true;
    return false;
  }
};

constexpr int kRollingIterations = 3;

// Camera coordinates of a world point and its pixel (COLMAP convention).
// Returns false behind the camera.
inline bool project_world(const Brown& cam, const double* R, const double* t, const RollingShutter& rs, double X,
                          double Y, double Z, double& u, double& v, double& depth) {
  const double x0 = R[0] * X + R[1] * Y + R[2] * Z + t[0];
  const double y0 = R[3] * X + R[4] * Y + R[5] * Z + t[1];
  const double z0 = R[6] * X + R[7] * Y + R[8] * Z + t[2];
  if (!rs.on()) {
    if (z0 <= 0) return false;
    cam.project(x0 / z0, y0 / z0, u, v);
    depth = z0;
    return true;
  }
  const double* m = rs.motion;
  double s = 0.0;
  for (int it = 0; it <= kRollingIterations; ++it) {
    const double a = x0 - s * m[3], b = y0 - s * m[4], c = z0 - s * m[5];
    const double wx = s * m[0], wy = s * m[1], wz = s * m[2];
    const double xc = a + (wy * c - wz * b), yc = b + (wz * a - wx * c), zc = c + (wx * b - wy * a);
    if (zc <= 0) return false;
    cam.project(xc / zc, yc / zc, u, v);
    depth = zc;
    if (it < kRollingIterations) s = rs.readout * ((std::isfinite(v) ? v : 0.5 * rs.height) / rs.height - 0.5);
  }
  return true;
}

}  // namespace topolux
