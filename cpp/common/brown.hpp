// Brown-Conrady (OpenCV rational) lens model shared by the kernels.
// Parameter vector: fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6.
#pragma once

namespace topolux {

struct Brown {
  double fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6;

  explicit Brown(const double* b)
      : fx(b[0]), fy(b[1]), cx(b[2]), cy(b[3]), k1(b[4]), k2(b[5]), p1(b[6]), p2(b[7]),
        k3(b[8]), k4(b[9]), k5(b[10]), k6(b[11]) {}

  // Normalized camera coordinates -> pixel coordinates (COLMAP convention).
  inline void project(double x, double y, double& u, double& v) const {
    const double r2 = x * x + y * y, r4 = r2 * r2, r6 = r4 * r2;
    const double radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6);
    const double xy = x * y;
    const double xd = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x);
    const double yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy;
    u = fx * xd + cx;
    v = fy * yd + cy;
  }
};

}  // namespace topolux
