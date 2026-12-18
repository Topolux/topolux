// Brown-Conrady (OpenCV rational) lens model shared by the kernels.
// Parameter vector: fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6.
#pragma once

#include <cmath>
#include <limits>

namespace topolux {

struct Brown {
  double fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6;

  explicit Brown(const double* b)
      : fx(b[0]), fy(b[1]), cx(b[2]), cy(b[3]), k1(b[4]), k2(b[5]), p1(b[6]), p2(b[7]),
        k3(b[8]), k4(b[9]), k5(b[10]), k6(b[11]), r2_max(monotonic_r2()) {}

  // Squared normalized radius up to which the radial model maps radius one to one. A polynomial
  // fitted inside the frame turns back beyond its first turning point, so points far outside the
  // field of view would land inside the image; project() gives NaN for them.
  double r2_max;

  inline double radial_of(double r2) const {
    const double r4 = r2 * r2, r6 = r4 * r2;
    return (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6);
  }

  double monotonic_r2() const {
    constexpr double kStep = 0.002, kMax = 20.0;
    double prev = 0.0;
    for (int i = 1; i * kStep <= kMax; ++i) {
      const double r = i * kStep, r2 = r * r;
      const double den = 1.0 + k4 * r2 + k5 * r2 * r2 + k6 * r2 * r2 * r2;
      const double f = r * radial_of(r2);
      if (!(den > 0) || !std::isfinite(f) || f <= prev) {
        const double r0 = (i - 1) * kStep;
        return r0 * r0;
      }
      prev = f;
    }
    return std::numeric_limits<double>::infinity();
  }

  // Normalized camera coordinates -> pixel coordinates (COLMAP convention).
  // Points beyond r2_max get NaN.
  inline void project(double x, double y, double& u, double& v) const {
    const double r2 = x * x + y * y;
    if (!(r2 <= r2_max)) {
      u = v = std::numeric_limits<double>::quiet_NaN();
      return;
    }
    const double radial = radial_of(r2);
    const double xy = x * y;
    const double xd = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x);
    const double yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy;
    u = fx * xd + cx;
    v = fy * yd + cy;
  }
};

}  // namespace topolux
