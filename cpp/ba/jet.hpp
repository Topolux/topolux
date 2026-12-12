// Forward-mode automatic differentiation with a fixed number of derivatives.
#pragma once

#include <cmath>

namespace topolux {

template <int N>
struct Jet {
  double a = 0.0;
  double v[N] = {};

  Jet() = default;
  explicit Jet(double value) : a(value) {}
  Jet(double value, int k) : a(value) { v[k] = 1.0; }

  Jet& operator+=(const Jet& o) {
    a += o.a;
    for (int i = 0; i < N; ++i) v[i] += o.v[i];
    return *this;
  }
  Jet& operator-=(const Jet& o) {
    a -= o.a;
    for (int i = 0; i < N; ++i) v[i] -= o.v[i];
    return *this;
  }
};

template <int N>
inline Jet<N> operator+(Jet<N> x, const Jet<N>& y) { return x += y; }
template <int N>
inline Jet<N> operator-(Jet<N> x, const Jet<N>& y) { return x -= y; }
template <int N>
inline Jet<N> operator-(const Jet<N>& x) {
  Jet<N> r;
  r.a = -x.a;
  for (int i = 0; i < N; ++i) r.v[i] = -x.v[i];
  return r;
}
template <int N>
inline Jet<N> operator*(const Jet<N>& x, const Jet<N>& y) {
  Jet<N> r;
  r.a = x.a * y.a;
  for (int i = 0; i < N; ++i) r.v[i] = x.a * y.v[i] + y.a * x.v[i];
  return r;
}
template <int N>
inline Jet<N> operator/(const Jet<N>& x, const Jet<N>& y) {
  Jet<N> r;
  const double inv = 1.0 / y.a;
  r.a = x.a * inv;
  for (int i = 0; i < N; ++i) r.v[i] = (x.v[i] - r.a * y.v[i]) * inv;
  return r;
}
template <int N>
inline Jet<N> operator+(Jet<N> x, double s) { x.a += s; return x; }
template <int N>
inline Jet<N> operator+(double s, Jet<N> x) { x.a += s; return x; }
template <int N>
inline Jet<N> operator-(Jet<N> x, double s) { x.a -= s; return x; }
template <int N>
inline Jet<N> operator-(double s, const Jet<N>& x) { return -x + s; }
template <int N>
inline Jet<N> operator*(Jet<N> x, double s) {
  x.a *= s;
  for (int i = 0; i < N; ++i) x.v[i] *= s;
  return x;
}
template <int N>
inline Jet<N> operator*(double s, Jet<N> x) { return x * s; }

inline double value_of(double x) { return x; }
template <int N>
inline double value_of(const Jet<N>& x) { return x.a; }

}  // namespace topolux
