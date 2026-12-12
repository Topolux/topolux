// Python bindings of the Topolux compiled core (module topolux._core).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../dsm/rasterize.hpp"
#include "../ortho/ortho.hpp"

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

static int64_t py_ortho_update(CArray<const float, nb::ndim<2>> dsm, double x_left, double y_top, double res,
                               CArray<const double, nb::shape<12>> brown, CArray<const double, nb::shape<3, 3>> R,
                               CArray<const double, nb::shape<3>> t, CArray<const uint8_t, nb::ndim<3>> image,
                               CArray<float, nb::ndim<2>> best, CArray<uint8_t, nb::ndim<3>> out,
                               double edge_margin) {
  const int64_t nrows = dsm.shape(0), ncols = dsm.shape(1);
  if (best.shape(0) != (size_t)nrows || best.shape(1) != (size_t)ncols || out.shape(0) != (size_t)nrows ||
      out.shape(1) != (size_t)ncols || out.shape(2) != image.shape(2))
    throw std::invalid_argument("ortho_update: best/out must match the DSM shape and image channels");
  topolux::OrthoGrid g{dsm.data(), nrows, ncols, x_left, y_top, res};
  topolux::OrthoImage im{image.data(), (int64_t)image.shape(0), (int64_t)image.shape(1), (int64_t)image.shape(2)};
  nb::gil_scoped_release release;
  return topolux::ortho_update(g, brown.data(), R.data(), t.data(), im, best.data(), out.data(), edge_margin);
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

NB_MODULE(_core, m) {
  m.doc() = "Topolux compiled core";
  m.def("rasterize", &py_rasterize, "xyz"_a, "x_left"_a, "y_top"_a, "res"_a, "nrows"_a, "ncols"_a,
        "reducer"_a = "max");
  m.def("fill_nodata", &py_fill_nodata, "grid"_a, "iterations"_a);
  m.def("ortho_update", &py_ortho_update, "dsm"_a, "x_left"_a, "y_top"_a, "res"_a, "brown"_a, "R"_a, "t"_a,
        "image"_a, "best"_a, "out"_a, "edge_margin"_a = 0.05);
  m.def("set_num_threads", &py_set_num_threads, "n"_a);
  m.def("has_openmp", &py_has_openmp);
}
