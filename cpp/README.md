# C++ core

Compute-heavy kernels of Topolux, exposed to Python as `topolux._core`
through nanobind. Every kernel has a NumPy twin in
`python/topolux/accel/_numpy.py`; tests check that both agree, and
`topolux.accel` picks the compiled one when it is built.

- `common/` shared code (Brown-Conrady lens model)
- `dsm/` point gridding and hole filling
- `ortho/` orthorectification of one image onto the DSM grid
- `bindings/` the nanobind module
- `ba/` bundle adjustment (phase 2)

CMake options: `TOPOLUX_WITH_OPENMP` (on), `TOPOLUX_WITH_CUDA` (off).
`pip install .` builds the module with scikit-build-core.
