# C++ core

Compute-heavy kernels of Topolux, exposed to Python as `topolux._core`
through nanobind. Every kernel has a NumPy twin in
`python/topolux/accel/_numpy.py`; tests check that both agree, and
`topolux.accel` picks the compiled one when it is built.

- `common/` shared code (Brown-Conrady lens model)
- `ba/` bundle adjustment: Levenberg-Marquardt on the Schur complement of the
  camera parameters, forward-mode automatic differentiation (`jet.hpp`),
  dense Cholesky for small blocks and preconditioned conjugate gradients for
  large ones, Huber loss, camera position and point priors
- `dense/` voxel fusion of the disparity maps of many stereo pairs (SGM engine)
- `dsm/` point gridding, hole filling and min/max morphology for the ground
  filter
- `ortho/` true orthorectification of one image onto the DSM grid: depth
  buffer visibility test and soft seam blending
- `bindings/` the nanobind module

CMake options: `TOPOLUX_WITH_OPENMP` (on), `TOPOLUX_WITH_CUDA` (off).
`pip install .` builds the module with scikit-build-core.
