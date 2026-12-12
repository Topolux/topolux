# Changelog

## 1.0.0

Desktop interface, mesh and packages.

- Desktop interface (PySide6): settings generated from the configuration
  with their help text, live progress per stage, stop, log, outputs,
  previews and the project file. `topolux gui`, `topolux-gui`.
- Background jobs in the Python API: `Project.start()` with progress events,
  cancel at the next progress point, and an event log in `events.jsonl`.
  `Project.save()` writes the configuration back.
- `mesh` stage: 2.5D mesh of the DSM or a Poisson surface of the dense cloud
  (COLMAP), with a texture atlas from the original images; OBJ/MTL/JPEG and
  PLY. Face visibility runs in the compiled core.
- `topolux sample`: a rendered drone survey with EXIF GPS, control targets
  and ground truth, to try the software and check a COLMAP run.
- Wheels for Linux, Windows and macOS (cibuildwheel), and a Docker image on
  the COLMAP base image.
- Automatic GPU use needs both a CUDA build of COLMAP and an NVIDIA GPU, so
  a CUDA build on a machine without a GPU runs on the CPU.
- Documentation: install, getting started, desktop interface, Python API,
  plugins and design.

## 0.2 (phase 2)

- Own bundle adjustment in C++ with self-calibration, camera position (GNSS
  and RTK) and GCP constraints, robust loss and outlier rounds; check points
  stay independent.
- True orthomosaic with a depth-buffer visibility test and blended seams.
- DTM with the SMRF ground filter and a ground-classified LAS.
- Tiled raster processing with memory-mapped grids.

## 0.1 (phase 1)

- Image import with EXIF and DJI XMP, position files and trajectories.
- COLMAP SfM, robust georeferencing with GCPs, dense cloud, DSM,
  orthomosaic, HTML report, CLI and Python API.
