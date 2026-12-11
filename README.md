<p align="center">
  <img src="docs/assets/topolux-icon.svg" alt="Topolux logo" width="120">
</p>

# Topolux

Topolux is an open-source photogrammetry suite for drone and aerial imagery.
It turns overlapping photos into georeferenced point clouds, digital surface
models (DSM), orthomosaics and quality reports.

**Status:** pre-alpha. The repository holds the project skeleton. No processing
code is ready yet.

## Planned pipeline

1. Image and metadata import (EXIF, camera positions from file)
2. Structure from Motion with COLMAP 4.x
3. Bundle adjustment with ground control points and camera position constraints
4. Georeferencing to a target coordinate reference system (PROJ)
5. Dense matching and point cloud generation
6. DSM and orthomosaic generation (GDAL)
7. Quality report (accuracy, coverage, residuals)

Direct georeferencing through GNSS solver plugins (PRIDE PPP-AR, then
pygnsslab) is planned for a later phase.

## Design

- Python is the main language for the workflow, CLI and Python API.
- C++ and CUDA handle compute-heavy steps. CUDA stays optional.
- Linux is the first supported platform.
- A command-line interface and a Python API come first. A GUI follows later.

## Repository layout

```
python/topolux/   Python package (io, sfm, georef, dense, raster, report, cli, gui, gnss)
cpp/              C++ and CUDA core (ba, ortho, dsm, bindings)
rust/             optional Rust crates
tests/            unit and end-to-end tests
benchmarks/       benchmark datasets, metric scripts, result tables
docs/             user and developer documentation
```

## License

Topolux is released under the Apache License 2.0. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).
