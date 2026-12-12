# Design

## Pipeline

Stages declare the artifacts they require and provide; the pipeline sorts
them and runs what a target needs. Each stage's result is cached under a
fingerprint of its inputs, its configuration sections and its version, so a
changed option reruns only the stages that depend on it.

## Language split

Python holds the pipeline, I/O and orchestration. A step goes to compiled
code when it takes more than about a tenth of the run time and cannot be
vectorised well in NumPy: bundle adjustment, DSM rasterising and hole
filling, the ground filter's morphology, orthorectification with its
visibility test, and mesh visibility. These are in `cpp/` (C++17, OpenMP,
nanobind bindings). Each kernel has a NumPy twin in
`topolux/accel/_numpy.py` that is the reference in the tests and the
fallback when the compiled core is missing (`TOPOLUX_NATIVE=0`).

COLMAP runs as a separate program through its command line. The wrapper
reads the options each COLMAP version offers, so one code path serves
COLMAP 3.9 to 4.x.

## Accuracy checks

The bundle adjustment reports residuals of camera positions, ground control
points and independent check points; check points never enter the
adjustment. The tests run a synthetic survey with known truth end to end,
and `topolux sample` makes a rendered survey with true camera centres and
surface for checking a real COLMAP run.

## Large areas

Rasters are made tile by tile and kept on disk as memory-mapped grids, then
streamed into tiled GeoTIFFs, so memory stays bounded by the tile size. The
tiled result equals the one-pass result.
