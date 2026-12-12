---
title: 'Topolux: an open-source, permissively licensed photogrammetry suite for drone surveys'
tags:
  - Python
  - C++
  - photogrammetry
  - structure from motion
  - bundle adjustment
  - orthomosaic
  - digital surface model
authors:
  - name: Cemali Altuntaş
    orcid: 0000-0000-0000-0000  # to fill in
    affiliation: 1
affiliations:
  - name: Yıldız Technical University, İstanbul, Türkiye  # to confirm
    index: 1
date: 12 December 2026
bibliography: paper.bib
---

# Summary

Topolux turns overlapping drone or aerial photographs into survey products:
a georeferenced point cloud, a digital surface model (DSM), a terrain model
(DTM), a true orthomosaic, a textured mesh and a quality report with the
accuracy at independent check points. It runs from the command line, from
Python or in a desktop window, on Linux, Windows and macOS.

Image matching and Structure from Motion are delegated to COLMAP
[@schoenberger2016sfm; @pan2024glomap], which runs as a separate program.
Everything a survey needs around it is part of Topolux: reading camera
positions from EXIF, RTK tags or trajectories, ground control point (GCP)
handling, a robust similarity transform into the target coordinate
reference system, a bundle adjustment with self-calibration and weighted
position and GCP constraints, raster products, a ground filter, true
orthorectification, meshing and texturing, and the accuracy report.

# Statement of need

Mapping with drones has become routine in surveying, agriculture,
construction and the geosciences, but most production work runs on
proprietary software. The open alternatives are either general
reconstruction tools without a survey workflow, or are released under
licences that restrict how they can be built into other products: COLMAP
[@schoenberger2016sfm] reconstructs scenes but has no notion of control
points, map projections or accuracy reports; OpenDroneMap [@odm] offers a
full pipeline under the AGPL; MicMac [@rupnik2017micmac] is a rigorous
photogrammetric toolbox with a steep learning curve.

Topolux fills the gap with a survey-oriented pipeline under the Apache 2.0
licence, so that universities, public agencies and companies can use,
extend and embed it without licence obligations on their own code. GPL
components are kept out of the core and may only run as separate processes.
The design targets three groups: surveyors who need defensible accuracy
figures, researchers who want to change one step of the pipeline and
measure the effect, and developers who want to build products on top of it.

# Design

The pipeline is a graph of stages (import, control, sfm, georef, adjust,
dense, dsm, dtm, mesh, ortho, report). Each stage declares the artifacts it
requires and provides; results are cached under a fingerprint of their
inputs, options and stage version, so changing the DSM resolution reruns
only the DSM and what depends on it. Stages, matching engines, meshing
engines and file readers are plugins found through Python entry points.

Python holds the orchestration. A step moves to compiled code when it takes
more than about a tenth of the run time and does not vectorise well; these
steps are written in C++17 with OpenMP and bound with nanobind [@nanobind]:

- bundle adjustment with a Levenberg–Marquardt solver on the reduced camera
  system, solved directly or with preconditioned conjugate gradients
  [@triggs2000ba; @agarwal2010bal], with the Brown distortion model
  [@brown1971] and a robust loss;
- DSM rasterisation and hole filling;
- the morphological operators of the SMRF ground filter [@pingel2013smrf];
- orthorectification with a depth-buffer visibility test against the DSM,
  which keeps building façades from smearing over the ground (true ortho);
- per-face visibility for texturing the mesh.

Each kernel has a NumPy twin, used as the reference in the tests and as the
fallback when no compiler is available. Rasters are processed in tiles held
on disk as memory-mapped grids and streamed into tiled GeoTIFF files, so
memory use is bounded by the tile size. The DSM mesh, or a screened Poisson
surface of the dense cloud [@kazhdan2013poisson], is textured by choosing a
view per face from visibility and projected area, smoothing the choice over
neighbouring faces, and packing the resulting charts into atlas pages, in
the spirit of @waechter2014texturing.

On four cores, the compiled kernels are 7 to 87 times faster than their
NumPy versions (rasterising 2 million points in 0.09 s, a radius-10 min/max
filter on a 2000 × 2000 grid in 8 ms). The bundle adjustment solves 1000
images with 80 000 points and 553 000 observations in 5.7 s.

# Validation

The test suite runs a synthetic survey with known truth through the whole
pipeline. For checks with the real COLMAP, `topolux sample` renders a drone
flight over a procedural scene (terrain, roads, buildings) with lens
distortion, consumer-grade GNSS positions in the EXIF (a constant offset of
1.2, −0.8 and 2.5 m plus noise), four GCPs and two check points, and keeps
the true camera centres and surface for comparison.

This sample exposed a known weakness of nadir-only blocks: the focal length
and the flying height are nearly interchangeable, so a vertical GNSS offset
bends the model even when GCPs are present [@james2014doming]. With the
camera positions as constraints (σ = 2 m horizontally, 3 m vertically), the
estimated focal length was 1.7 % too long and the check points were 9 cm
too high (2.1 ground sampling distances). Topolux therefore leaves
consumer-grade positions out of the adjustment when three or more GCPs are
measured, while RTK/PPK-grade positions are always used. In two runs with
this rule the focal length was within 0.3 % of the truth, the check points
were within 1 mm horizontally and 0.5–3.7 cm vertically, and the DSM
matched the true surface with a median offset under 4 mm and a normalised
median absolute deviation of 2.5–4.0 cm. The whole run of 25 images took
about 25 s on four CPU cores. The spread between the two runs comes from
COLMAP's matching and from having only two check points.

An evaluation on real surveys against Pix4D, Agisoft Metashape and
OpenDroneMap, with independently surveyed check points, is in preparation.

# Acknowledgements

Topolux builds on COLMAP, NumPy, pyproj, Pillow, pydantic, PySide6 and
nanobind.

# References
