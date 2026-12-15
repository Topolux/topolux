# Documentation

- [Install](install.md): pip, prebuilt wheels, Docker and COLMAP.
- [Getting started](getting-started.md): the sample survey, your own flight, outputs.
- [Desktop interface](gui.md): the PySide6 window.
- [Configuration](configuration.md): every `topolux.toml` option.
- [Close range](closerange.md): buildings, rooms and objects with any camera, phone photos and videos, scale bars, full 3D mesh.
- [Dense matching speed](dense.md): presets, what makes PatchMatch faster, `topolux bench-dense`.
- [GNSS processing](gnss.md): camera positions from raw receiver data (PRIDE PPP-AR, RTKLIB).
- [Multispectral](multispectral.md): reflectance maps, calibration panels, NDVI and other indices.
- [Thermal](thermal.md): temperature maps from FLIR radiometric JPEGs and temperature TIFFs.
- [Photo check](check.md): blurred and badly exposed photos, copies, missing GPS, overlap and coverage before processing.
- [Quality report](report.md): overlap map, photo counts, reprojection errors, camera calibration with standard deviations, control point vectors, PDF.
- [Terrain products](terrain.md): contour lines, cut and fill volumes, the processing-area polygon.
- [Point classification](classification.md): ground, vegetation, buildings and noise in the dense cloud.
- [Gaussian splatting](splat.md): photorealistic 3D models with gsplat on a CUDA GPU.
- [Large projects in parts](distributed.md): split into submodels, run them in parallel or on several machines, merge.
- [Python API](python-api.md): projects, background jobs, progress events.
- [Plugins](plugins.md): new stages, engines and file readers.
- [Design](design.md): pipeline, caching, the compiled core and accuracy checks.
