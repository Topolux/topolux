# Quality report

Every run ends with a quality report in `topolux_out/report/`:

| File | Content |
|------|---------|
| `report.html` | The report, one self-contained page (pictures embedded). |
| `report.pdf` | The same report as an A4 PDF, for sending or printing (`[report] pdf`). |
| `report.json` | Every figure of the report for scripts. |
| `accuracy.csv` | Control and check point residuals with their RMSE. |
| `overlap.png`, `overlap.npy`, `overlap.json` | The overlap map as a picture, as counts per cell and its grid. |

In the desktop window the Results page has **Open full report** and
**Open PDF report**.

## What the report holds

**Summary.** Photos aligned, reprojection error, control and check point
RMSE, ground sample distance, area and processing time, and the warnings of
the run.

**Coordinate system.** The system of the products under the title, and a
table with its name, EPSG code, horizontal datum, ellipsoid, projection with
its central meridian, scale factor and false easting, axis units and the
heights: ellipsoidal (as GNSS measures them) unless a compound system with a
vertical datum is chosen, in which case the geoid transformation that PROJ
used is named. If PROJ could not find the geoid grid it leaves heights
ellipsoidal; the report warns about that. Below: the system of the photo
positions and of the control point file, and the system of each product.
When the photos lie outside the area where the chosen system is meant to be
used (a Transverse Mercator zone whose central meridian is far from the
block, for example TM33 for photos at 36° E), the report warns and names a
central meridian that fits. Nothing is changed; the products can be
transformed afterwards.

**Overlap map.** How many aligned photos see each spot of the surface, after
alignment (the photo check before processing gives an estimate from GPS).
Each photo is projected onto the DSM with the orthomosaic kernel, hidden
ground included, so a spot behind a building is not counted. Red is one
photo, orange two, yellow three or four, green five or more; grey is no
photo. Without a DSM the map counts the photos seeing the tie points of each
cell instead. The report gives the median and the share of the area with
five or more photos, and warns when less than half has that many.

**Photos.** For every photo: keypoints, verified matches with other photos
and the number of those photos (from the COLMAP database), and the 3D tie
points it measures. The weakest photos come first in the PDF.

**Rolling shutter.** The readout time used for each camera and why, the
photos corrected, the flight speed and where its prior came from, the fitted
speed and turn rate, and the image shift that the motion during the readout
caused. See [Rolling shutter](rolling-shutter.md).

**Reprojection errors.** A histogram of the tie point residuals in pixels
and, per camera, the mean residual vector in an 8 x 6 grid of the sensor.
A pattern across the sensor (vectors turning around the centre, growing
towards the corners) points to a lens model that does not fit; random
directions are what a good calibration leaves.

**Camera calibration.** Initial and adjusted focal length, principal point
and distortion, each with its standard deviation. The standard deviations
come from the inverse normal matrix of the bundle adjustment scaled by the a
posteriori variance factor sigma0, which is also given (about the tie point
measurement accuracy in pixels when the weights fit). Pairs of parameters
with a correlation above 0.9 are listed; a focal length strongly correlated
with another parameter is also a warning, because it means the block cannot
separate them (a flat nadir block with no height range, for example).
Radial terms k1, k2, k3 are naturally correlated with each other.

**Camera position and orientation uncertainty.** The standard deviation of
each camera centre (X, Y, Z in metres) and of its rotation (degrees), with
the mean and largest values. They are given when camera positions or
control points fix the datum; for a block in its own frame they would only
describe the distance from the first camera, so they are left out. Blocks
solved densely (up to `[adjust] dense_max_dim` parameters) report every
camera; larger blocks an even sample of 24, solved iteratively in parallel
(about 10 s for 900 photos on four cores). `[adjust] precision = false`
turns this off.

**Control points.** Residuals of each control and check point, the RMSE,
and a map with the horizontal residual of each point as an arrow (control
points red, check points green) and the vertical residual as a bar, enlarged
so that they can be seen, with a scale bar for both.

**Photo check, georeferencing and processing.** The pre-check summary, the
transform and its residuals, camera positions against the GNSS positions,
the dense cloud and surface figures, and the time of every step.

**Processing parameters.** The settings the run used, grouped as project,
camera positions (source, sigmas, lever arm, time offset, GNSS solver),
control points, matching and alignment (mapper, camera model, image size,
features, pair selection, pairs matched, GPU), georeferencing and bundle
adjustment (calibration refined, sigmas, robust loss, rolling shutter),
dense matching (method, preset, image size, pairs), DSM, DTM, orthomosaic,
contours and mesh. Values that were chosen automatically are shown as used.

**Software.** Versions of Topolux, COLMAP (program or pycolmap), PROJ,
pyproj, NumPy and the other main libraries, and Python.

## Settings

```toml
[report]
pdf = true             # also write report.pdf
overlap_cell_m = 0.0   # overlap map cell; 0 = about 200 cells across

[adjust]
precision = true       # standard deviations and correlations
```

The PDF is made with ReportLab, which is installed with Topolux.
