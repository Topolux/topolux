# Comparing point clouds

`topolux compare` measures how far a point cloud lies from a reference cloud:
to check a photogrammetric cloud against a laser scan, or to find what changed
between two surveys of the same place (an excavation, a slope, a stockpile,
a facade).

```
topolux compare scan.laz -c survey                     # the project's dense cloud against a scan
topolux compare 2025.las --cloud 2026.las --method m3c2 --max-distance 2
```

Clouds can be PLY, LAS (1.0 to 1.4) or LAZ. A PLY written by Topolux keeps its
coordinates relative to an `offset` comment, which is added back; LAS and LAZ
hold true coordinates. Both clouds must be in the same coordinate system:
Topolux stops when the PLY comments name two different systems, or when the
clouds do not overlap.

## Methods

| Method | What it measures | Use it for |
| --- | --- | --- |
| `c2c` (default) | Distance from every point of the cloud to the nearest point of the reference. Always positive. | A quick check of coverage and fit; finding missing or extra parts. |
| `m3c2` | Signed distance along the local surface normal between the two clouds, averaged in a cylinder at core points, with a 95 % level of detection. | Change detection and accuracy figures that do not depend on point spacing or noise. |

C2C distances grow with the spacing of the reference and with noise, so a
sparse reference makes a perfect cloud look a few centimetres off. M3C2
(Lague, Brodu and Leroux, 2013) avoids this: around each core point (a
thinned selection of the reference) it fits a normal to the reference points
within the **normal radius**, takes the points of both clouds inside a
cylinder of the **cylinder radius** along that normal, and compares their mean
positions. The result is positive where the cloud lies on the side the normal
points to: above the ground, in front of a wall seen from outside. The level of
detection is

    LoD95 = 1.96 * sqrt(s1² / n1 + s2² / n2) + registration error

from the spread (s) and number (n) of the points in each cylinder; a distance
smaller than it is reported as not significant.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--cloud` | the project's dense cloud | Cloud to compare. |
| `--method` | `c2c` | `c2c` or `m3c2`. |
| `--max-distance` | 5 m | C2C: points farther from the reference get no value. M3C2: half length of the cylinder. |
| `--normal-radius` | 4 x reference spacing | M3C2 scale of the normal fit. Larger is smoother on rough ground. |
| `--cylinder-radius` | 2 x reference spacing | M3C2 radius of the averaging cylinder. |
| `--core-spacing` | the cylinder radius | M3C2 distance between core points. |
| `--registration-error` | 0 | M3C2: metres added to the level of detection, for example the RMS of the control points. |
| `--out` | `<cloud>_vs_<reference>/` | Output folder. |

The reference spacing is measured in a patch of the reference read at full
density.

## Outputs

- `c2c.ply` or `m3c2.ply`: the points (C2C) or core points (M3C2) with the
  distance as a scalar property and as a colour ramp (white to red for C2C,
  blue through white to red for M3C2, at the 5th and 95th percentiles). M3C2
  adds `lod95`, `significant`, the number of points of each cloud in the
  cylinder and the normal. Opens in the 3D view and in CloudCompare.
- `summary.json`: count, points without a value, mean, standard deviation,
  RMS, minimum, maximum, percentiles (5, 25, 50, 75, 95), a histogram and the
  settings used. M3C2 adds the share of significant core points.

## Memory

Neither cloud is loaded at once. Both are sorted into tiles on the ground plan
and each tile is compared with the reference points around it, so a cloud of
any size runs within the [memory budget](memory.md). Tiles are sized so that a
tile and its neighbours fit half of the budget; the result is the same at any
budget. Percentiles and the histogram come from an even selection of up to two
million values; mean, standard deviation and RMS use every value.

## Python

```python
from topolux.measure.compare import CompareSettings, compare

summary = compare("dense/cloud.ply", "scan.laz", "check_vs_scan",
                  CompareSettings(method="m3c2", max_distance=1.0, registration_error=0.02))
print(summary["median"], summary["significant_share"])
```
