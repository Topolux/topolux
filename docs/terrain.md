# Terrain products: contour lines, volumes and the processing area

## Contour lines

The `contours` stage traces contour lines on the terrain model (DTM), or on
the DSM when there is no DTM or `[contours] source = "dsm"`. It writes

- `contours/contours.gpkg`: a GeoPackage layer of 3D lines with the fields
  `elevation` and `type` (`major` or `minor`), in the project's coordinate
  system. QGIS, ArcGIS and AutoCAD Map open it directly.
- `contours/contours.dxf`: the same lines as polylines at their height, on
  the layers `CONTOUR_MAJOR` and `CONTOUR_MINOR`, for CAD programs.
- `contours/contours_preview.png`: the lines drawn on the model.

Heights are multiples of the interval in the project's vertical datum, so a
1 m interval gives lines at 47, 48, 49 m and not at 47.3, 48.3, 49.3 m. With
`interval = 0` Topolux takes the smallest of 0.5, 1, 2, 5, 10, 20, ... m that
gives at most 40 lines over the height range of the area. Every fifth line
is a major line (`major_every`).

The lines are traced on block means of the model with cells as large as the
interval (or the DSM cell, when that is larger; `resolution` sets the size
by hand). A DSM at a few centimetres follows every stone and leaf, and
contours on it would be ragged; the block means keep the shape of the ground
without that noise. Between cell centres the lines are placed by linear
interpolation, so they lie exactly on the surface they were traced on. `smooth` rounds the corners further, at the cost of
moving the lines slightly off that surface, so it is off by default.

Each line keeps higher ground on its right, seen from above.

## Volumes

`topolux volume` measures the material inside polygons, for example
stockpiles, pits or earthworks, drawn in QGIS, Google Earth, a CAD program
or any GIS:

```
topolux volume piles.gpkg -c survey
```

```
stok1: base triangulated
  area           2758.96 m2
  cut            1312.58 m3
  fill            267.84 m3
  net            1044.74 m3  (+/- 114.38 m3)
```

(on the sample survey of `topolux sample`).

The polygon file can be a GeoPackage, GeoJSON, KML/KMZ or DXF. GeoPackage
and GeoJSON files carry their coordinate system and KML is always WGS84, so
they are converted to the project's system; a DXF file has no coordinate
system and is taken to be in the project's. Every polygon in the file is
measured on its own, and holes in a polygon are left out. A corner beyond
the edge of the model takes the height at the edge.

The measured surface is the DSM by default (`--surface dtm` or a GeoTIFF for
another). The base under it is one of

| `--base` | Base | Use |
|----------|------|-----|
| `triangulated` (default) | A surface through the polygon's corners, with their heights taken from the measured surface | A stockpile or a mound on uneven ground: draw the polygon around its foot. |
| `lowest` | A level plane at the lowest height along the boundary | A pile in a hollow. |
| `mean` | A level plane at the mean height along the boundary | |
| `fixed` | A level plane at `--base-z` | A design level, e.g. the floor of an excavation. |
| `surface` | A second height model, `--base-surface dtm` or a GeoTIFF | The change between two dates: pass the DSM of the earlier flight. |

`--polygon-z` takes the base heights from the polygon file instead of the
surface, for example corners measured with GNSS.

Cut is the material above the base, fill the space below it, and net is
cut minus fill. Cells without data inside the polygon are filled from their
neighbours and reported as `no data`. The `+/-` figure is the height accuracy
of the surface times the area: one ground sampling distance by default
(`--sigma` sets it), times the square root of 2 for two surfaces. It bounds
a height error common to the whole area, which is what makes volumes wrong;
random noise of single cells cancels out over the area.

`--out volumes.json` also writes the figures to a file. From Python:

```python
import topolux

for row in topolux.Project("survey").volume("piles.gpkg", base="lowest"):
    print(row["polygon"], row["net_m3"])
```

In the desktop window the **Volume** card on the Results page does the same.

## Processing area

```toml
[project]
boundary = "site.gpkg"
```

cuts the dense cloud, DSM, DTM, orthomosaic, mesh and contour lines to the
polygons of the file (the same formats as above; holes are left out). The
photos are still aligned together, so images outside the area keep helping
the alignment. Drawing or changing the area reruns the steps from the dense
cloud on, not the alignment.

### Without a processing area

Oblique and ground photos also see the horizon and land far away, and dense
matching can leave scattered points kilometres from the survey. A grid over
all of them would be mostly empty. So when no area is drawn, the DSM (and the
DTM and orthomosaic on its grid) covers the area around the photo positions:
the outline of the camera positions, widened by 1.5 times the median camera
height above the ground, by a quarter of the block's size, and at least as
far as most tie points lie from the nearest camera. Inside that outline the
box is cut further to where the points are dense, so a few scattered points
at the edges do not stretch it.

```toml
[dsm]
area = "points"   # cover every point instead (the outermost 0.1 % left out)
```

When the area is still too large for the chosen resolution, the DSM is made
at the next coarser resolution that fits (1, 2, 2.5 or 5 times a power of
ten) and a warning is logged; it does not stop. The quality report lists the
area used, how far it was widened, the share of points left outside it and,
if it was coarsened, the resolution that was asked for.
