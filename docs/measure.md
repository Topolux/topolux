# Measuring

Topolux measures on the surface model (DSM) and the terrain model (DTM):
coordinates, distances, areas, height profiles, cross-sections and volumes.
The same tools are in the command line, the Python API and the map of the
desktop window, and every measurement can be kept with the project and
exported for QGIS, ArcGIS or a CAD program.

All coordinates are in the project's coordinate system. Heights between
cell centres are interpolated bilinearly; cells without data are left out of
the interpolation, and a spot with no data around it has no height.

## Tools

| Tool | Input | Results |
| --- | --- | --- |
| `point` | one point | X, Y and the DSM and DTM heights there |
| `distance` | a line | horizontal length, 3D length and height difference between the ends, slope, length along the surface |
| `area` | a polygon | horizontal area and perimeter, surface area (the slope of every cell counted), lowest, highest and mean height; 3D area when the corners have heights |
| `profile` | a line | DSM and DTM heights along the line, lowest and highest point, total climb and descent |
| `sections` | an axis | cross-sections at a fixed interval, the area between DSM and DTM in each and the volume between them |
| `volume` | a polygon | cut, fill and net volume with an uncertainty, as in `topolux volume` ([terrain products](terrain.md#volumes)) |

The 3D length uses the heights of the line's own vertices when they have
them, otherwise the heights of the surface at the vertices. The length along
the surface follows every bump between the vertices, sampled at the cell
size (`--step` sets another), and the part of the line over cells without
data is reported on its own. The surface area is the horizontal area times
the mean of `sqrt(1 + gx² + gy²)` over the cells inside the polygon, where
`gx` and `gy` are the slopes of the model.

## Command line

Coordinates are `x,y` or `x,y,z`:

```
topolux measure point 452310.2,4541288.7 -c survey
topolux measure distance 452310,4541288 452390,4541310 -c survey
topolux measure area 452310,4541288 452390,4541288 452390,4541350 452310,4541350 -c survey --save
topolux measure profile 452300,4541250 452500,4541400 --csv profile.csv -c survey
topolux measure sections 452300,4541250 452500,4541400 --interval 20 --width 40 --dxf road.dxf -c survey
topolux measure volume --file piles.gpkg --base surface --base-surface dtm -c survey
```

```
Distance 1
  horizontal length             106.301 m
  segments                            1
  3D length                     106.302 m
  start height                   52.397 m
  end height                     52.065 m
  height difference              -0.332 m
  slope                          -0.312 %
  along the surface             107.116 m
  without data                    0.000 m
```

(on a synthetic wavy surface).

`--file` takes the shapes from a GeoPackage, GeoJSON, KML/KMZ or DXF file
instead (every line or polygon in it is measured; files with a coordinate
system are converted to the project's). `--surface dtm` measures a distance,
area or volume on the terrain model. `--save` keeps the measurement with the
project, `--name` names it and `--json` also writes the results to a file.

Saved measurements:

```
topolux measure list -c survey
topolux measure export measurements.gpkg -c survey          # or .csv, .geojson, .dxf
topolux measure export two.csv --ids 1,3 -c survey
topolux measure delete 2 -c survey
```

They are kept in `topolux_out/measure/measurements.json`.

## Exports

- **GeoPackage:** three layers, `measure_points`, `measure_lines` and
  `measure_polygons`, with the name, kind and the figures of each
  measurement as fields, in the project's coordinate system. A layer has
  heights when every shape in it has them.
- **CSV:** one row per measurement with its figures and the shape as WKT.
- **GeoJSON** and **DXF** (layers `MEASURE_POINT`, `MEASURE_DISTANCE`, ...).

## Profiles and cross-sections

A profile samples both models every `--step` metres (the cell size by
default) and at every vertex of the line. `--csv` writes the chainage, X, Y
and the heights of each sample.

Cross-sections stand at right angles to the axis every `--interval` metres
from its start, always including its end, and reach `--width / 2` to each
side. Offsets are negative to the left of the axis. When both models exist,
each section gives the area between them (DSM above DTM), and the volume
between them along the axis comes from the average of neighbouring section
areas. `--dxf road.dxf` writes

- `road.dxf`: the axis (`AXIS`), the station lines with their chainage
  (`STATION`) and the sections as 3D polylines at their real place
  (`SECTION_DSM`, `SECTION_DTM`);
- `road_sheet.dxf`: the sections drawn flat one under the other, with
  offset and height, a frame and the station label, ready to print
  (`--exaggeration` stretches the heights; `--no-sheet` leaves it out).

`--csv` writes every sample of every section.

## Desktop window

On the **Map** page, **Measure** opens the measuring panel. Choose a tool and
click on the map: each click adds a corner, double-click or Enter finishes,
Backspace removes the last corner and Esc starts again. Right-drag moves the
map while a tool is on. The result shows in the panel and is saved with the
project; profiles and sections show a chart (move the mouse over it to read
the heights), and the arrows step through the sections. **Save CSV** and
**Save DXF** write the files described above, and **Export…** writes every
saved measurement to a GeoPackage, CSV, GeoJSON or DXF file. Saved
measurements are drawn on the map; the chosen one is highlighted, and for
sections the station lines are drawn too.

The volume tool takes the base of the [volume command](terrain.md#volumes):
through the polygon corners, the lowest or mean corner height, a fixed
height or the terrain model.

In the **3D** view, **Measure distance** picks points on the cloud with
clicks and shows the 3D length, horizontal length and height difference;
**Save measurement** keeps it with the project's measurements.

## Python

```python
import topolux

p = topolux.Project("survey")
m = p.measure("distance", [(452310, 4541288), (452390, 4541310)])
print(m.result["length_3d_m"], m.result["dz_m"])

prof = p.measure("profile", [(452300, 4541250), (452500, 4541400)], step=0.5)
chain, dsm, dtm = prof.details["chainage"], prof.details["z"]["DSM"], prof.details["z"]["DTM"]

sec = p.measure("sections", axis, interval=20, width=40, save=True, name="Road")
from topolux.measure import write_sections_dxf
write_sections_dxf("road.dxf", sec.details)

for m in p.measurements():
    print(m.id, m.name, m.result)
p.export_measurements("measurements.gpkg")
```

`topolux.measure` also works without a project, on any height model:
`compute(kind, coords, {"DSM": HeightSurface.from_geotiff("dsm.tif")})`.
