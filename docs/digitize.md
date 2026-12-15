# Vector digitizing

Topolux draws points, lines and polygons on the orthomosaic and the height
models, keeps them as layers with an attribute table, and writes them to
GeoPackage, Shapefile, GeoJSON or DXF for QGIS, ArcGIS and CAD programs.
Layers from other programs come in the same way. On multispectral projects
the polygons give index statistics per field and variable-rate application
maps.

Layers are kept with the project in `topolux_out/vectors/layers.json`, in
the project's coordinate system.

## Layers and attributes

Each layer holds one kind of shape (points, lines or polygons), a colour and
a list of fields. A field is text, a whole number or a decimal number;
values are checked against the type when they are typed in, and a decimal
comma is accepted. Every shape gets a number (`fid`) that stays with it.

Vertices can take their height from the DSM or the DTM. Such shapes are
saved in 3D: as 3D points and polylines in DXF and as Z geometries in
GeoPackage and Shapefile. With `--step` a line gets extra vertices at that
spacing first, so it follows the ground between the drawn vertices.

## On the map

**Digitize** on the map page opens the drawing panel.

- **+** makes a layer: a name, points, lines or polygons, and a colour.
- **Draw** adds shapes to the current layer. Click to place a point, or
  click the vertices of a line or polygon and double-click the last one.
  Backspace removes the last vertex and Esc starts the shape again.
- **Snap to vertices and edges** pulls a click onto a nearby vertex, or onto
  the nearest edge, of any layer, within 10 pixels.
- **Heights** takes the height of each vertex from the DSM or the DTM.
- Click a shape on the map, or its row in the table, to choose it.
  **Edit vertices** shows its vertices as handles: drag one to move it,
  click an edge to add one, right-click a vertex to remove it. Esc ends
  editing.
- Type values into the table; **Add** makes a new field.
- **Import…** reads a GeoPackage, GeoJSON, KML/KMZ, DXF or Shapefile, and
  **Export…** writes the current layer.

The measuring panel and the drawing panel take turns on the map; the drawn
layers stay visible while measuring.

## Command line

```
topolux vector new Parcels -g polygon --color "#3fa7ff" --field crop:text --field visits:integer -c survey
topolux vector add Parcels 452310,4541288 452390,4541288 452390,4541350 452310,4541350 --attr crop=wheat -c survey
topolux vector new Fence -g line -c survey
topolux vector add Fence 452300,4541250 452500,4541400 --height dtm --step 1 -c survey
topolux vector layers --features -c survey
topolux vector import fields.kml --name Fields -c survey
topolux vector export parcels.gpkg -c survey                 # every layer in one GeoPackage
topolux vector export fence.dxf --layers Fence -c survey
topolux vector delete Parcels 3 -c survey                    # shape 3; without numbers the whole layer
```

Coordinates are `x,y` or `x,y,z` in the project's coordinate system. When a
file is imported, coordinates in another system are converted; DXF layers
become separate Topolux layers, and a file with mixed shapes gives one layer
per kind of shape.

| Format | Writing |
| --- | --- |
| GeoPackage | one table per layer, with the field types |
| Shapefile | `.shp`, `.shx`, `.dbf`, `.prj` and `.cpg`; one file set per layer when there are several (`name_layer.shp`) |
| GeoJSON | one file per layer when there are several |
| DXF | one DXF layer per Topolux layer in its colour; points, polylines and closed polylines, in 3D when the shapes have heights |

## Statistics per polygon

```
topolux vector stats Parcels --index ndvi -c survey
topolux vector stats Parcels --index reflectance --band 4 --json nir.json -c survey
topolux vector stats Parcels --index dsm --save -c survey
```

For each polygon: the number of cells, the area of the polygon and the area
covered by data, mean, standard deviation, lowest, highest and median of the
raster inside. Holes in a polygon are left out, and so are cells without
data. `--index` takes an index map of a multispectral project (`ndvi`,
`ndre`, `gndvi` ...), `reflectance` with a band number, `temperature`, `dsm`,
`dtm` or any GeoTIFF. `--save` keeps the mean, lowest, highest and spread in
the attribute table as `ndvi_mean`, `ndvi_min` and so on. On the map,
**Compute** under **Statistics per polygon** does the same.

## Application maps

```
topolux vector rx Fields --index ndvi --cell 10 --zones 3 --rates 120,100,80 --out rx.shp -c survey
```

The fields are covered with square cells (`--cell` metres, aligned to the
south-west corner of each field). A cell is kept when its centre is inside
the field and at least half of it has data. The mean index of each cell
puts it in a zone: `--method quantile` (default) gives each zone the same
number of cells, `--method equal` splits the index range into equal parts.
Zone 1 has the lowest index. `--rates` gives the rate of each zone, lowest
index first, in the unit of the machine (kg/ha, l/ha ...); the command
prints the area, mean index, rate and total amount of each zone.

The map is written as Shapefile (most terminals and farm software read it),
GeoPackage, GeoJSON or DXF, with the fields `field`, `zone`, `index_mean`,
`rate` and `area_m2`. In DXF each zone is its own layer, coloured from red
(zone 1) to green. `--layer` also keeps the map with the project, where the
map page colours it by zone. On the map, **Make map** under **Application
map** makes it as a project layer, and **Export…** writes it for the
machine.

## Python

```python
from topolux import Project

p = Project("survey")
p.vectors().add_layer("Parcels", "Polygon", fields={"crop": "TEXT"})
p.add_vector("Parcels", [(452310, 4541288), (452390, 4541288), (452390, 4541350)], {"crop": "wheat"})
p.vectors().add_layer("Fence", "LineString")
p.add_vector("Fence", [(452300, 4541250), (452500, 4541400)], height="dtm", step=1.0)
p.import_vectors("fields.kml", name="Fields")
rows = p.vector_stats("Fields", "ndvi", save=True)
rx = p.prescription_map("Fields", "ndvi", cell=10, zones=3, rates=[120, 100, 80], out="rx.shp")
p.export_vectors("all.gpkg")
```

`p.vectors()` returns the layer store (`topolux.digitize.VectorStore`) with
methods to add, rename and delete layers, fields and shapes. The functions
in `topolux.digitize` (`zonal_stats`, `prescription`, `snap`, `drape`) work
on any GeoTIFF and shapes without a project.
