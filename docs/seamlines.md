# Seamline editing

Every cell of the orthomosaic is coloured from the photo that sees it best:
the one whose view of the cell is nearest to the photo centre, and, with the
true orthomosaic on, that is not hidden behind something by the surface
model. Where the best photo changes from one cell to the next there is a
seamline. Seams are blended (`[ortho] blend`), so they rarely show, but a
seam can still cut through a roof, a moving car can show half, or a
shadow or a reflection can be in the best photo and not in its neighbour.
Seamline editing lets you see the seams and give any area to another photo.

## The source map

The orthomosaic step writes two files beside `ortho/orthomosaic.tif`:

- `ortho/ortho_sources.tif`: a single-band GeoTIFF (16-bit, 32-bit for more
  than 65 534 photos) on the same grid as the orthomosaic, holding for each
  cell the number of the photo it comes from, 0 where no photo covers it;
- `ortho/ortho_sources.json`: the photo names in that order (number 1 is the
  first name).

The borders between numbers are the seamlines. The source map can be opened
in any GIS; the report and the outputs list show it as *Photo of each
orthomosaic cell*.

## Source edits

A source edit is a polygon and a photo: inside the polygon only that photo
colours the orthomosaic, with hard edges at the polygon border. Where the
chosen photo does not see a cell (out of its frame, or hidden behind a
building) the usual choice stays, so an edit never leaves a hole. Where
edits overlap, the later one wins.

The edits are kept in the project, in `ortho_edits.geojson` beside
`topolux.toml` (`[ortho] edits`; an empty value turns them off). It is an
ordinary GeoJSON polygon layer in the project's coordinate system with a
`photo` attribute, so it can also be drawn or checked in a GIS. Every later
run of the project keeps the edits.

When only the edits change, the next run rebuilds only the orthomosaic
tiles that the changed edits touch (a removed edit counts too) and copies
the others from the last result, so a change on a large orthomosaic takes
seconds instead of a full rebuild. The result is the same as a full
rebuild. A change to anything else the orthomosaic depends on (the model,
the surface model, the photos or another `[ortho]` setting) rebuilds it
all, with the edits.

## In the desktop interface

On the **Map** page, **Seamlines** opens the seamline panel and shows the
orthomosaic:

- **Show seamlines** draws the seams over the map; **Colour each photo's
  area** tints the area of each photo. The photo under the cursor is named
  in the panel.
- **Draw area**: click the corners of the area, double-click the last one.
  The panel lists the photos that see the middle of the area, nearest to
  their centre first, with the photo used now marked; the first other photo
  is selected. **Use this photo** keeps the edit.
- **Edited areas** lists the edits in order and draws them on the map;
  **Remove** takes the selected one out.
- **Update orthomosaic** runs the project up to the orthomosaic, rebuilding
  only the changed tiles. The panel says when the orthomosaic is up to date
  with the edits.

## Command line

```bash
topolux seams photos 452118.4 4280215.9 -c survey   # photos that see a point, best first
topolux seams add IMG_0042.JPG --polygon 452110,4280200 452130,4280200 452130,4280225 -c survey
topolux seams add IMG_0042.JPG --file roof.geojson -c survey   # every polygon of a file
topolux seams list -c survey
topolux seams remove 2 -c survey
topolux seams clear -c survey
topolux seams apply -c survey   # update the orthomosaic
```

Coordinates are x,y in the project's coordinate system; `--file` takes a
GeoJSON, GeoPackage, DXF, KML or shapefile in any coordinate system it
names.

## Python

```python
import topolux

prj = topolux.Project("survey")
for c in prj.photos_at(452118.4, 4280215.9, limit=5):    # height from the DSM
    print(c.name, round(c.score, 3), c.uv)
print(prj.source_photo_at(452118.4, 4280215.9))           # the photo used now
prj.add_source_edit("IMG_0042.JPG", [(452110, 4280200), (452130, 4280200), (452130, 4280225)])
prj.run(until="ortho")
prj.remove_source_edit(0)
```

`topolux.raster.seams` reads and writes the edits file (`read_edits`,
`write_edits`, `SourceEdit`), reads the source map (`SourceMap`) and draws
seam masks (`seam_mask`). `build_ortho` takes the same through its `forced`,
`label_sink`, `todo` and `skip` arguments.
