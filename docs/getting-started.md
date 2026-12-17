# Getting started

## Try the sample survey

```
topolux sample demo
topolux run -c demo
```

`topolux sample` renders a small drone flight over a procedural scene
(ground, roads, buildings): 25 nadir images of 1200 × 900 pixels with lens
distortion, EXIF GPS positions with a consumer-grade error of about 2 m, and
six painted targets: four ground control points and two check points with
their image measurements. The true camera centres and surface are written
to `demo/truth/` so the results can be checked. Rendering takes under a
minute; `--strips`, `--images-per-strip` and `--image-size` make it smaller
or larger.

On the default sample with COLMAP on the CPU, the whole pipeline runs in
about 30 s. The check points come out within a few millimetres in position
and about two ground sampling distances in height, and the DSM matches the
true surface with a median offset of a millimetre.

## Your own flight

```
topolux init survey --crs EPSG:5254 --control gcp.csv --observations gcp_obs.csv
```

Copy the photos to `survey/images` and run:

```
cd survey
topolux run
```

Before the first step, `topolux run` reads the input files (photo
positions, control points, GNSS files) and stops at once with the list of
problems when one cannot be read, so no time is spent on steps that would
fail later.

With control points, `topolux run` stops after the alignment while the
points are not yet marked in two photos each (mark them on the **Points**
page, or give `--observations`), and the next `topolux run` goes on from
there; `topolux run --no-pause` runs everything at once.

Photos in several folders, for example two flights:

```
topolux init survey --images flight1 --more-images flight2 --more-images oblique --recursive
```

`topolux status` shows which stages are done; `topolux run dsm` runs one stage
and the stages it needs. Changing an option reruns only the stages that
depend on it.

Without ground control, leave out `--control`: the camera positions from the
EXIF (or an RTK/PPK file) georeference the model. See
[configuration](configuration.md) for position files, trajectories and
accuracy settings.

## Outputs

Everything goes to `topolux_out/` (`[project] workdir`):

| File | Content |
|------|---------|
| `report/report.html` | Self-contained quality report: overlap, residuals, accuracy, previews. |
| `report/report.json` | The same numbers for scripts. |
| `adjust/accuracy.json` | Bundle adjustment: camera, GCP and check point residuals, calibration. |
| `dense/cloud.las`, `cloud.ply` | Dense point cloud in the target CRS. |
| `dsm/dsm.tif` | Digital surface model, tiled and compressed GeoTIFF. |
| `dtm/dtm.tif` | Terrain model; `dtm/cloud_classified.las` with ground class 2. |
| `ortho/orthomosaic.tif` | True orthomosaic, RGBA GeoTIFF. |
| `mesh/mesh.obj` | Textured mesh (OBJ, MTL and JPEG atlas pages) with a local offset in `mesh_offset.xyz`; `mesh.ply` with vertex colours. |
| `tiles3d/mesh.glb` | The textured mesh as one glTF binary file; `tiles3d/mesh/tileset.json` and `tiles3d/cloud/tileset.json` are OGC 3D Tiles of the mesh and the point cloud. See [web3d.md](web3d.md). |

Coordinates in the OBJ are relative to the offset so that they keep full
precision in viewers; add the offset back to get map coordinates.
