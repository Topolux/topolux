# Python API

```python
import topolux

project = topolux.Project("survey")        # folder or topolux.toml
ctx = project.run()                        # whole pipeline, cached
print(ctx.artifacts["dsm"], ctx.metrics["adjust"])
project.run(["ortho"], force=["ortho"])    # one stage again
```

`Project.create(directory, crs="EPSG:5254")` writes a starter project.
`project.config` is the validated configuration (pydantic); change it and
call `project.save()` to write `topolux.toml`.

`project.check()` runs the [photo check](check.md) and returns a
`CheckResult` (per photo warnings in `.photos`, overlap and GSD in
`.summary`); `project.exclude(result.flagged())` leaves the photos with
warnings out, and `project.exclude(names, add=False)` puts them back.

`project.measure(kind, coords)` measures a point, distance, area, profile,
cross-sections or volume on the DSM and DTM and returns a `Measurement`
(figures in `.result`, samples in `.details`); `save=True` keeps it in
`project.measurements()`, and `project.export_measurements("m.gpkg")` writes
the saved ones to GeoPackage, CSV, GeoJSON or DXF. See [measuring](measure.md).

`project.vectors()` holds the drawn layers; `project.add_vector(layer,
coords)` adds a shape (with `height="dsm"` or `"dtm"` in 3D),
`project.import_vectors(path)` and `project.export_vectors(path)` read and
write GeoPackage, Shapefile, GeoJSON, KML and DXF,
`project.vector_stats(layer, "ndvi")` gives index statistics per polygon and
`project.prescription_map(layer, "ndvi", rates=[...])` makes an application
map. See [vector digitizing](digitize.md).

`project.pick(photo, u, v)` turns a pixel of a photo into a 3D point on the
mesh (snapped to a corner or edge nearby), `project.views(xyz)` lists the
photos that see a point with its pixel in each, `project.draw(layer,
coords, square=True, share=0.3)` adds a 3D shape with the building tools,
`project.add_cadastre_layers("tr")` adds the cadastre layers and
`project.mesh_index(region="boundary")` opens part of the mesh for ray
casting and snapping. See [3D drawing](draw3d.md).

`project.extract_buildings("boundary")` finds building candidates (footprints
on the walls, roof planes, LOD2 solids), `project.accept_buildings(min_score=0.9)`
and `project.reject_buildings([4])` decide on them and
`project.export_buildings("buildings.json")` writes the accepted ones as
CityJSON, OBJ or 3D DXF. See [building extraction](extract.md).

## Background runs

```python
job = project.start()                      # runs in a thread
for ev in job.events():                    # until the run ends
    print(ev.kind, ev.stage, ev.fraction, ev.message)
ctx = job.result()                         # raises the run's error, if any
```

`job.cancel()` stops the run at the next progress point of the running
stage; finished stages stay cached. `job.poll()` returns the events so far
without waiting, which suits a GUI timer. `job.stage_fraction` holds the
progress of each stage.

Event kinds: `run_start` (data `stages`), `stage_skip` (message `disabled`
or `up to date`), `stage_start`, `stage_progress`, `stage_done` (data
`seconds` and `metrics`), `stage_error`, `cancelled` and `run_done`. Events
are also appended to `topolux_out/events.jsonl`.

## Lower level

The building blocks work on their own: `topolux.ba.adjust` (bundle
adjustment), `topolux.raster` (DSM, ortho, GeoTIFF), `topolux.mesh` (meshes,
texture atlas, PLY and OBJ) and `topolux.accel` (compiled kernels with NumPy
fallbacks).
