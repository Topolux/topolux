<p align="center">
  <img src="docs/assets/topolux-icon.svg" alt="Topolux logo" width="120">
</p>

# Topolux

Topolux is an open-source photogrammetry suite for drone and aerial imagery
and for close-range work on the ground. It turns overlapping photos or videos
into georeferenced point clouds, digital surface models (DSM), orthomosaics,
textured 3D models and quality reports.

**Status:** 1.6. The full pipeline runs from images to a bundle-adjusted,
georeferenced point cloud, DSM, DTM, true orthomosaic, textured mesh and HTML
accuracy report, from the command line, Python or a desktop window.

## What the pipeline does

| Stage     | What it does |
|-----------|--------------|
| `frames`  | Key frames from videos (phones, action cameras): sharp frames picked as the view moves, with camera tags and GPS. |
| `check`   | Photo check before processing: blurred photos (against the overlapping photos), clipped or uneven exposure, copies, missing GPS, camera or zoom changes, forward and side overlap, coverage gaps and GSD. Warns only; see [photo check](docs/check.md). |
| `import`  | Reads images, EXIF and DJI XMP tags (GPS, RTK flag and accuracy, gimbal, calibrated focal length). Camera positions can come from the EXIF, a CSV file by image name, or a trajectory (CSV with times or RTKLIB `.pos`) interpolated at the image times. |
| `control` | Ground control and check points (CSV or ODM-style `gcp_list.txt`) with their image measurements. |
| `targets` | Printed ArUco markers found in the images, for scale and axes in close-range projects. |
| `sfm`     | Structure from Motion with COLMAP (global or incremental mapper). Image pairs come from the camera positions and, for oblique photos, from where each camera looks, so large and oblique blocks match fast. |
| `georef`  | Robust 7-parameter transform (RANSAC on camera positions, weighted with GCPs) into the target CRS. Residuals for camera positions, GCPs and independent check points. |
| `adjust`  | Own bundle adjustment in C++: self-calibration (focal length, principal point, radial and tangential distortion), camera positions (GNSS/RTK) and GCPs as weighted constraints, multi-camera rigs (five-camera oblique heads) with shared camera constants, manual tie points, robust loss and outlier rounds. Check points stay independent. See [oblique and multi-camera](docs/oblique.md). |
| `dense`   | Semi-global matching (SGM) on the CPU for nadir surveys, COLMAP PatchMatch stereo on the GPU for oblique and close-range blocks and the `quality` preset, both together for mixed nadir and oblique blocks. Writes PLY and LAS. |
| `dsm`     | Gridded surface heights with hole filling, as a tiled, compressed GeoTIFF. |
| `dtm`     | Ground filter (SMRF) and terrain model under buildings and trees; ground-classified LAS. |
| `contours` | Contour lines from the terrain model as GeoPackage and DXF, with major and minor lines. |
| `mesh`    | Surface mesh from the DSM for nadir flights, or a full 3D Poisson surface of the dense cloud for oblique and close-range blocks, with a texture atlas from the original images, chosen per face by visibility and viewing angle. OBJ with MTL and JPEG pages, and PLY. |
| `ortho`   | True orthomosaic: a depth-buffer visibility test keeps cells hidden behind buildings out of each image, and seams between images are blended. RGBA GeoTIFF. |
| `report`  | Quality report as HTML and PDF, and a JSON summary. |

Photos from phones and cameras are read in any format they come in: JPEG,
HEIC/HEIF, RAW (DNG, CR2, NEF, ...) and MP4/MOV video, with nothing to
install or convert.

Optional stages: `gnss` (camera positions from raw receiver data),
`multispectral` (reflectance maps and indices), `thermal` (temperature
maps), `classify` (ground, vegetation, buildings, noise) and `splat`
(Gaussian splatting). Large flights can be [split into
submodels](docs/distributed.md) that run in parallel and are merged.

Each stage is cached. Changing the DSM resolution reruns only DSM, ortho and
report. Stages, SfM engines, dense engines and file readers are plugins, so a
new engine plugs in through a Python entry point.

Bundle adjustment, the DSM rasterizer, hole filling, the ground filter's
morphology, orthorectification, mesh visibility, contour tracing and polygon masks run in a C++ core with OpenMP. A NumPy
version of each kernel is the fallback and the test reference.

Every heavy step works within one memory budget (`[compute] max_memory_gb`,
75 % of the available memory by default): rasters are made tile by tile or in
bands of rows, kept on disk as memory-mapped grids and streamed into the
GeoTIFF, and dense clouds are read in chunks and sorted into tiles on disk, so
large areas and clouds larger than the memory are processed. The tiled result
equals the one-pass result. See [docs/memory.md](docs/memory.md).

### Speed

`python benchmarks/bench_kernels.py` times each kernel. On 4 cores:

| Kernel | NumPy | C++ | Speed-up |
|--------|------:|----:|---------:|
| rasterize 2 M points | 0.63 s | 0.09 s | 7× |
| min/max filter, radius 10, 2000² | 0.66 s | 0.008 s | 87× |
| hole filling, 8 passes, 2000² | 0.35 s | 0.026 s | 14× |
| true ortho, one 6 MP image on 2000² | 1.01 s | 0.042 s | 24× |

Bundle adjustment with the iterative Schur solver: 500 images, 40 000 points
and 277 000 observations in 2.4 s; 1000 images, 80 000 points and 553 000
observations in 5.7 s.

## Install

The easiest way: download the package for your system from the
[releases page](https://github.com/Topolux/topolux/releases) and run it. It
needs no Python and brings everything with it.

- **Windows:** `Topolux-<version>-Windows-Setup.exe`, then Topolux is in the Start menu.
- **Linux:** `curl -fsSL https://github.com/Topolux/topolux/releases/latest/download/install.sh | sh`
- **macOS (Apple silicon):** `Topolux-<version>-macOS-arm64.dmg`, drag Topolux to Applications.

With Python:

```
pip install "topolux-1.19.1-cp312-cp312-win_amd64.whl[geo,gui]"   # a wheel from the releases page
pip install ".[geo,gui]"                                         # or from a source checkout
```

Prebuilt wheels cover Linux, Windows and macOS; a source build needs a C++17
compiler and CMake. SfM runs in [COLMAP](https://colmap.github.io), which
comes with the package as pycolmap, so nothing else has to be installed. On
Windows with an NVIDIA GPU, Topolux downloads the official COLMAP build with
CUDA on first use for fast matching and dense point clouds
(`topolux setup colmap` does it ahead of time). `topolux doctor` checks the
setup. The Docker image has everything:

```
docker run --rm -v "$PWD/survey:/data" ghcr.io/topolux/topolux run
```

Details in [docs/install.md](docs/install.md).

## Use

The desktop window walks you from a folder of photos to maps and a 3D
model, in English or Turkish: `topolux-gui`. See
[docs/gui.md](docs/gui.md).

![Topolux desktop window](docs/assets/gui-project.png)

Try it on a rendered sample survey with control points and ground truth:

```
topolux sample demo
topolux run -c demo
```

Your own flight:

```
topolux init survey --crs EPSG:5254 --control gcp.csv --observations gcp_obs.csv
cd survey            # put the photos in survey/images
topolux run          # whole pipeline
topolux run dsm      # one stage and what it needs
topolux status
topolux gui .        # the same project in the desktop window
```

Set a project up for a kind of work with a [scenario](docs/scenarios.md)
(`topolux scenarios` lists them; save your own from any project):

```
topolux init quarry --scenario volume
topolux init site --scenario topo --control gcp.csv
```

A building, a room or an object, from photos or a phone video:

```
topolux init statue --mode closerange   # put photos and videos in statue/images
topolux run -c statue
```

See [close range](docs/closerange.md) for scale bars, coded targets, masks
and mixing drone and ground images.

Check the photos before processing, and leave out the ones with problems:

```
topolux check -c survey             # blur, exposure, copies, GPS, overlap, GSD
topolux check -c survey --exclude   # leave every photo with a warning out
```

See [photo check](docs/check.md).

Cut and fill volume of stockpiles or pits drawn in QGIS, Google Earth or a
CAD program, and a processing area that cuts every product to a polygon
(`[project] boundary`):

```
topolux volume piles.gpkg -c survey                 # base through the polygon corners
topolux volume pit.kml --base-surface old_dsm.tif   # change between two dates
```

See [terrain products](docs/terrain.md).

Distances, areas, height profiles and cross-sections on the DSM and DTM, on
the map of the desktop window or from the command line, saved with the
project and exported to GeoPackage, CSV or DXF:

```
topolux measure distance 452310,4541288 452390,4541310 -c survey
topolux measure sections 452300,4541250 452500,4541400 --interval 20 --width 40 --dxf road.dxf -c survey
topolux measure export measurements.gpkg -c survey
```

See [measuring](docs/measure.md).

Distances from the dense cloud to a laser scan or an earlier survey, as the
nearest point or signed along the surface normal (M3C2) with a level of
detection, for clouds of any size:

```
topolux compare scan.laz --method m3c2 --max-distance 1 -c survey
```

See [comparing point clouds](docs/compare.md).

Point, line and polygon layers drawn on the orthomosaic with an attribute
table and snapping, heights from the DSM or DTM, index statistics per field
and variable-rate application maps, to GeoPackage, Shapefile or DXF:

```
topolux vector new Parcels -g polygon --field crop:text -c survey
topolux vector import fields.kml --name Fields -c survey
topolux vector rx Fields --index ndvi --zones 3 --rates 120,100,80 --out rx.shp -c survey
```

See [vector digitizing](docs/digitize.md).

Building outlines, roof edges, walls and parcel corners drawn in 3D on the
textured mesh or on the oblique photos, with snapping to corners and edges,
right angles, rectangles and shared walls, on ready-made cadastre layers:

```
topolux draw template --lang tr -c survey
topolux draw add BINA --px DJI_0123.JPG:2210,1407 --px DJI_0123.JPG:2630,1390 --px DJI_0123.JPG:2655,1810 --square -c survey
topolux vector export kadastro.dxf --layers BINA -c survey
```

See [3D drawing](docs/draw3d.md).

Buildings are also found for you: footprints from the DSM, DTM and classes,
moved from the roof outline onto the walls where oblique photos show the
facades, roof planes and a closed LOD2 solid. Each one waits as a candidate
until you accept or reject it:

```
topolux extract buildings --region boundary -c survey
topolux extract accept --min-score 0.9 -c survey
topolux extract export buildings.json -c survey
```

See [building extraction](docs/extract.md).

Drone cameras with a rolling shutter (Phantom 3 and 4, Inspire, Mavic 2 Pro,
Mavic 3 and others) are corrected in the bundle adjustment: the motion of each
photo during the sensor readout is solved, with readout times from a sourced
camera table and the flight speed the drone writes into the photo. The
orthophoto and the check points use the same model. See
[rolling shutter](docs/rolling-shutter.md).

Outputs go to `topolux_out/`: `dsm/dsm.tif`, `dtm/dtm.tif`,
`dtm/cloud_classified.las`, `contours/contours.gpkg` and `.dxf`,
`ortho/orthomosaic.tif` with the photo of each cell in `ortho/ortho_sources.tif`
([seamline editing](docs/seamlines.md)), `dense/cloud.las`,
`mesh/mesh.obj`, `tiles3d/mesh.glb` with 3D Tiles of the mesh and the
point cloud ([web and 3D viewer files](docs/web3d.md)),
`report/report.html` and `report/report.pdf`. See
[getting started](docs/getting-started.md) and all options in
[docs/configuration.md](docs/configuration.md).

From Python:

```python
import topolux

ctx = topolux.Project("survey").run()
print(ctx.artifacts["ortho"])

job = topolux.Project("survey").start()   # background run with progress events
for ev in job.events():
    print(ev.kind, ev.stage, ev.fraction)
```

More in [docs/python-api.md](docs/python-api.md); new stages and engines plug
in as described in [docs/plugins.md](docs/plugins.md).

### Input files

Camera positions by image name (`[positions] source = "file"`):

```
image,lat,lon,h,std_e,std_n,std_u
DJI_0001.JPG,41.0263,28.8891,142.31,0.02,0.02,0.03
```

Projected coordinates work too (`easting,northing,height` with
`crs = "EPSG:5254"`). A file with a `time` column instead of image names is a
trajectory; positions are interpolated at the image times
(`time_offset_s` corrects a camera clock offset).

Control points (`role` is `gcp` or `cp`; check points stay out of the
adjustment and give the independent accuracy):

```
name,x,y,z,role
G1,412345.120,4541234.560,61.230,gcp
C1,412400.000,4541300.000,60.100,cp
```

Image measurements in pixels: `point,image,u,v`. In the desktop window the
**Points** page measures them by clicking the targets in the photos, with
the expected position of each point shown in every photo.

### Tests

```
pip install -e ".[dev,gui]" --no-build-isolation
pytest
```

The tests run a synthetic survey end to end, so no COLMAP is needed for them.

## Roadmap

1. **Phase 1 (done):** import, COLMAP SfM, GCP georeferencing, dense
   cloud, DSM, orthomosaic, HTML report, CLI.
2. **Phase 2 (done):** own bundle adjustment with self-calibration
   and RTK priors, true ortho with blended seams, DTM ground filter, tiled
   processing.
3. **Phase 3 (1.0):** desktop interface, background jobs with progress and
   cancel, textured mesh, wheels for Linux, Windows and macOS, Docker image,
   sample survey, documentation.
4. **Phase 4 (1.1):** GNSS solver plugins for direct georeferencing (PRIDE
   PPP-AR, RTKLIB, Python solvers such as pygnsslab), multispectral reflectance and indices,
   thermal maps, point classification, Gaussian splatting, large projects
   in parts on one or several machines.
5. **1.2 to 1.5:** COLMAP installed with Topolux, faster dense matching, a new desktop interface,
   close-range and terrestrial mode (any camera, phone photos and video,
   scale bars and coded targets, full 3D mesh).
6. **1.6:** own fast dense matching (SGM) for nadir flights, on the CPU.
7. **1.7 to 1.10:** ground control point marking and accuracy report, RTK/PPK
   camera positions, PRIDE PPP-AR installed with Topolux, faster processing.
8. **1.11 to 1.23:** the remaining survey tools: contour lines, volumes and
   processing area (1.11), image pre-check (1.12), a PDF quality report (1.13),
   measuring (1.14), vector digitizing in the map (1.15), rolling shutter correction (1.16), oblique and
   multi-camera rigs with mixed flying heights (1.17), drawing on the textured mesh and oblique
   photos (1.18), semi-automatic building extraction (1.19), large data with CUDA SGM and COPC (1.20),
   scenarios (1.21), glTF and 3D Tiles (1.22), and orthomosaic seamline editing (1.23).

## Repository layout

```
python/topolux/   Python package (io, sfm, georef, dense, raster, report, cli, gui, gnss)
cpp/              C++ core (ba, dsm, ortho, bindings)
rust/             optional Rust crates
tests/            unit and end-to-end tests
benchmarks/       benchmark datasets, metric scripts, result tables
docs/             user and developer documentation
```

## License

Topolux is released under the Apache License 2.0. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).
