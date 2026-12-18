# Configuration

A project is a folder with a `topolux.toml`. `topolux init` writes a starter
file. Every key is optional; unknown keys are an error, so typos show up at
once. Paths are relative to the folder of `topolux.toml`.

Changing a section reruns only the stages that read it (and the stages after
them).

## `[project]`

| Key | Default | Meaning |
|-----|---------|---------|
| `name` | `"topolux-project"` | Shown in the report. |
| `mode` | `"aerial"` | `aerial` (drone survey: DSM, DTM, orthomosaic) or `closerange` (terrestrial, rooms, objects: full 3D mesh, local frame). The mode changes the defaults of other sections; see [close range](closerange.md). |
| `scenario` | `""` | The [scenario](scenarios.md) the project was set up from (`topo`, `user:quarry-monthly`). A label only: it changes nothing that is computed. |
| `images` | `"images"` | Folder with the photos. |
| `extra_images` | `[]` | More photo folders, such as a second flight or another camera, processed together with `images`: `extra_images = ["../flight2", "D:/oblique"]`. Their photos are named `<folder name>/<photo>` in the project; the photos are linked (or copied) into the work folder. |
| `workdir` | `"topolux_out"` | Output folder. It may sit inside the photo folder: output folders of Topolux projects are never searched for photos or videos. |
| `image_extensions` | JPEG, PNG, TIFF, HEIC/HEIF and RAW (DNG, CR2, CR3, NEF, ARW, ...) | Files taken as images. HEIC and RAW are converted to JPEG once, in the work folder. When one shot is in two formats, the JPEG is used. |
| `recursive` | `false` | Look in sub-folders too, in `images` and in every folder of `extra_images`. A folder of `extra_images` with no photos of its own is always searched in its sub-folders. |
| `skip_copies` | `true` | A photo that is in two folders (for example DJI `images` and `output`, the second with edited EXIF) is used once: the copy with a position, otherwise the first one found. The picture data is compared, not the file or its tags. The skipped copies are listed in the import step and the Project page. |
| `image_list` | none | Text file of image names (relative to `images`, one per line); only these are used. `topolux split` writes one per submodel. |
| `masks` | none | Folder of PNG masks (`<image name>.png` or `<image stem>.png`), black where the image is to be ignored. |
| `groups` | `[]` | Sub folders with their own settings: `{ folder = "ground", positions = "none" }` leaves the GPS of those images out. |
| `boundary` | none | Processing area: a polygon file (GeoPackage, GeoJSON, KML/KMZ or DXF). The dense cloud, DSM, DTM, orthomosaic, mesh and contour lines are cut to it. Drawing or changing it reruns the steps from the dense cloud on, not the alignment. See [terrain products](terrain.md). |
| `exclude` | `[]` | Photos left out of processing (names relative to `images`). Set by `topolux check --exclude` or the Photo check card; leaving photos out or putting them back does not count as a change of the other settings. See [photo check](check.md). |

## `[video]`

Key frames from videos; see [close range](closerange.md#key-frames-from-video).

| Key | Default | Meaning |
|-----|---------|---------|
| `files` | `[]` | Videos (MP4, MOV, ...). Their frames go to `<images>/video_<name>/`. |
| `scan` | `false` (`true` in close-range mode) | Also use the videos found in the image folder. A video next to a photo of the same name (an iPhone Live Photo) is skipped. |
| `max_fps` | 4.0 | Frames per second examined. |
| `advance` | 0.2 | A new key frame once the view moved this fraction of the frame width. |
| `min_sharpness` | 0.6 | Frames sharper than this fraction of the local median are candidates. |
| `max_frames` | 0 | Per video; 0 = no limit. |
| `focal_35mm` | from the file | 35 mm equivalent focal length when the video does not say. |
| `max_size` | 0 | Longest side of the saved frames; 0 = full size. |
| `jpeg_quality` | 95 | |

## `[scale]`

Scale and axes of a model without usable GPS or control in a CRS; see
[close range](closerange.md#scale-and-axes).

| Key | Default | Meaning |
|-----|---------|---------|
| `observations` | none | CSV of target measurements: `point,image,u,v` in pixels. |
| `distances` | `[]` | `{ a, b, length, sigma = 0.001, check = false }` in metres. Check distances are reported, not used. |
| `targets` | `"none"` | `"aruco"` finds printed ArUco markers; marker 7 becomes `T7` and its corners `T7.0` to `T7.3`. |
| `dictionary` | `"DICT_4X4_50"` | ArUco dictionary. |
| `target_size` | none | Printed marker side (m); every marker seen then scales the model. |
| `origin`, `x_axis`, `plane` | none | Three points: origin, a point on +X, a point in the XY plane on the +Y side. |
| `up` | `"cameras"` | Without axis points: `cameras` takes +Z from the up direction of the photos, `none` keeps the SfM axes. |

## `[crs]`

| Key | Default | Meaning |
|-----|---------|---------|
| `target` | UTM zone of the area | Output CRS, e.g. `"EPSG:5254"`. |

## `[positions]`

| Key | Default | Meaning |
|-----|---------|---------|
| `source` | `"exif"` | `exif`, `file`, `gnss` (computed from raw observations, see [GNSS processing](gnss.md)) or `none`. |
| `file` | | CSV by image name, or a trajectory (CSV with `time`, RTKLIB `.pos`). |
| `format` | `"auto"` | Reader plugin name. |
| `crs` | `"EPSG:4979"` | CRS of the file. |
| `sigma_h`, `sigma_v` | from file or EXIF | Override the 1-sigma accuracy (m). |
| `time_offset_s` | `0` | Added to image times before the trajectory lookup. |
| `max_time_gap_s` | `1.0` | Largest gap between trajectory epochs around an image. |
| `lever_arm` | `[0, 0, 0]` | Antenna offset from the camera centre in the camera frame (m); see [RTK/PPK positions](gnss.md#rtkppk-camera-positions). |
| `estimate_lever_arm` | `false` | Solve the antenna offset in the bundle adjustment (needs three or more GCPs). |
| `estimate_time_offset` | `false` | Solve a timing offset of the positions in the bundle adjustment. |

## `[gnss]`

Raw GNSS processing of the aircraft receiver, used with
`positions.source = "gnss"`. See [GNSS processing](gnss.md) for every key.

## `[multispectral]`

Reflectance maps and vegetation indices from multispectral cameras. See
[Multispectral](multispectral.md) for every key.

## `[thermal]`

Temperature maps from radiometric thermal cameras. See [Thermal](thermal.md)
for every key.

## `[control]`

| Key | Default | Meaning |
|-----|---------|---------|
| `file` | | Points: `name, x, y, z [, sx, sy, sz, role]`; `role` is `gcp` or `cp`. Columns are found by their names in the first row, in any order and case (for example `Label`, `Point ID`, `Easting`, `Northing`, `Elevation`, `Lat`, `Long`). Commas, semicolons, tabs or spaces separate the columns, a decimal comma is read, and a file without a header row is read as `name, x, y, z` (or `x, y, z` with three columns). Latitude and longitude columns are read as degrees; when such columns hold metres, the values are taken as easting and northing and the run log says so. |
| `columns` | | The field of each column when the header names are not known: a list of `name`, `x`, `y`, `z`, `lat`, `lon`, `sx`, `sy`, `sz`, `role` or `""` (column not used), for example `["name", "x", "y", "z"]`. The control points page and the new project wizard ask for it when needed. |
| `observations` | | Image measurements: `point, image, u, v` (pixels). |
| `format` | `"auto"` | Reader plugin name (`gcp_list.txt` is read too). |
| `crs` | target CRS | CRS of the points. |
| `pause` | `"auto"` | `auto`: when the project has control or check points that are not marked in at least two photos, **Start processing** (and `topolux run`) stops after the alignment and georeferencing, so the points can be marked on the aligned model; the next run adjusts the model on the marks and goes on without aligning again. `never` runs everything at once. |

## `[sfm]`

| Key | Default | Meaning |
|-----|---------|---------|
| `backend` | `"colmap"` | SfM engine plugin. |
| `colmap` | `"colmap"` | COLMAP program or folder. `"colmap"` searches the `PATH`, the copy Topolux downloaded and usual install folders; with none found, SfM runs through pycolmap. |
| `auto_download` | `true` | Windows: download the official COLMAP build once when none is installed and an NVIDIA GPU is present. |
| `mapper` | `"global"` | `global` or `incremental`. |
| `camera_model` | `"OPENCV"` | COLMAP camera model. |
| `single_camera` | `false` | One camera for all images. |
| `max_image_size`, `max_num_features` | 3200, 8192 | Feature extraction. |
| `pairing` | `"spatial"` (`"auto"` in close-range mode) | `spatial`, `exhaustive`, `sequential`, `retrieval` (images that look alike) or `auto` (every pair up to 300 images, otherwise retrieval plus video neighbours plus accurate positions; a block made mostly of video key frames always takes the second way). |
| `neighbors`, `max_pair_distance_m`, `sequential_overlap` | 20, none, 10 | Pair selection. |
| `retrieval_neighbors` | 20 | Retrieval: most similar images matched with each image. |
| `loop_closure` | `true` | Sequential: also match frames that look alike, so a walk back past the start closes the loop. |
| `use_gpu` | `"auto"` | `auto`, `yes` or `no`: feature extraction, matching and the solvers of the mapper (global positioning and bundle adjustment, where the COLMAP build has GPU solvers). |
| `extra_args` | | Extra COLMAP options per command. |
| `from_model` | | Take the photos' alignment from this aligned model (a `sfm/model` folder) instead of aligning again. A run in parts sets it for each part when the whole block is already aligned, for example after the run stopped for marking the control points. |
| `oriented` | `false` | With `from_model`: the model is georeferenced and adjusted already (an `adjust/model` folder), so georeferencing and adjustment keep it as it is. A run in parts sets it for each part when the whole block was adjusted as one block. |
| `images_per_part` | 0 | Photos aligned at once when aligning the whole block at once needs more memory than `[compute] max_memory_gb`: the block is aligned in overlapping parts that are joined into one model by the photos they share, then georeferenced and adjusted as one block. 0 = from the memory; a value above 0 aligns every block with more photos in parts. See [alignment in parts](large-data.md#alignment-in-parts). |

## `[georef]`

| Key | Default | Meaning |
|-----|---------|---------|
| `method` | `"auto"` | `positions`, `gcp`, `both`, `none` or `auto`. |
| `ransac_threshold_m`, `ransac_iterations` | 3.0, 500 | Robust 7-parameter fit. |
| `positions` | `"auto"` | Camera positions for georeferencing: `auto` leaves them out when they spread over too little against their noise (phone GPS around an object), `use` or `ignore`. |

## `[adjust]`

Bundle adjustment after the 7-parameter transform. Camera positions and GCPs
are weighted by their sigmas; check points are never used.

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `refine_intrinsics` | `["f", "pp", "k1", "k2", "k3", "p1", "p2"]` | Self-calibration. Groups: `f`, `pp`, `radial`, `tangential`, `all`, `none`. |
| `use_positions` | `"auto"` | Camera positions as constraints: `true`, `false` or `"auto"`. Auto leaves them out when three or more GCPs, spread over an area rather than along one line, are marked in two or more aligned photos and the positions are not RTK/PPK grade (median vertical sigma above 0.3 m): a GNSS height offset of a few metres otherwise bends a nadir block through the focal length. The report still lists the cameras against the positions. |
| `observation_sigma_px` | 1.0 | Tie point measurement sigma. |
| `gcp_sigma_px` | 0.5 | GCP measurement sigma. |
| `huber` | 2.0 | Robust loss threshold (sigma); 0 = least squares. |
| `outlier_px` | 4.0 | Tie observations above this many sigma are dropped between rounds. Control point marks (GCPs and manual tie points) are never dropped; marks above the limit are named in the log. |
| `position_outlier_sigma` | 5.0 | Camera positions further off are switched off. |
| `rounds` | 2 | Adjustment rounds with outlier removal. |
| `max_iterations` | 100 | Levenberg-Marquardt iterations per round. |
| `dense_max_dim` | 1500 | Up to this many camera parameters use dense Cholesky, more use PCG. |
| `pcg_max_iterations` | 0 | Conjugate gradient steps per linear solve of the PCG solver. 0 sets it to the number of camera parameters (at least 500, at most 10000). A lower limit can leave the focal length and the flying height of a nadir block unsolved: the adjustment then crawls and stops early. |
| `reject_worse` | true | When the check points get clearly worse in the adjustment (the RMSE more than twice the one after georeferencing and 5 cm or more worse), the later steps use the georeferenced model and the report says so. False keeps the adjusted model. |
| `precision` | `true` | Standard deviations and correlations of the camera calibration and of the camera positions, from the inverse normal matrix. All cameras in blocks solved densely, 24 sampled cameras in larger ones. |
| `rolling_shutter` | `"auto"` | Rolling shutter correction: the velocity and turn rate of each photo during the sensor readout. `auto` corrects cameras the table lists as rolling shutter with a known readout time, `true` also others when `readout_ms` is set, `false` switches it off. See [Rolling shutter](rolling-shutter.md). |
| `readout_ms` | none | Sensor readout time in milliseconds; overrides the camera table. |

## `[rig]`

Multi-camera rigs such as five-camera oblique heads, and oblique flights.
See [Oblique and multi-camera](oblique.md).

| Key | Default | Meaning |
|-----|---------|---------|
| `mode` | `"auto"` | `auto`: a rig when the photos sit in one sub folder per camera and the photos of one moment match by file name or capture time; `on` with a preset or a sensor list; `off`: every photo on its own. |
| `preset` | none | `oblique-5x45`, `oblique-5x30` (nadir camera and four tilted ones, fixed to each other); `dji-p1-smart-oblique`, `dji-m3e-oblique` (one camera turned by the gimbal: oblique matching, no rig). `topolux rigs` lists them. |
| `frames_by` | `"auto"` | Photos of one moment: `name` (the same file name in every folder), `time` (capture times within `time_tolerance_s`) or `auto`. |
| `time_tolerance_s` | 0.1 | Largest difference of capture times in one frame. |
| `reference` | camera looking most straight down | Camera whose pose a frame takes; the others are tied to it. |
| `constants` | `"solve"` | `solve`: the rotation and offset of each camera against the reference are unknowns shared by all frames; `fixed`: held at the sensor list's values. |
| `rotation_sigma_deg`, `offset_sigma_m` | none | Priors on the sensor list's (or the preset's) rotations and offsets when solving. |
| `sensors` | preset | Cameras of the rig: `{ name, folder, rotation_deg = [omega, phi, kappa], offset_m = [x, y, z] }` in the reference camera's axes. |

## `[dense]`

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `backend` | `"auto"` | `sgm`, `colmap`, `hybrid` or `sparse`. `auto`: SGM on the CPU for nadir surveys; with a CUDA build of COLMAP, PatchMatch for the `quality` preset and for oblique or close-range blocks, and `hybrid` for blocks that mix nadir and oblique photos (SGM for the nadir photos, PatchMatch for the oblique ones); SGM without CUDA. See [Oblique and multi-camera](oblique.md). |
| `preset` | `"balanced"` | `fast`, `balanced` or `quality`; sets the keys below that are not given. See [Dense matching speed](dense.md). |
| `resolution` | none | Wanted point spacing (m); sets the image size from the GSD. |
| `max_image_size` | preset | Longest side of the matched images in pixels. |
| `geom_consistency` | preset | Geometric PatchMatch pass. |
| `geom_iterations` | preset | Iterations of the geometric pass. |
| `num_iterations` | preset | Photometric PatchMatch iterations. |
| `window_radius` | preset | Half size of the matching window (pixels). |
| `window_step` | preset | 2 uses every second window pixel. |
| `num_samples` | preset | Source images sampled per pixel. |
| `max_sources` | preset | Source images per depth map. |
| `view_selection` | preset | Depth maps only for the images needed to cover the area. |
| `min_views` | preset | View selection: depth maps that must see each tie point. |
| `min_num_pixels` | preset | Fusion: depth maps that must agree on a point. |
| `workers` | 0 | PatchMatch jobs per GPU; 0 picks from the free GPU memory (at most 3). |
| `reuse` | `true` | Keep finished depth maps when the settings are the same (resume). |
| `pairs_per_image` | preset | SGM: stereo partners per image (1, 2, 3). |
| `min_pairs` | preset | SGM: pairs that must agree on a point (1, 2, 2). |
| `sgm_matcher` | `"auto"` | SGM matcher: `auto` uses census SGM on an NVIDIA GPU that passes its start check and OpenCV's SGBM on the CPU otherwise; `opencv` always the CPU; `census` census SGM on the GPU, or on the CPU when there is none. See [Large data](large-data.md). |

## `[dsm]`

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `resolution` | 2 × GSD | Cell size (m). |
| `reducer` | `"max"` | `max`, `mean` or `min` per cell. |
| `fill_iterations` | 32 | Hole-filling passes; 0 disables it. |
| `source` | `"dense"` | `dense` or `sparse`. |
| `area` | `"photos"` | Without a `[project] boundary`: `photos` covers the camera positions' outline widened by their height (far points such as the horizon in oblique photos are left out), `points` covers every point. See [terrain.md](terrain.md#without-a-processing-area). |

## `[dtm]`

Simple morphological filter (SMRF, Pingel et al. 2013) on the point cloud.

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `cell` | 1.0 | Filter cell size (m). |
| `slope` | 0.15 | Terrain slope tolerance (rise over run). |
| `window` | 18.0 | Widest object to remove (m). |
| `elevation_threshold` | 0.5 | Height above the ground surface that still counts as ground (m). |
| `elevation_scaling` | 1.25 | Extra tolerance on slopes. |

## `[contours]`

Contour lines from the terrain model, as `contours/contours.gpkg` and
`contours/contours.dxf`. See [terrain products](terrain.md).

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | Off in `closerange` mode. |
| `source` | `"dtm"` | `dtm` or `dsm`; without a DTM the DSM is used. |
| `interval` | 0 | Height step (m). 0 picks the smallest of 0.5, 1, 2, 5, 10, ... m that gives at most 40 lines over the height range. |
| `major_every` | 5 | Every n-th line is a major (index) contour, on the `CONTOUR_MAJOR` layer in DXF. |
| `resolution` | 0 | Cell size the lines are traced on (m), as block means of the model. 0 = the DSM cell or the interval, whichever is larger. |
| `smooth` | 0 | Corner-cutting passes for rounder lines. Smoothed lines move slightly off the surface, so it is off by default. |
| `min_length` | 0 | Lines shorter than this are dropped (m). 0 = five cells. |

## `[classify]`

ASPRS classes for the dense cloud (`classify/cloud_classified.las`). See
[Point classification](classification.md) for every key.

## `[mesh]`

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `backend` | `"auto"` (`"poisson"` in close-range mode) | `"auto"`: the DSM mesh for nadir flights, the Poisson surface when a fifth or more of the photos look obliquely. `"dsm"`: 2.5D mesh of the DSM, fast, no overhangs. `"poisson"`: full 3D screened Poisson surface of the dense cloud, with walls and eaves; works without a DSM. |
| `max_faces` | 1000000 | The mesh is reduced to stay below this. |
| `texture` | `"views"` | `"views"` builds a texture atlas from the original images; `"none"` keeps vertex colours only. |
| `texture_scale` | 0.5 | Images are decoded at this scale for the atlas. |
| `texel_size` | 0 | Finest ground size of an atlas pixel in metres; pieces seen closer are scaled down to it. 0 = the orthophoto resolution (the DSM cell unless `ortho.resolution` is set). |
| `page_size` | 4096 | Atlas page side in pixels. |
| `poisson_depth` | 11 | Octree depth of the Poisson solver. |
| `poisson_trim` | 7.0 | Trims low-density surface; higher removes more. |

## `[ortho]`

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `resolution` | DSM resolution | Cell size (m). |
| `image_scale` | 0.5 | Images are decoded at this scale. |
| `edge_margin` | 0.02 | Fraction of the image border not used. |
| `true_ortho` | `true` | Depth-buffer visibility test against the DSM. |
| `blend` | 0.05 | Seam blending width; 0 gives hard seams. |
| `occlusion_tol` | 1.0 | Depth tolerance of the visibility test (m). |
| `edits` | `"ortho_edits.geojson"` | Source edits: polygons that take their colour from a chosen photo, beside `topolux.toml`; `""` turns them off. Changed edits rebuild only the tiles they touch. See [seamline editing](seamlines.md). |

## `[splat]`

3D Gaussian Splatting model (`splat/splats.ply`), off by default. See
[Gaussian splatting](splat.md) for every key.

## `[check]`

Photo check before processing; see [photo check](check.md). It only warns.

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | Run the `check` step with the project. |
| `min_sharpness` | 0.5 | Warn when a photo shows less than this share of the fine detail of the overlapping photos over the same ground. |
| `max_clipped` | 0.05 | Warn when more than this share of the pixels is pure white or pure black. |
| `max_exposure_ev` | 1.0 | Warn when a photo is this many EV brighter or darker than the photos around it. |
| `min_forward_overlap` | 0.6 | Warn below this forward overlap (along the flight line). |
| `min_side_overlap` | 0.3 | Warn below this side overlap (with the neighbouring line). |
| `flight_height` | 0 | Height above the ground in metres for the overlap estimate; 0 = from the photos (DJI `RelativeAltitude`). |

## `[report]`

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `pdf` | `true` | Also write `report/report.pdf` with the same content. |
| `overlap_cell_m` | 0.0 | Cell size of the overlap map in metres; 0 picks about 200 cells across the area, never finer than the DSM. |

See [quality report](report.md) for what the report holds.

## `[compute]`

| Key | Default | Meaning |
|-----|---------|---------|
| `threads` | 0 | 0 = all cores. |
| `native` | `true` | Use the compiled C++ core when it is installed. |
| `tile_size` | 4096 | Raster tile side in cells for DSM and ortho; 0 = as large as the memory budget allows. Tiles are made smaller when one would not fit the budget. |
| `parallel_stages` | 3 | Steps that do not depend on each other (for example mesh, orthomosaic and ground filter) run at the same time, up to this many; 1 runs them one after the other. |
| `max_memory_gb` | 0.0 | Memory Topolux may use, in GB; 0 = 75 % of the memory available to Topolux (the computer's memory, or a container or job limit when lower). The environment variable `TOPOLUX_MAX_MEMORY_GB` sets it too. Every heavy step sizes its work from it: raster bands and tiles, chunks of points, SGM pairs matched at once, whether a large block runs in parts and whether a cloud fits in one COPC file. Steps that run side by side share it. A step that still runs out of memory is run again with half, then a quarter of its share before Topolux stops with a message. See [memory.md](memory.md). |
| `split` | `"auto"` | `auto`: a block whose estimated memory is more than `max_memory_gb` runs in parts in one `topolux run`: the whole block is aligned (in parts joined into one model when the alignment alone does not fit), georeferenced and adjusted as one block, the parts run from the dense cloud on, and their products are merged; a block that fits always runs in one piece. `off`: always one piece, also for the alignment. |
| `images_per_submodel` | 0 | Photos per part; 0 = from the memory. A value above 0 runs every block with more photos in parts. |
| `submodel_overlap` | 50.0 | Metres by which neighbouring parts overlap. |
| `keep_work` | `false` | Keep the working files of finished steps (the undistorted photos and depth maps of the dense step). By default they are removed once the step is done, and kept only after a failure or a cancel so that the next run resumes from them. |

See [Large data](large-data.md).

## `[cloud]`

| Key | Default | Meaning |
|-----|---------|---------|
| `formats` | `["copc"]` | Point cloud files written in `<workdir>/clouds/`: `copc` a Cloud Optimized Point Cloud (`.copc.laz`), `laz` compressed LAS. `[]` writes none. |
| `export` | `"final"` | Which clouds get these files: `final` only the most complete one (the classified cloud when there is one, else the cloud with the ground points, else the dense cloud; each holds every point of the one before it), `all` every one. |
| `max_points_per_node` | 100000 | COPC: about this many points in the deepest nodes of the octree. |

## `[tiles3d]`

Files for web maps and 3D viewers, written after the mesh and the point
clouds to `<workdir>/tiles3d/`. See [Web and 3D viewer files](web3d.md).

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `glb` | `true` | The whole textured mesh as one glTF binary file, `mesh.glb`. |
| `mesh` | `true` | The textured mesh as OGC 3D Tiles 1.1 (`mesh/tileset.json`). Needs a coordinate system that can be placed on the Earth. |
| `cloud` | `true` | The point cloud as OGC 3D Tiles 1.1 (`cloud/tileset.json`). |
| `cloud_source` | `"auto"` | Which cloud: `"auto"` the classified cloud when there is one, else the dense cloud; `"dense"`, `"ground"` or `"classified"`. |
| `faces_per_tile` | 50000 | Mesh tiles are halved until they hold about this many faces. |
| `page_size` | 2048 | Largest side of a mesh tile's texture in pixels. |
| `jpeg_quality` | 85 | JPEG quality (1 to 100) of the mesh tile textures. |
