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
| `images` | `"images"` | Folder with the photos. |
| `workdir` | `"topolux_out"` | Output folder. |
| `image_extensions` | `.jpg .jpeg .tif .tiff .png` | Files taken as images. |
| `recursive` | `false` | Look in sub-folders too. |
| `image_list` | none | Text file of image names (relative to `images`, one per line); only these are used. `topolux split` writes one per submodel. |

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
| `file` | | Points: `name, x, y, z [, sx, sy, sz, role]`; `role` is `gcp` or `cp`. |
| `observations` | | Image measurements: `point, image, u, v` (pixels). |
| `format` | `"auto"` | Reader plugin name (`gcp_list.txt` is read too). |
| `crs` | target CRS | CRS of the points. |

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
| `pairing` | `"spatial"` | `spatial`, `exhaustive` or `sequential`. |
| `neighbors`, `max_pair_distance_m`, `sequential_overlap` | 20, none, 10 | Pair selection. |
| `use_gpu` | `"auto"` | `auto`, `yes` or `no`. |
| `extra_args` | | Extra COLMAP options per command. |

## `[georef]`

| Key | Default | Meaning |
|-----|---------|---------|
| `method` | `"auto"` | `positions`, `gcp`, `both`, `none` or `auto`. |
| `ransac_threshold_m`, `ransac_iterations` | 3.0, 500 | Robust 7-parameter fit. |

## `[adjust]`

Bundle adjustment after the 7-parameter transform. Camera positions and GCPs
are weighted by their sigmas; check points are never used.

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `refine_intrinsics` | `["f", "pp", "k1", "k2", "k3", "p1", "p2"]` | Self-calibration. Groups: `f`, `pp`, `radial`, `tangential`, `all`, `none`. |
| `use_positions` | `"auto"` | Camera positions as constraints: `true`, `false` or `"auto"`. Auto leaves them out when three or more GCPs are measured and the positions are not RTK/PPK grade (median vertical sigma above 0.3 m): a GNSS height offset of a few metres otherwise bends a nadir block through the focal length. The report still lists the cameras against the positions. |
| `observation_sigma_px` | 1.0 | Tie point measurement sigma. |
| `gcp_sigma_px` | 0.5 | GCP measurement sigma. |
| `huber` | 2.0 | Robust loss threshold (sigma); 0 = least squares. |
| `outlier_px` | 4.0 | Tie observations above this many sigma are dropped between rounds. |
| `position_outlier_sigma` | 5.0 | Camera positions further off are switched off. |
| `rounds` | 2 | Adjustment rounds with outlier removal. |
| `max_iterations` | 50 | Levenberg-Marquardt iterations per round. |
| `dense_max_dim` | 1500 | Up to this many camera parameters use dense Cholesky, more use PCG. |

## `[dense]`

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `backend` | `"auto"` | COLMAP PatchMatch with CUDA, else the sparse cloud. |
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

## `[dsm]`

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `resolution` | 2 × GSD | Cell size (m). |
| `reducer` | `"max"` | `max`, `mean` or `min` per cell. |
| `fill_iterations` | 32 | Hole-filling passes; 0 disables it. |
| `source` | `"dense"` | `dense` or `sparse`. |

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

## `[classify]`

ASPRS classes for the dense cloud (`classify/cloud_classified.las`). See
[Point classification](classification.md) for every key.

## `[mesh]`

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |
| `backend` | `"dsm"` | `"dsm"`: 2.5D mesh of the DSM, fast, no overhangs. `"colmap_poisson"`: screened Poisson surface of the dense cloud with COLMAP. |
| `max_faces` | 1000000 | The DSM mesh is thinned to stay below this. |
| `texture` | `"views"` | `"views"` builds a texture atlas from the original images; `"none"` keeps vertex colours only. |
| `texture_scale` | 0.5 | Images are decoded at this scale for the atlas. |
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

## `[splat]`

3D Gaussian Splatting model (`splat/splats.ply`), off by default. See
[Gaussian splatting](splat.md) for every key.

## `[report]`

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | |

## `[compute]`

| Key | Default | Meaning |
|-----|---------|---------|
| `threads` | 0 | 0 = all cores. |
| `native` | `true` | Use the compiled C++ core when it is installed. |
| `tile_size` | 4096 | Raster tile side in cells for DSM and ortho; 0 = whole grid at once. |
