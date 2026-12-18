# Changelog

## 1.24.5

Output folders are never read as input, a COLMAP dense step that stops on
an error goes on or says why in plain words, the geometric pass checks
each depth map against other depth maps only, and video key frames are
matched faster.

- **Output folders are not input:** when the photo folder holds the
  project's own output folder (the default when a project is made in the
  photo folder) and has no photos of its own, as with a video whose key
  frames sit in a sub folder, the photo search also went into the output
  folder. A second run after a dense step that stopped half way then took
  the undistorted copies of the dense step as more photos and doubled the
  photo set. The photo and video search now leaves out the project's
  output folder and every folder that Topolux writes results into (marked
  with a `.topolux-output` file, or holding a Topolux run record), in the
  project import, the new-project scan and the photo list of point marking.
- **Geometric pass sources:** with view selection the depth maps cover a
  part of the images, while COLMAP took the source images of the geometric
  pass among all images. Most sources then had no depth map and were
  skipped, and a depth map could be left with none. The sources of the
  geometric pass are now picked among the images with a depth map, by the
  tie points they share seen from directions at least 1° apart; a depth map
  that shares none is left out of the geometric check and the cloud, and
  the log gives the count.
- **COLMAP stops on an error:** a PatchMatch run that stops after writing
  every depth map of its pass is taken as done. Otherwise the missing maps
  are computed in a second run with one GPU job. A geometric pass that
  still misses most of its maps falls back to the photometric maps, and a
  photometric pass that still misses most of them stops with the exit code
  in plain words, COLMAP's last error lines and what to change. The dense
  log and the warnings say which way was taken.
- **Readable COLMAP errors:** every COLMAP step that fails now gives its
  exit code in plain words (for example a failed internal check, a memory
  access error, a missing library) and its last error lines.
- **Missing undistorted images:** an image of the model that COLMAP could
  not read for dense matching stops the dense step with its name, instead
  of a crash later in PatchMatch.
- **Video pairing:** `auto` pairing matched every pair of up to 300 images.
  A block made mostly of video key frames now matches each frame with its
  neighbours in time and with the frames that look alike, at any size.

## 1.24.4

The bundle adjustment converges on large blocks, a worse adjustment is no
longer passed on, texture atlases and orthomosaics no longer take pixels
from ground far outside a photo's field of view, and a block run in parts
has one mesh and one set of 3D Tiles.

- **Linear solver step limit follows the block size:** with the
  `iterative_schur` solver each Levenberg-Marquardt step solved the reduced
  camera system with at most 300 conjugate gradient steps. On blocks of
  several hundred photos this cut every step short of the global modes
  (focal length against flying height, the tilt of the whole block), so the
  adjustment crawled, stopped at `max_iterations` or stopped early in the
  middle of the valley, and the focal length and the heights could end far
  from their best values. The limit now follows the size of the reduced
  system (at least 500 and at most 10000 steps); `adjust.pcg_max_iterations`
  sets it by hand. The log says when the solver reached its step limit, and
  the default `max_iterations` is 100 (was 50).
- **A worse adjustment is not used:** when the check point RMSE after the
  adjustment is clearly worse than after georeferencing (more than twice, and
  worse by more than 5 cm), the later steps use the georeferenced model and
  the log and the report say so. `adjust.reject_worse = false` keeps the
  adjusted model.
- **Focal length warning against the photo metadata:** the warning on a
  focal length that moved by more than 5 % now gives the focal length from
  the photo metadata as well, and is left out when the adjusted value is
  within 5 % of it, because the adjustment then corrected the focal length
  of the alignment rather than bent the model. A new warning names the
  linear solver step limit when it was reached.
- **Lens model folding:** a distortion polynomial fitted inside the frame
  turns back beyond its first turning point, so ground far outside a
  photo's field of view projected into the image. The texture atlas took
  such faces, often as long distorted triangles, which made the atlas many
  times larger than the surface needs; the orthomosaic and other projections
  could take such pixels too. Points past the turning point of the radial
  model now have no pixel. The mesh and the orthomosaic are built again.
- **Report heights line:** when three or more GCPs place the model, the
  heights row of the coordinate system block says that the model heights
  follow the GCP heights, so they are in the height system of the control
  point file.
- **Mesh and 3D Tiles of a block run in parts:** the merge joined the DSM, the
  orthomosaic and the point cloud of the parts, but left each part's textured
  mesh and 3D Tiles in the part, so the project had no mesh: 3D drawing found
  none and the 3D Tiles were written per part, overlap included. The merge now
  joins the parts' meshes into one mesh of the project in `merged/mesh/`, each
  part giving the faces whose centre lies in its core area, with the texture
  pages linked or referred to where the parts wrote them, so the join reads
  and copies no page. The 3D Tiles and the GLB file are written once for the project
  from the joined mesh and the merged cloud, in `merged/tiles3d/`, and the
  parts write none. Each is written again only when its inputs change. A
  project merged by an earlier release gets its joined mesh the first time it
  is opened, without running anything.
- **No mesh message:** when there is no mesh to open, 3D drawing says why (the
  mesh step is off, parts are unfinished, or the files are missing) in the
  language of the interface, and no longer asks to run a step that already
  ran.

## 1.24.3

Bundle adjustment keeps every GCP it is given, and the report says when the
adjustment made the model worse.

- **GCP marks are no longer dropped between rounds:** the outlier step
  between adjustment rounds dropped every observation above
  `outlier_px` times its sigma, GCP marks included (2 px with the default
  0.5 px GCP sigma). After a first round that had not converged, all marks
  of a GCP could be dropped, so the next round ran with fewer GCPs than
  measured, and with camera positions left out the block could tilt and
  change its focal length freely. Control point marks (GCPs and manual tie
  points) now always stay in; marks above the limit are named in the log
  with the photo and the error.
- **Camera positions decided from usable GCPs:** with `use_positions =
  "auto"` the positions are left out only when three or more surveyed GCPs
  are marked in two or more aligned photos and spread over an area. GCPs
  that lie nearly on one line keep the positions in, because they do not
  fix the tilt of the block.
- **No zero residuals for GCPs without marks:** a GCP that had no marks in
  the adjustment is no longer listed with a zero residual or counted in the
  GCP RMSE and its point count. Its residual comes from its own marks
  against the adjusted photos, it is marked as not held in the report and
  the GUI, and the log and the report name it.
- **Warnings when the adjustment makes things worse:** the log and the
  report warn when the check point RMSE after the adjustment is more than
  twice the one after georeferencing (and worse by more than 5 cm), when a
  focal length moves by more than 5 %, and when the last round stops at
  `max_iterations` before it converges.
- **Report details:** the calibration table calls its rows "aligned"
  (after the alignment, the start of the adjustment) and "adjusted"
  instead of "initial" and "final". "One camera for all photos" says yes
  when the photos come from one camera even if the setting is off. The
  processing parameters list the image pairs with verified matches next
  to the pairs that were matched.

## 1.24.2

Gaussian splats sized to the memory, and mesh textures with far fewer pages.

- **Splat training images from the memory budget:** `[splat] image_scale`
  now defaults to 0 (automatic), a long side of about 1600 pixels. When the
  training views would not fit in their share of the memory budget, the
  scale is lowered first (to a long side of 800 pixels at least) and then
  fewer images, spread evenly over the block, are used. The log says how
  many images at which size were chosen and why. A scale or image count set
  by hand is kept, and lowered only when it does not fit.
- **Views read once, from disk:** the training views are streamed to the
  trainer one at a time instead of being held twice in memory, so the
  warning to lower `image_scale` is gone.
- **Gaussian limit and retry on the GPU:** splitting and cloning stop at
  `[splat] max_gaussians` (0 = the number that fits in part of the free GPU
  memory). When the GPU runs out of memory, training starts again with
  images and a Gaussian limit 30 % smaller, at most twice, and the step
  fails with a clear message only after that.
- **Texture resolution from the ground resolution:** the new `[mesh]
  texel_size` sets the finest ground size of a texture pixel; 0 (default)
  takes the orthophoto resolution. Parts of the mesh seen from close or
  oblique photos are scaled down to it, so they no longer fill pages with
  detail finer than the rest of the model.
- **Tighter atlas:** a texture chart whose bounding box is mostly empty
  (long, winding or holed patches) is cut into compact pieces before
  packing, so the pages hold texture instead of empty box corners. The log
  and the metrics give the number of pieces and the atlas size in
  megapixels.
- **Faster 3D Tiles textures:** a tile's simplified texture scales only the
  region of each atlas page that its faces use, not the whole page.
- **Point limit message:** a point cloud thinned to `max_points` is logged
  as the setting's limit, not as a memory budget cut.

## 1.24.1

Fewer photos to look through when marking a point before the alignment.

- **Nearest photos only:** before the alignment, a point lists only the
  photos whose ground footprint can hold it, nearest first. When the photo
  tags give no usable height above the point or no gimbal angle, the 20
  nearest photos are listed instead of every photo; **All photos** still
  lists them all.
- **While the tags are read:** the photo list waits until the positions of
  the photos are read, instead of showing every photo unranked meanwhile.
- **Why a list is long:** a line above the photo list says how its photos
  were found, and why every photo is listed when the photo positions cannot
  place the point (no coordinate system, no GPS positions in the photos, no
  photo near the point, or a tie point without coordinates). It also says
  that a run started before any mark stops after the alignment for marking.

## 1.24.0

One adjustment of the whole block also when its alignment does not fit the memory.

- **Alignment in parts, joined into one model:** when aligning all photos of
  a block at once needs more memory than `[compute] max_memory_gb` allows,
  the SfM step aligns the block in overlapping parts, cut by the camera
  positions (in name order without positions), and joins them into one
  model by the photos they share. The camera centres of the shared photos
  and the tie points seen in them give the similarity between two parts,
  with outliers left out; a tie point both parts found at the same keypoint
  of a shared photo becomes one point, observed by the photos of both
  parts. The border shared by neighbouring parts widens when a part would
  share too few photos.
- **One adjustment and one report for every block size:** the joined model
  is georeferenced and adjusted as one block, on all control and check
  points together with their roles, and a run in parts takes its
  orientation from it as from a block aligned at once. The control and
  check points are no longer divided between parts, and the project report
  holds the accuracy of the whole block in every case.
- **Settings:** `[sfm] images_per_part` sets the photos aligned at once
  (0 = from the memory limit); `[compute] split = "off"` always aligns the
  whole block at once. `sfm/work/parts.json` lists the parts, the photos and
  tie points each was joined by and how well they agreed. A part that shares
  too few photos is kept as a further model and placed by its camera
  positions or control points.

## 1.23.3

One adjustment of the whole block when it runs in parts, one project report, and less disk use.

- **Whole block adjusted once:** when a block runs in parts and the alignment
  of the whole block fits the memory limit, the whole block is aligned,
  georeferenced and adjusted in one piece, on every control and check point
  together with their roles. The parts take their photos' orientation from
  it unchanged (`[sfm] oriented`) and start at the dense cloud, so every part
  has the same georeferencing. Before, each part was georeferenced and
  adjusted on its own, on the control points in its photos only. The
  progress shows the steps orient, split, submodels, merge and report. When
  even the alignment does not fit, the parts are aligned and adjusted on
  their own as before, and the log says so.
- **Project report:** a run in parts writes one quality report in
  `<workdir>/report/`, with the orientation and the accuracy of the whole
  block (every control and check point with its errors, RMSE of each group)
  and the merged products.
- **Working files removed:** the undistorted photos and depth maps of the
  dense step are removed once the step is done, also those left by an
  earlier run; after a failure or a cancel they stay, so the next run
  resumes. `[compute] keep_work = true` keeps them.
- **One exported cloud:** only the most complete point cloud (classified,
  else with ground points, else dense) is written as COPC or LAZ;
  `[cloud] export = "all"` writes every one. The merged cloud of a run in
  parts is kept in that file alone, without the LAS file it was written
  from, and the parts write no cloud files or reports of their own.
- **Merge skipped when nothing changed:** a run again in parts merges the
  rasters and the cloud only when a part's products or the settings changed.
- **Disk use in the log:** every run ends with the disk use of the work
  folder and its largest folders.
- **3D views in the installed application:** the graphics check runs in the
  installed Windows and macOS applications, which drew the 3D views on the
  processor after the check timed out.
- **Log:** the cloud step names the files it wrote, the merge logs the point
  cloud, and the adjustment log says whether the camera positions constrain
  it.

## 1.23.2

Control points that do not fit and a clearer georeferencing log.

- **Points that do not fit:** with four or more control points marked in
  two or more photos, every three points are fitted on their own and the
  largest set that agrees is kept; each point is then checked against the
  others. A point marked on another target, or under another point's name,
  is named: in red in the control points table with how far the others
  place it, in the line under the table, in the log, and as `gcp_check` in
  the georeferencing and adjustment reports. Without such a check, a
  7-parameter fit spreads the error of one wrong point over all points.
- **Predictions after the first mark:** once a point is marked in one
  photo, the other photos are predicted where the line of sight through
  that mark meets the aligned model, and the photo list is ranked again
  from there. The prediction no longer depends on the georeferencing or on
  the photo heights, so the next photos open on the same target.
- **Predictions:** the transform that places the surveyed points in the
  model after three or more marked points leaves out a point that does not
  fit the others.
- **Height offset before marking:** the line under the table says how far
  the model's ground lies above or below the surveyed heights when the model
  is placed with the photo GPS alone. The georeferencing report holds the
  value at each control point (`control_ground`): one value for all points
  is a height offset of the photo positions, values that change across the
  block a tilt or a bend.
- **Georeferencing log:** what placed the model (photo positions, control
  points or both), the number of photo positions used, their RMS and largest
  error in XY and Z, the scale, the error of each control and check point
  with its photo count and pixel error, and the ground height offset. The
  control step logs the number of points by role and the marks; a run with
  fewer than three marked control points says so.
- **Coordinate system from the file name:** an EPSG code in the name of the
  control points file (`EPSG4326`, `epsg_32635`, `EPSG:5254`) is offered
  first when the points fit it, and the log warns when the file is read in
  another system.
- **Windows:** a result file that another program (a virus scanner, a
  search indexer) holds open for a moment right after it is written no
  longer stops the run with "Access is denied"; the write is tried again.

## 1.23.1

Control point files, runs that stop late and marking the control points.

- **Column names:** the points file is read by the names in its first row,
  in any order and case: `name`, `label`, `id`, `point`, `gcp` for the name;
  `x`, `easting`, `east`, `e`; `y`, `northing`, `north`, `n`; `z`, `height`,
  `elevation`, `h`, `alt`; `lat`, `latitude`; `lon`, `long`, `longitude`;
  accuracy and role columns likewise. Units in the names (`X [m]`, `Z_m`)
  are ignored.
- **Any layout:** commas, semicolons, tabs or spaces between the columns, a
  decimal comma, a byte order mark, Windows line ends and 8-bit Windows
  text are read. A file without a header row is read as `name, x, y, z`
  (or `x, y, z`).
- **Degrees or metres:** latitude and longitude columns give geographic
  points (latitude, longitude, height; WGS 84 unless the file's system is
  geographic). When such columns hold projected values, the values are
  used as easting and northing and the log warns. Projected values with a
  geographic system set are an error.
- **Column picker:** when the names cannot be matched, the control points
  page and the new project wizard show the first rows of the file and ask
  which column holds the name and each coordinate. The choice is kept as
  `[control] columns`.
- **Checks before the run:** photo positions, control points, scale
  observations and GNSS files are read before the first step; a run with a
  file it cannot use stops at once and lists every problem
  (`Project.check_inputs`). The control points error names the columns it
  found and the names it accepts.
- **No second alignment in parts:** when the whole block is aligned (for
  example after the run stopped for marking the control points), a run in
  parts gives each part its photos' poses, cameras and tie points from that
  alignment (`[sfm] from_model`) instead of aligning each part again. A
  change to the control points file never invalidates the alignment.
- **Features and matches kept:** when the alignment runs again with the same
  photos and settings (after a cancel, a failed mapper or a failed later
  step), the features and the matches of the last run are reused; a changed
  photo or feature setting extracts again, a changed pair list matches
  again.
- **Mapper progress in the log:** the global mapper's steps (relative
  poses, rotation averaging, track establishment, global positioning, each
  bundle adjustment round, retriangulation) and the time each took are
  logged as they happen; the incremental mapper logs the number of
  registered photos.
- **GPU solvers:** with a usable GPU, global positioning and bundle
  adjustment ask COLMAP for its GPU solvers (`[sfm] use_gpu`); when the
  COLMAP build has none, the log says once that these steps run on the CPU.
- **One piece or parts:** the log says whether the block runs in one piece
  or in parts and why (photos, estimated memory and the limit). A run that
  stops for marking the control points aligns the whole block in one piece
  and says that the later steps run in parts.
- Earlier alignments stay up to date after the upgrade: the new settings
  are left out of the step fingerprints while they keep their defaults.
- **Expected area while marking:** the predicted position of a control
  point shows as a dashed cross with a shaded circle sized from the
  accuracy of the prediction (photo GPS, measured offsets or the marks), and
  the photo opens zoomed on the whole area.
- **Height offset before the first mark:** the height of the aligned model's
  ground around the control points gives the vertical offset between the
  photo GPS heights and the survey, and the predictions are corrected by it.
- **Better predictions with each marked point:** points marked in two
  photos give the offset of the model; three or more give a similarity
  (offset, rotation, scale) for the remaining points.
- **Line of sight after one mark:** the other photos show the line through
  the first mark on which the point lies.
- **Mark check:** each mark is compared with the prediction made without
  it. The photo list shows the error of each mark in pixels and flags a mark
  that disagrees with the others; the points table shows which point has
  one.
- **Overview:** a small view of the whole photo in the corner of the marking
  view frames the part in view; a click moves there (O hides it).

## 1.23.0

Seamline editing for the orthomosaic.

- **Source map:** the orthomosaic step also writes `ortho_sources.tif`, the
  number of the photo each cell comes from on the orthomosaic grid, with the
  photo names in `ortho_sources.json`. The borders between photos are the
  seamlines.
- **Source edits:** a polygon and a photo; inside the polygon only that
  photo colours the orthomosaic. Cells the photo does not see, out of its
  frame or hidden by the surface model, keep the usual choice, so an edit
  leaves no holes. A later edit wins where edits overlap.
- **Kept in the project:** the edits are a GeoJSON polygon layer beside
  `topolux.toml` (`[ortho] edits`, default `ortho_edits.geojson`), in the
  project's coordinate system, so every later run keeps them and a GIS can
  read them.
- **Only the changed tiles:** when only the edits change, the next run
  rebuilds the orthomosaic tiles the changed or removed edits touch and
  copies the others from the last result; the result equals a full rebuild.
  Any other change rebuilds everything with the edits.
- **Map page:** a **Seamlines** panel draws the seams over the orthomosaic,
  can tint each photo's area, names the photo under the cursor, lets you
  draw an area and pick its photo from the photos that see it (nearest to
  their centre first), lists and removes edits, and updates the orthomosaic.
- **`topolux seams`:** `photos`, `add` (corners or a vector file), `list`,
  `remove`, `clear` and `apply`. From Python: `Project.photos_at`,
  `Project.source_photo_at`, `Project.add_source_edit`,
  `Project.remove_source_edit`, `Project.source_edits` and
  `Project.set_source_edits`; `topolux.raster.seams` for the files.
- The orthomosaic step's memory estimate includes the source map and the
  edit pass, so tiles stay within the memory budget.
- The control points screenshot in the documentation shows the current page.
- Documentation: `docs/seamlines.md`.

## 1.22.0

glTF and OGC 3D Tiles: the textured mesh and the point cloud for web maps,
3D viewers and game engines.

- **`mesh.glb`:** the whole textured mesh as one glTF 2.0 binary file (y up,
  around the centre of the mesh, unlit materials, the original atlas pages
  embedded). The coordinate system and the true coordinates of the file's
  origin are kept in `asset.extras`.
- **Mesh as 3D Tiles 1.1:** the mesh is cut into tiles of about
  `faces_per_tile` faces; every level above the last holds a simplified copy
  (vertex clustering on one grid per level, so neighbouring tiles meet) with
  `REPLACE` refinement and geometric errors from the clustering cell. Each
  tile gets its own texture, cut from the atlas and packed again, at full
  resolution in the last level and on one page above.
- **Point cloud as 3D Tiles 1.1:** the octree of the 3D view, with `ADD`
  refinement, so every point is written once, with colour and class
  (`_CLASSIFICATION`). The classified cloud is used when there is one
  (`cloud_source`).
- **Exact placement:** every vertex and point goes from the project's
  coordinate system to latitude, longitude and ellipsoidal height, then to
  ECEF and one local east-north-up frame per tileset placed by the root
  transform; projection scale, grid convergence, Earth curvature and the
  geoid of a compound system are all taken into account. Without a
  coordinate system that can be placed on the Earth only `mesh.glb` is
  written.
- **New `tiles3d` step** after the mesh and the point clouds, with a
  `[tiles3d]` section (`glb`, `mesh`, `cloud`, `cloud_source`,
  `faces_per_tile`, `page_size`, `jpeg_quality`); changing it never repeats
  earlier steps. Shown on the processing page, in the settings and in the
  outputs list of the desktop interface.
- **`topolux tiles`:** the same files for a project, or for any OBJ mesh and
  LAS or LAZ cloud with `--crs`. From Python: `topolux.export.web.export`.
- Tiles of one level are written in parallel; atlas pages kept in memory stay
  within a share of the memory budget.
- Output checked with the Khronos glTF validator and the 3D Tiles validator
  (no errors, no warnings).
- Documentation: `docs/web3d.md`.

Control points in the desktop interface:

- The points table shows X, Y and Z; names and coordinates are edited in
  place (a comma works as the decimal mark), and a renamed point keeps its
  marks.
- **New control point…** types in a surveyed point by hand (name, role,
  coordinates, accuracies); **Edit point…** changes every field, and gives a
  tie point coordinates to make it a control point; **Remove point…** asks
  first.
- A line above the photo says what a click does for the selected point and
  photo (mark it, move the mark, or mark a tie point), and tie points are
  set apart in the table.
- `MarkingSession.add_point` and `MarkingSession.edit_point` for the same
  from Python.

## 1.21.0

Scenarios: ready project setups for kinds of work, built in or saved by the
user.

- **Eleven built-in scenarios:** orthophoto and map, topographic survey,
  nadir and oblique, volume calculation, corridor, buildings and heritage,
  interior, facade and structure inspection, close-range object, agriculture
  (multispectral) and thermal. Each sets the kind of project, the quality,
  the steps that run and the settings that suit the work, and lists what to
  bring or do for good results.
- **Your own scenarios:** **Save as scenario…** on the project page or
  `topolux scenarios save` keeps a project's kind, quality and changed
  processing settings as a TOML file in the user's scenario folder
  (`TOPOLUX_SCENARIOS` points to another, such as a shared folder). Files,
  folders, coordinate systems and control points of a project are never
  part of a scenario. Scenario files can be imported, shared and edited by
  hand; options unknown to the running version are left out with a warning.
- **New project wizard:** the first step is the scenario; **Automatic** keeps
  the kind of project suggested from the photos. The scenario sets the kind,
  quality and outputs of the following pages, and the wizard says when the
  photos look like another kind of project.
- **Project page:** a Scenario card to apply a scenario, see how many
  settings were changed since, apply it again, save the project as a scenario
  or import one.
- **Command line:** `topolux init --scenario <key|name|file>` writes the
  starter project file for a scenario with its comments kept;
  `topolux scenarios` lists, shows, imports and saves scenarios.
- **Python:** `topolux.scenarios` (`apply`, `changes`, `from_config`, `read`,
  `save`, `find`).
- `[project] scenario` records the scenario of a project; it is a label and
  does not change stage fingerprints.
- Documentation: `docs/scenarios.md`.

## 1.20.1

Surface model area without a processing area.

- **Area around the photos:** when no `[project] boundary` is drawn, the DSM
  (and the DTM and orthomosaic on its grid) covers the outline of the camera
  positions widened by the camera height above the ground, a quarter of the
  block's size and the reach of the tie points. Points far outside it, such
  as the horizon and distant land seen in oblique or ground photos, no longer
  stretch the grid. `[dsm] area = "points"` keeps covering every point.
- **Sparse edge points left out:** inside the area the grid box is cut to
  where the points are dense, so a few scattered points at the edges do not
  widen it.
- **No stop on grid size:** a DSM or DTM grid that would be larger than
  2 billion cells is made at the next coarser resolution that fits, with a
  warning, instead of ending the run with an error.
- **Report:** the quality report lists the DSM area used, how far it was
  widened around the photos, the share of points outside it and, when the
  grid was coarsened, the resolution that was asked for.

## 1.20.0

Large data: one memory budget for every step, blocks of any size in one run,
dense matching on the GPU, streamable point clouds, mixed photo sets and
fast 3D views.

- **Memory budget:** `[compute] max_memory_gb` (or `TOPOLUX_MAX_MEMORY_GB`),
  by default 75 % of the memory available to Topolux, including container
  and job limits. Raster bands and tiles, chunks of points and SGM pairs are
  sized from it, parallel steps share it, a step that runs out of memory runs
  again in smaller pieces, and each step hands its memory back when it ends.
  Point clouds are read in chunks and sorted into tiles on disk, large grids
  go to file-backed arrays, so DSM, DTM, classification, LAS writing,
  orthomosaic, contours, volumes and GeoTIFF writing give the same result
  under any budget. Developer rules are in `docs/memory.md`.
- **Blocks in parts:** `[compute] split = "auto"` estimates the peak memory of
  the block and, when it is above the budget, splits it into overlapping
  parts, processes them one after another and merges their products in one
  `topolux run`. Loading a saved model no longer grows with photos times
  observations.
- **Census SGM on the GPU:** with an NVIDIA GPU the SGM engine matches with
  its own CUDA census matcher (`[dense] sgm_matcher`), and falls back to the
  CPU when there is no GPU or a pair does not fit.
- **COPC and LAZ:** `[cloud] formats` writes Cloud Optimized Point Clouds and
  LAZ next to the LAS files. LAS 1.0 to 1.4 with point formats 0 to 10 and
  LAZ are read piece by piece.
- **Every aligned part kept:** all models of the alignment are kept and
  listed (`sfm/models.json`). Further models are joined to the main one
  through three or more shared control, check or tie point marks, or placed
  in the CRS on their own from their control points or camera positions, so
  ground photos with control points on facades join an RTK flight in the same
  datum. Joins and left-out photos are reported in `georef/accuracy.json`.
- **Pairing for mixed sets:** besides positions, photos are paired by visual
  words learned from their SIFT features, in shooting order within each
  folder, and by bridge pairs between photos with and without positions.
  Photos under non-ASCII folder or file names are linked under plain names
  for COLMAP.
- **Point cloud comparison:** `topolux compare` measures a cloud against a
  reference (PLY, LAS or LAZ) with nearest point (C2C) or M3C2 with a level of
  detection, in tiles sized from the budget, and writes a coloured PLY with
  the distances and a JSON summary.
- **Fast 3D views:** the 3D view sorts a cloud once into an octree kept in
  `.topolux-view/` and reads its nodes from disk within a point budget; the
  3D drawing tab draws a simplified mesh above a face budget and while the
  view moves. Both draw with OpenGL 3.3 when it works and on the processor
  otherwise (`TOPOLUX_RENDERER`). Picking, measuring and snapping use the
  full cloud and mesh. **View settings** chooses the renderer, detail, point
  and face budgets, shading, texture and graphics memory; the defaults are
  the fastest settings.
- Documentation: `docs/large-data.md`, `docs/memory.md`,
  `docs/mixed-photos.md`, `docs/compare.md`, `docs/viewing.md`.

## 1.19.1

Fixes from the first field tests: photos in several folders, a stop for
marking the control points, and the terrain model on large surfaces.

- **Several photo folders:** `[project] extra_images` (the **Photo folders**
  card on the Project page, `topolux init --more-images`) adds the folders
  of another flight or camera to the project; **Include sub folders**
  (`recursive`) searches their sub folders too. RTK/PPK event files are
  matched to the photos of their own folder.
- **Copies counted once:** a photo found in two folders, such as DJI
  `images` and `output` with edited EXIF, is used once (the copy with a
  position is kept). The picture data is compared, not the tags; the
  skipped copies are listed (`skip_copies`).
- **Stop for the control points:** with control or check points that are
  not marked yet, processing stops after the alignment and
  georeferencing; mark them on the aligned model and **Continue
  processing** adjusts the model on the marks and runs the rest without
  aligning again. `[control] pause = "never"` and `topolux run --no-pause`
  run everything at once.
- **Terrain model memory:** the DTM was built with whole-grid coordinate
  arrays in double precision, which needed several GB on a fine DSM
  (5.6 GB per array for a 755 million cell grid). It is now built in bands
  of rows into a file-backed grid, so its memory no longer grows with the
  surface size, and the result is the same.
- Projects made with 1.19.0 are not processed again after the update: the
  new settings count only when they are changed.

## 1.19.0

Semi-automatic building extraction: Topolux draws building candidates and
the operator accepts, corrects or rejects them.

- **Footprints:** areas 2.5 m above the DTM, trees taken out with the
  point classes (or the roughness of the DSM), traced without cutting the
  corners, simplified, squared and fitted back to the traced boundary.
- **Walls instead of eaves:** vertical planes in the facade points from
  oblique photos move each edge from the roof outline onto its wall, and
  set the building's main direction. Edges without facade points keep the
  roof outline and are listed.
- **Roofs and LOD2:** roof planes as flat, shed, gable or hip roofs, kept
  only when the roof points fit; other roofs become LOD1 blocks and say
  so. Each candidate is a closed solid with outward faces: ground, walls up
  to the roof line, roof cut at the walls.
- **Review:** candidates with a score in `<workdir>/extract/candidates.json`;
  accepted ones go to the building layer (BUILDING or BINA), rejected ones
  are kept so a new search leaves them out.
- **Output:** CityJSON 2.0 (LOD 2.2 solids with surface types and EPSG),
  OBJ and 3D DXF (3DFACE on LOD2_ROOF, LOD2_WALL, LOD2_GROUND).
- **Command line, Python, interface:** `topolux extract` (buildings, list,
  accept, reject, export), `Project.extract_buildings`, `accept_buildings`,
  `reject_buildings`, `export_buildings`, and a **Buildings** tab on the 3D
  drawing page, in Turkish and English.
- **Compiled core:** plane segmentation by region growing (normals from
  neighbours within a radius, growth by normal angle and distance to the
  plane), with a NumPy twin that gives the same labels and planes.
- **Accuracy:** on a synthetic town with 0.6 m eaves and facade points,
  every building is found and the tree is left out; corners on the walls
  are within 5 mm (0.85 m on the roof outline), areas within 0.5%, eave
  and ridge heights within 5 cm, solid volumes within 1%.

## 1.18.0

Drawing in 3D on the textured mesh and on the oblique photos, for cadastre
renewal and building surveys in place of stereo plotting.

- **Mesh viewer:** the **3D drawing** page shows the textured mesh, turned,
  moved and zoomed with the mouse. It is drawn in software by the compiled
  core (no graphics card or OpenGL needed): about 0.2 s per picture for a
  mesh of one million faces, half resolution while moving. Large meshes
  open in part: the processing area, the current view, or a box or polygon
  from the command line and Python.
- **Drawing on the mesh and the photos:** clicks on the mesh, or on any
  photo, are cut with the mesh into 3D points (lens distortion and rolling
  shutter of the adjusted camera included). The photos that see the point
  are listed best first, with a hidden-point check, and show the shape
  drawn so far.
- **Snapping:** to drawn vertices, to mesh corners visible from the eye
  and to drawn and mesh feature edges, within 10 pixels.
- **Building tools:** right-angle and parallel lock, a three-click
  rectangle, square corners on finish, shared walls between neighbouring
  buildings, and heights from the mesh, the DSM or the DTM.
- **Cadastre layers:** buildings, parcels, walls, fences, roads and points
  in Turkish (BINA, PARSEL, DUVAR, CIT, YOL, NOKTA) or English, with their
  attributes; written in 3D to DXF and GeoPackage with the other vector
  layers.
- **Command line and Python:** `topolux draw` (template, pick, views,
  render, add, rect) and `Project.pick`, `views`, `draw`,
  `add_cadastre_layers` and `mesh_index`.
- **Compiled core:** bounding volume hierarchy for ray casting and snap
  queries, and the mesh renderer, each with a NumPy twin and tests that
  compare the two.
- **Accuracy:** on the synthetic town, roof corners picked in oblique
  photos with half-pixel click errors are 6 mm off on average and 9 mm at
  most; with snapping the mesh corner is taken exactly. The sample survey
  now writes its true building corners (`truth/buildings.json`).

## 1.17.0

Oblique and multi-camera blocks, including low oblique and high nadir flights
in one adjustment.

- **Camera rigs:** five-camera oblique heads are adjusted as rigs. The photos
  of one moment share one pose, and each camera's rotation and offset
  against the reference camera are unknowns shared by all frames (or held
  fixed, or given priors). Solved in the compiled core and its NumPy twin.
  Rigs are found by themselves when each camera writes into its own sub
  folder and the photos of one moment share a file name or capture time.
- **Presets:** `oblique-5x45` and `oblique-5x30` five-camera heads;
  `dji-p1-smart-oblique` and `dji-m3e-oblique` for a single camera turned
  by the gimbal (oblique handling, no rig). `topolux rigs` lists them;
  `[rig]` settings, `topolux run --rig` and `--rig-preset`.
- **Mixed flying heights:** with a preset, folders that are not cameras of
  the head (a second, high nadir flight, say) stay single photos in the same
  block, so a 150 m oblique flight and a 400 m nadir flight are adjusted
  together.
- **Direction-aware matching:** photo pairs come from where each camera
  looks (the centre of its ground footprint), not only where it is; photos
  of a rig frame are paired with the nearest frames.
- **Manual tie points:** **New tie point** on the Points page adds points
  without coordinates (role `mtp`) to tie photos where automatic matching
  is weak; the report lists their photos, errors and coordinates.
- **Dense matching:** `auto` picks `hybrid` for mixed nadir and oblique
  blocks with a CUDA build of COLMAP: SGM for the vertical photos,
  PatchMatch for the tilted ones, one cloud. SGM no longer pairs photos
  whose viewing directions differ by more than 45 degrees or whose ground
  distances differ by more than 1.5 times.
- **Textured 3D mesh for oblique blocks:** `[mesh] backend = "auto"` (new
  default) builds the full 3D Poisson surface when a fifth or more of the
  photos look obliquely, and the DSM mesh for nadir flights.
- **Report:** camera rig section (rotations, offsets and their standard
  deviations, spread before the rig), manual tie points, and the rig and
  hybrid dense settings in the processing parameters.
- **Desktop interface:** camera rig settings with the presets to pick from,
  in Turkish and English.
- **Sample:** `topolux sample --rig` renders a five-camera head over a small
  town; `--high-nadir 100` adds a nadir flight at 100 m.

## 1.16.1

Quality report: coordinate system and processing parameters.

- **Coordinate system:** the report and the PDF name the system of the
  products under the title and give its EPSG code, horizontal datum,
  ellipsoid, projection with central meridian, scale factor and false
  easting, axis units and heights (ellipsoidal, or the vertical datum and
  the geoid transformation of a compound system). The systems of the photo
  positions, the control point file and each product are listed.
- **Zone check:** a warning when the photos lie outside the area of use of
  the chosen system, such as a Transverse Mercator zone whose central
  meridian is far from the block, naming a meridian that fits. Nothing is
  changed automatically.
- **Geoid check:** a warning when a compound system was chosen but PROJ had
  no geoid grid, so the heights stayed ellipsoidal.
- **Processing parameters:** the settings the run used, grouped by step:
  camera positions, control points, matching and alignment, bundle
  adjustment, dense matching, DSM, DTM, orthomosaic, contours and mesh.
- **Software versions:** Topolux, COLMAP, PROJ and the main libraries.

## 1.16.0

Rolling shutter correction for drone cameras that read the sensor out row
by row.

- **Bundle adjustment:** for each photo of a rolling shutter camera, the
  velocity and turn rate during the readout are solved with the position and
  orientation; every tie point uses the camera of its own image row. Solved
  in the compiled core and its NumPy twin, which give the same result.
- **Camera table with sources:** readout times of the DJI Phantom 3 and 4,
  Inspire 1 (X3, X5), Phantom 2 Vision+, Mavic 2 Pro, Mavic 3 and GoPro
  Hero 4; Phantom 4 Pro and RTK, Zenmuse P1, Mavic 3 Enterprise and the eBee
  camera are listed as mechanical or global shutters. `topolux shutter`
  prints the table.
- **Settings:** `[adjust] rolling_shutter` (`auto` by default: known rolling
  shutter cameras are corrected, others are not) and `readout_ms` for a
  camera that is not in the table; `topolux run --rolling-shutter` and
  `--readout-ms`; both under Bundle adjustment in the desktop interface.
- **Flight speed:** taken from the DJI flight speed in the photo metadata,
  else from the photo times and camera positions, else from the model.
  Photos without a speed are left uncorrected.
- **Same model downstream:** orthophoto and true orthophoto (compiled and
  NumPy kernels), check point and GCP triangulation, and the predicted target
  positions in GCP marking. Dense matching uses the corrected orientations,
  and the report states the image shift that remains there.
- **Quality report and PDF:** a Rolling shutter part with the readout time of
  each camera, the photos corrected, the speed and its source, and the image
  shift caused by the motion.
- **Control point triangulation** is better conditioned (centred and scaled
  before solving, then refined), which also helps without a rolling shutter.
- **Sample:** `topolux sample --rolling-shutter` renders the survey row by
  row from a moving DJI FC330.
- New page `docs/rolling-shutter.md`.

Checked on synthetic data: on blocks flown at 10 m/s with cross wind, check
point RMSE drops from 4 to 5 cm to 1.2 to 2 cm with the correction and the
focal length stays unbiased; on a hovering block it does not change by more
than 0.5 cm. On the rolling shutter sample the check point error is 0.7 cm
with the correction and 41.5 cm without.

## 1.15.0

Vector digitizing: point, line and polygon layers on the orthomosaic, with
attributes, and index statistics and application maps for multispectral
projects.

- **Layers with attributes** kept with the project
  (`topolux_out/vectors/layers.json`): points, lines or polygons, a colour
  and typed fields (text, whole number, decimal number) per layer. Vertices
  can take their height from the DSM or DTM, and lines can follow the ground
  between vertices, so shapes are saved in 3D.
- **Map page:** a **Digitize** panel. Make a layer, draw on the map, snap
  to the vertices and edges of every layer, choose a shape by clicking it,
  drag, add and remove vertices, and type values into the attribute table.
  Drawn layers stay on the map while measuring.
- **Files:** export to GeoPackage, Shapefile, GeoJSON and DXF (one DXF layer
  per Topolux layer in its colour, 3D polylines when the shapes have
  heights); import from GeoPackage, GeoJSON, KML/KMZ, DXF and Shapefile with
  coordinate conversion. Shapefiles are written and read without new
  dependencies.
- **Statistics per polygon:** count, area, area with data, mean, standard
  deviation, lowest, highest and median of an index map, reflectance band,
  temperature or height model inside each polygon, holes and cells without
  data left out; they can be saved in the attribute table.
- **Application maps:** square cells over field polygons, zones by mean
  index (equal areas or equal index ranges) and a rate per zone; the area,
  mean index and total amount of each zone; written to Shapefile, GeoPackage,
  GeoJSON or DXF (one coloured layer per zone) and shown on the map coloured
  by zone.
- **Command line:** `topolux vector` with `layers`, `new`, `add`, `import`,
  `export`, `delete`, `stats` and `rx`.
- **Python:** `Project.vectors()`, `add_vector`, `import_vectors`,
  `export_vectors`, `vector_stats`, `prescription_map` and
  `index_rasters`; `topolux.digitize` works on any GeoTIFF without a
  project.
- New page `docs/digitize.md`.

Checked on synthetic data: every format is written and read back with the
same shapes and attributes, DXF layers and colours are checked with ezdxf,
and polygon statistics and application map zones match values computed by
hand.

## 1.14.0

Measuring tools on the DSM and DTM, on the map, in the command line and in
Python.

- **`topolux measure`** with six tools: `point` (X, Y and both model
  heights), `distance` (horizontal and 3D length, height difference, slope,
  length along the surface), `area` (horizontal and surface area, perimeter,
  lowest, highest and mean height), `profile` (both models along a line,
  climb and descent), `sections` (cross-sections at a fixed interval along an
  axis, the area between DSM and DTM in each and the volume between them)
  and `volume` (the engine of `topolux volume`). Coordinates on the command
  line or shapes from a GeoPackage, GeoJSON, KML/KMZ or DXF file.
- **Cross-sections to DXF:** the axis, station lines with chainage labels
  and the sections as 3D polylines at their real place, plus a second
  drawing with the sections laid out flat for printing. Profiles and
  sections also go to CSV.
- **Saved measurements** in `topolux_out/measure/measurements.json`:
  `topolux measure list`, `delete` and `export` to GeoPackage (point, line
  and polygon layers with the figures as fields), CSV with WKT, GeoJSON or
  DXF.
- **Map page:** a **Measure** panel with the six tools. Click corners on the
  map, double-click or Enter to finish; the figures, a profile or section
  chart and the saved list show beside the map, and saved measurements are
  drawn on it. Volume takes the same bases as the volume command.
- **3D view:** **Measure distance** picks points on the cloud and shows the
  3D length, horizontal length and height difference; the result can be
  saved with the project.
- **Python:** `Project.measure(kind, coords, ...)`, `Project.measurements()`
  and `Project.export_measurements(path)`; `topolux.measure` works on any
  height model without a project.
- Heights between cells are interpolated bilinearly, and cells without data
  are left out and reported.
- New page `docs/measure.md`.

Checked on analytic surfaces: lengths, areas and surface areas on planes and
a dome, profile climb and descent, section areas and volumes between two
parallel planes come out as computed by hand.

## 1.13.0

A quality report with the content of a Pix4D report, also as a PDF.

- **Overlap map after alignment.** Every aligned photo is projected onto the
  DSM with the orthomosaic kernel (hidden ground included) and the photos
  seeing each spot are counted: red 1, orange 2, yellow 3 or 4, green 5 or
  more. Median, share of the area with five or more photos, and a warning
  when that share is under half. Saved as `report/overlap.png`, `.npy` and
  `.json`; `[report] overlap_cell_m` sets the cell.
- **Per photo counts:** keypoints, verified matches and matched photos from
  the COLMAP database, and 3D tie points.
- **Reprojection errors:** a histogram of the tie point residuals and, per
  camera, the mean residual vectors in a grid over the sensor, to spot a
  lens model that does not fit.
- **Camera calibration with standard deviations.** Initial and adjusted
  values of focal length, principal point and distortion with their
  standard deviations and sigma0, from the inverse normal matrix of the
  bundle adjustment. Correlations above 0.9 are listed; a focal length
  strongly correlated with another parameter is a warning.
- **Camera position and orientation uncertainty** (X, Y, Z in metres,
  rotations in degrees) per camera when positions or control points fix the
  datum. Computed in the compiled core, with a NumPy twin: dense for blocks
  up to `[adjust] dense_max_dim` parameters (every camera), iterative and in
  parallel for larger ones (24 sampled cameras, about 10 s for 900 photos on
  four cores). `[adjust] precision` turns it off.
- **Control point vector map:** horizontal residual arrows and vertical
  bars of every control and check point.
- **PDF report** (`report/report.pdf`) with the same content, made with
  ReportLab (BSD, installed with Topolux). `[report] pdf` turns it off. The
  Results page of the desktop window has an **Open PDF report** button.
- The photo check summary of 1.12.0 is in both reports.
- New page `docs/report.md`.

Checked on a synthetic nadir flight with 75 % forward and 65 % side overlap:
the overlap map gives 11.7 photos per spot in the middle of the block against
11.4 from the flight plan, with the compiled core and with NumPy. On a
simulated block with 0.3 px image noise sigma0 comes out at 0.30 px and the true focal length
error lies inside the reported standard deviation; the iterative and dense
solutions agree to 1e-9.

## 1.12.0

Photo check before processing: problem photos are found before hours are
spent on them.

- **`topolux check`** and a new `check` step list, for every photo:
  - **blur**, by comparing the fine detail of the ground with the next two
    overlapping photos (matched with a shift predicted from GPS and gimbal),
    in four directions, so motion blur along the flight line is found and a
    darker exposure is not taken for blur;
  - **exposure**: clipped white or black pixels, and brightness against the
    neighbouring photos in EV;
  - **copies**: the same file twice, or a near-identical photo while hovering;
  - **metadata**: missing GPS, another camera or zoom, long pauses, photos
    taken near the ground at take-off or landing, stray positions.
- **Overlap estimate** from GPS, height and gimbal: forward and side overlap
  per photo, a coverage map (`check/coverage.png`) with the number of photos
  seeing each spot, coverage gaps, and the ground sampling distance.
- **Leaving photos out.** Nothing is removed by itself. `[project] exclude`
  lists the photos left out; `topolux check --exclude`,
  `Project.exclude()` and the boxes on the new Photo check card of the
  desktop window write it, keeping the rest of the settings file. Leaving
  photos out does not count as a change of the other settings.
- The report has a new "Photo check" section with the coverage map and the
  photos with warnings.
- Settings in `[check]`: `min_sharpness` (0.5), `max_clipped`,
  `max_exposure_ev`, `min_forward_overlap`, `min_side_overlap`,
  `flight_height`. See `docs/check.md`.
- Pixel results are cached in `check/pixels.json`; a check of 26 photos of
  1200 x 900 takes about a second.

Checked on the synthetic survey with added damage (Gaussian and motion
blur, overexposure, a dark photo, a copy, a photo without GPS, a missing
photo): each damaged photo is flagged with the right warning and the clean
survey gives no warnings. Forward and side overlap come out at 75 % and 65 %
as flown.

## 1.11.0

Contour lines, cut and fill volumes, and a processing area. First step of the
new roadmap toward the remaining survey tools.

- **Contour lines.** A new `contours` step traces them on the terrain model
  (or the DSM) and writes `contours/contours.gpkg` (3D lines with
  `elevation` and `type`) and `contours/contours.dxf` (layers
  `CONTOUR_MAJOR` and `CONTOUR_MINOR`), plus a preview. The interval is
  picked from the height range (0.5, 1, 2, 5 m, ...) unless
  `[contours] interval` sets it, every fifth line is a major line, and the
  lines are traced on block means as large as the interval so they follow
  the ground and not every stone. Smoothing is available and off by default,
  since it moves the lines off the surface.
- **Volumes.** `topolux volume piles.gpkg` gives cut, fill, net volume, area
  and an error bound for each polygon of a GeoPackage, GeoJSON, KML/KMZ or
  DXF file. The base is a surface through the polygon's corners (default),
  the lowest or mean height on the boundary, a fixed height, or a second
  surface, such as the DSM of an earlier flight, for the change between two
  dates. Also as `Project.volume()` in Python and as a Volume card on the
  Results page of the desktop window.
- **Processing area.** `[project] boundary` names a polygon file; the dense
  cloud, DSM, DTM, orthomosaic, mesh and contour lines are cut to it. All
  photos are still aligned together, and drawing or changing the area does
  not redo the alignment.
- GeoPackage files are written and read with Python's own SQLite, with no
  GDAL needed. DXF goes through ezdxf (MIT), which is installed with
  Topolux; nothing has to be set up by hand.
- Contour tracing (marching squares), the polygon cell mask and the
  point-in-polygon test run in the C++ core, with NumPy versions that the
  tests compare against.

Checked on synthetic surfaces with known answers: a cone on sloping ground
and a pyramid give volumes within 0.01 % of the exact value, the change
between two cones within 0.001 %, and contour lines on an inclined plane lie
on the plane to within 0.0001 of a cell.

## 1.10.0

Faster processing after the camera alignment, with the same results.

- Steps that do not need each other's results now run at the same time: the
  3D mesh, the orthomosaic and the ground filter start together once the
  surface model is ready, and the point classification starts as soon as the
  ground filter ends. `[compute] parallel_stages` (3 by default) sets how many
  run together; 1 restores the old order. The progress view shows each
  running step as before.
- SGM dense matching works on three image pairs at the same time and keeps
  the next images loading in the background. The pairs are still fused in a
  fixed order, so the point cloud is the same on every run.
- The preview images in the report and the app are saved without the slow
  PNG optimisation (about 3.5 s down to 0.4 s for a 3000 x 1700 preview).
- The texture step skips faces that a photo cannot improve.
- `topolux run` ends with the time of every step that ran, slowest first, and
  the total.

On a synthetic nadir block of 50 images (3000 x 2000 px) on a 4-core CPU
without a GPU, the steps after the camera alignment went from 35.7 s to
21 s, and dense matching from 9.0 s to 4.3 s, with the same 2,179,452
points. The camera alignment itself (COLMAP feature extraction and
matching, 76 s of 117 s here) is unchanged: it already uses every core and
the GPU when there is one, and making it faster would mean smaller images or
fewer features, which costs accuracy.

The release files no longer wait for every platform. Each build (the
one-click installers, the Python wheels and the PRIDE PPP-AR tools) puts its
own files on the GitHub release as soon as they pass their tests, so a
platform that is late or cancelled (GitHub sometimes has no macOS machine
free) does not hold back the Windows and Linux downloads. The files of a
released tag can also be built and attached again by hand, with the tag as
the input of the workflow.

## 1.9.2

A missing module for Gaussian splatting, and Python wheels for Windows again.

- Splatting stopped at its first step with "No module named 'packaging'":
  gsplat's CUDA loader needs the `packaging` module but does not ask for it.
  Topolux now installs it, and an existing splatting Python from 1.9.1 gets it
  added on its next use (a small download, not the 3 GB again).
- The install check and the trainer now load gsplat's prebuilt CUDA code
  itself, so a broken install is reported at once with the way to fix it
  (`topolux setup splat --force`) instead of failing during training.
- The Windows wheels were not published since 1.4.0: making the sample
  images crashed or hung Python 3.10 (numpy 2.2), because its OpenBLAS fails
  when several threads multiply matrices at once. The sample renderer no
  longer multiplies matrices in its threads, and the Windows wheels for
  Python 3.10 to 3.13 pass their tests again. The one-click installers were
  not affected.

## 1.9.1

Video frames with spaces in their names, and Gaussian splatting with nothing
to install.

- Frames taken from a video are named after the video with spaces and other
  special characters replaced (`WhatsApp Video 2026-12-14 at 17.19.17.mp4`
  gives `video_WhatsApp_Video_2026-12-14_at_17.19.17`). Before, COLMAP read
  the pair list up to the first space, found no matches and stopped with
  "empty pose graph".
- Photos whose names have spaces are matched too: their names are swapped for
  stand-ins while COLMAP imports the pairs, then restored.
- When no two images match, the run stops with a clear message (the images
  need to overlap, be sharp and show texture) instead of a COLMAP error later.
- Gaussian splatting installs itself: on Windows and Linux (x86-64) the first
  project with splatting turned on downloads a Python of its own with
  PyTorch 2.4.1 (CUDA 12.4) and gsplat 1.5.3 into the Topolux data folder
  (about 3 GB) and trains there as a separate program, with progress and
  cancel as before. It checks for an NVIDIA GPU and a new enough driver first
  and says what is missing. PyTorch and gsplat in Topolux's own Python are
  still used when present.
- `topolux setup splat` downloads it ahead of time (`--remove` deletes it);
  `topolux doctor` shows which PyTorch and gsplat are used.
- A GPU that runs out of memory gives a message that names the settings to
  lower.

## 1.9.0

PRIDE PPP-AR installs itself: raw GNSS data of the aircraft is processed
without setting anything up.

- Topolux builds PRIDE PPP-AR 3.2.14 (GPL-3.0, Wuhan University) unchanged
  from its published source for Linux (x86-64), macOS (Apple silicon) and
  Windows (x86-64) and attaches the builds to each release, with the source
  commit and the licence. The programs are linked statically (Linux) or
  carry their runtime (macOS); the Windows build carries the Cygwin
  programs that `pdp3` needs. CI processes a day of an IGS station with
  each build.
- The first project that processes raw GNSS data downloads the build for
  the computer into the Topolux data folder and writes its configuration
  (table folder); PRIDE PPP-AR still runs as a separate program. A `pdp3`
  on the `PATH` or in `gnss.executable` (a program or a folder) is used
  instead. `TOPOLUX_NO_DOWNLOAD=1` stops the download.
- `topolux setup pride` downloads it ahead of time (`--remove` deletes it);
  `topolux doctor` shows which `pdp3` is used.
- Project page: **Computed from raw GNSS data** under **Camera positions**
  shows fields for the receiver's RINEX observations, a navigation file and
  the flight's exposure file (DJI `*_Timestamp.MRK`); picking a receiver
  file switches to it.
- Python: `topolux.gnss.install` (`find_pride`, `ensure_pride`,
  `install_pride`); `run_process` takes an environment.

## 1.8.0

RTK/PPK camera positions with an antenna offset and a timing offset.

- Antenna offset (`positions.lever_arm`): positions that belong to a GNSS
  antenna away from the camera are compared with the antenna, not the camera
  centre, in the bundle adjustment, the outlier check and the report. The
  offset is given in the camera frame and turns with the camera, as on
  fixed-wing PPK aircraft.
- Timing and antenna offsets can be solved in the adjustment
  (`positions.estimate_time_offset`, `positions.estimate_lever_arm`). The
  cameras are first oriented without the positions' systematic errors (by the
  GCPs, or by the tie points under loosely weighted positions), then the
  offsets are fitted to what remains and the positions corrected. Offsets
  that the block cannot separate from the camera calibration or from each
  other keep their set values, and the report says why.
- Project page: a **Camera positions** card to choose where the positions
  come from, pick an RTK/PPK positions file and its coordinate system, enter
  the antenna offset and switch on the offset search.
- The HTML report and `accuracy.json` give the antenna offset used and the
  offsets found with their sigma.
- Lists of numbers in the settings form (such as the antenna offset).
- Python: `BundleProblem.lever_arm` and `BundleProblem.antennas()`,
  `topolux.ba.offsets` (`prior_velocities`, `fit_offsets`). The compiled
  `bundle_adjust` takes the lever arm after the centre priors.
- `BundleProblem.copy()` copies every array, so a copy never changes the
  original's observations.

## 1.7.0

Marking ground control and check points in the desktop interface.

- New **Points** page: import surveyed points (CSV, TXT or `gcp_list.txt`)
  with their coordinate system, which Topolux guesses from the photo
  positions; set each point as control or check point; click the target in
  the photos to mark it. The next photo opens by itself, zoomed on the
  point.
- Expected positions of each point in every photo: before processing from
  the photo GPS, height and gimbal angles; after **Find the points in the
  photos** (the steps up to georeferencing) from the aligned model, which
  the marked points correct for the offset of the photo GPS; once a point is
  marked twice, from the point triangulated from its marks.
- Marks are saved at once to `control_points.csv` and `control_marks.csv`
  beside the project file; the original points file is kept as it was.
- Accuracy: the page shows the horizontal and vertical error of each point
  and the RMSE of the control and check points after a run, and saves them
  as CSV. The HTML report adds the horizontal error of each point and
  writes `accuracy.csv` beside itself.
- Python: `topolux.georef.marking.MarkingSession` (the same marking without
  the interface) and `topolux.georef.accuracy.write_accuracy_csv`.
- The synthetic sample now writes DJI-style gimbal angles and relative
  height in its photos.

## 1.6.0

Fast dense matching for nadir surveys, without a GPU.

- New dense engine `sgm`: semi-global matching of image pairs on all CPU
  cores. Each image is matched with the neighbours it shares the most tie
  points with at a useful angle; pairs are rectified (vertical baselines
  and strips flown the other way included), the search range comes from the
  tie points, and OpenCV's SGBM matches with a left-right check, uniqueness
  test and speckle filter. Borders outside the images are cleared.
- Voxel fusion of all pairs in the compiled core (NumPy fallback): one mean
  point per voxel, kept when enough pairs agree. New keys
  `pairs_per_image` and `min_pairs`.
- `backend = "auto"` now uses SGM for nadir blocks with the `fast` and
  `balanced` presets, and for every block when COLMAP has no CUDA (before:
  the sparse tie points). PatchMatch stays for the `quality` preset and for
  oblique and close-range blocks on an NVIDIA GPU.
- Dense progress shows the pair being matched; the report lists pairs,
  voxels and the time of each step.

## 1.5.1

- Windows: COLMAP and the other helper programs no longer open a console
  window at every processing step; they run hidden behind the desktop
  window.
- Windows: the first start follows the Windows display language or the
  regional format (Turkish or English). `LANG` set by Git or MSYS tools no
  longer decides it. `TOPOLUX_LANG=tr` or `en` still overrides it.
- macOS: Poisson meshing through pycolmap runs on one thread. On several
  threads it stopped Topolux now and then with "Failed to close loop".

## 1.5.0

Close-range and terrestrial photogrammetry: buildings, rooms and objects
with any camera, indoors or outdoors, from photos or video.

- `[project] mode = "closerange"` switches the defaults to a full 3D
  Poisson mesh without DSM or orthomosaic, `auto` image pairing and videos
  read from the image folder. `topolux init --mode closerange` writes a
  commented starter file.
- Phone formats with nothing to install: HEIC/HEIF photos and RAW files
  (DNG, CR2, CR3, NEF, ARW, ...) are converted to JPEG once with their EXIF,
  XMP and GPS; MP4/MOV videos from iPhone and Android (H.264, HEVC, 10 bit,
  rotated) give key frames. When one shot is in two formats the JPEG is
  used; the clip of an iPhone Live Photo is skipped.
- Key frames from video (`[video]`, the `frames` stage and
  `topolux frames`): sharp frames picked as the view moves, saved with the
  camera make, model, focal length, time and GPS of the video.
- Image pairing `retrieval` (images that look alike) and `auto`; sequential
  pairing closes loops; frames of one video are matched with their
  neighbours.
- Scale and axes without GPS (`[scale]`): scale bars and known distances
  with outlier rejection and check distances, printed ArUco targets
  (`targets = "aruco"`, `target_size`), axes from three points or the up
  direction of the photos, and local control points from a total station.
- `[georef] positions = "auto"` leaves phone GPS out when it spreads over
  too little against its noise (around an object, inside a room).
- Masks (`[project] masks`): no tie points on masked pixels, and dense
  points on masked pixels are removed.
- Image groups (`[project] groups`): drone and ground images in one project,
  with the GPS of a group left out when needed.
- Poisson meshing without a DSM: normals from local plane fits turned
  toward the cameras, surface far from the cloud cut away, mesh reduced to
  `max_faces`. A thin cloud that the trim would remove completely is meshed
  again without trim.
- Report: known and check distances, scale, local frame, key frames,
  converted photos and masked points.
- Desktop interface: the wizard takes a folder with photos and videos or
  video files picked one by one, and suggests the kind of project (close
  range for videos, phone photos and photos without GPS). The project page
  switches between aerial survey and close range, and the results page shows
  the key frames taken from each video.
- New dependencies: opencv-python-headless, pi-heif, rawpy.
- New page: docs/closerange.md.

## 1.4.0

A new desktop interface, in English and Turkish.

- Start screen with recent projects (with an orthomosaic preview), a new
  project, open project and a one-click sample survey.
- New project wizard: pick or drop the photo folder; Topolux reads the
  camera, GPS and flight height, suggests the coordinate system (UTM, TUREF
  TM in Türkiye), finds `gcp.csv` and `gcp_obs.csv` next to the photos and
  recognises the coordinate system of the control points.
- Project page with what was found, quality presets (Fast, Balanced, High
  quality), output switches and the coordinate system; every other option
  under All settings, searchable, and the project file as text.
- Processing page with one row per step, progress inside each step, elapsed
  time and an estimate of the time left that learns from earlier runs.
- Built-in map (orthomosaic, surface and terrain models, cameras, control
  and check points) and 3D point cloud viewer (photo colours, height or
  class, depth shading).
- Results page with alignment, reprojection, control and check point errors,
  ground sample distance, area, warnings and output files.
- Coordinate systems are picked from a list: the systems of the area first
  (TUREF TM, ED50 and UTM zones in Türkiye), then the whole EPSG database,
  searchable by name, code or country, with the area of use on a small map;
  WKT or PROJ text for anything else. The same list for the output system
  and the system of the control points.
- Dark and light themes, English and Turkish (View menu; the first start
  follows the system).
- `topolux-gui <photo folder>` opens the wizard for that folder.
- Ready-to-run packages that need no Python: a setup program for Windows,
  a one-line install for Linux and a disk image for macOS (Apple silicon).
  They bring COLMAP (pycolmap) and PROJ with them and are attached to each
  release.
- The map in the coordinate system picker shows coastlines and country
  borders (Natural Earth).

## 1.3.0

Faster dense matching on laptops.

- `[dense] preset`: `fast`, `balanced` (default) or `quality` sets the image
  size from the camera, the PatchMatch iterations, window, samples and
  source images, and the geometric pass. Every key can still be set on its
  own; `resolution` sets the image size from the ground sampling distance.
- `balanced` refines the photometric depth maps with a short geometric pass
  (2 iterations) instead of running it from scratch.
- View selection: depth maps only for the images needed so that every part
  of the area is seen by enough of them; the other images still serve as
  source images.
- Several PatchMatch jobs per GPU, chosen from its free memory
  (`[dense] workers`).
- Depth maps of an earlier run are reused only when the settings and the
  sparse model match, so a cancelled run resumes and a run with new settings
  no longer picks up old maps.
- `topolux bench-dense` times the presets on a few images of your project
  and estimates the time for the whole block.
- The dense stage records the time of undistortion, PatchMatch and fusion
  in its metrics.
- Fix: a cancelled COLMAP step could write to its log after it was closed.
- New page: docs/dense.md.

## 1.2.0

COLMAP comes with Topolux; nothing has to be installed by hand.

- pycolmap, the Python build of COLMAP, is now a dependency, so
  `pip install topolux` can run SfM straight away. When no COLMAP program
  is found, every COLMAP step (features, matching, global or incremental
  mapping, Poisson meshing) runs through it.
- On Windows with an NVIDIA GPU, the first run that needs COLMAP downloads
  the official COLMAP build with CUDA into the Topolux data folder, checks
  it and uses it from then on (`[sfm] auto_download`, `TOPOLUX_NO_DOWNLOAD`).
- `topolux setup colmap` downloads it ahead of time (`--cuda yes|no`,
  `--version`, `--force`, `--remove`).
- COLMAP is found on the `PATH`, in the downloaded copy and in usual install
  folders such as `C:\COLMAP`; `[sfm] colmap` also takes a folder.
- Desktop interface: offers the download with a progress bar on first start,
  and a COLMAP button shows which COLMAP is in use.
- `topolux doctor` says which COLMAP is used and where it came from.
- Progress inside COLMAP steps: the dense stage shows depth map k of n
  (photometric and geometric passes), fusion and undistortion per image, and
  SfM shows features, matching and mapping in turn, in the command line, the
  job events and the GUI table. The log names each COLMAP command, a line on
  progress at least every minute, and the time each step took.

## 1.1.0

GNSS, multispectral, thermal, classification, Gaussian splatting and large
projects.

- `gnss` stage: camera positions from raw receiver data through solver
  plugins (PRIDE PPP-AR and RTKLIB as separate programs, or any Python
  function, such as pygnsslab), with the exposure events matched to the
  images and the antenna offsets applied.
- `multispectral` stage: band alignment, radiometric calibration with sun
  sensor or panels, float reflectance orthomosaics per band and NDVI-style
  indices. The ortho kernel takes float bands.
- `thermal` stage: temperature maps from FLIR radiometric JPEGs and
  temperature TIFFs, with emissivity, distance and air settings.
- `classify` stage: ASPRS classes (ground, low, medium and high vegetation,
  buildings, noise) for the dense cloud; voxel shape features run in the
  compiled core.
- `splat` stage: 3D Gaussian splatting with the gsplat trainer plugin
  (`pip install topolux[splat]`, CUDA GPU), standard 3DGS PLY output.
- Large projects: `topolux split`, `worker`, `run-split` and `merge` cut a
  flight into overlapping submodels, run them on one or several machines
  sharing a folder, and merge DSM, DTM, orthomosaic and point cloud with
  blended seams. `[project] image_list` limits a project to listed images.
- `TOPOLUX_PLUGINS` names plugin modules to import without packaging them.

## 1.0.0

Desktop interface, mesh and packages.

- Desktop interface (PySide6): settings generated from the configuration
  with their help text, live progress per stage, stop, log, outputs,
  previews and the project file. `topolux gui`, `topolux-gui`.
- Background jobs in the Python API: `Project.start()` with progress events,
  cancel at the next progress point, and an event log in `events.jsonl`.
  `Project.save()` writes the configuration back.
- `mesh` stage: 2.5D mesh of the DSM or a Poisson surface of the dense cloud
  (COLMAP), with a texture atlas from the original images; OBJ/MTL/JPEG and
  PLY. Face visibility runs in the compiled core.
- `topolux sample`: a rendered drone survey with EXIF GPS, control targets
  and ground truth, to try the software and check a COLMAP run.
- Wheels for Linux, Windows and macOS (cibuildwheel), and a Docker image on
  the COLMAP base image.
- Automatic GPU use needs both a CUDA build of COLMAP and an NVIDIA GPU, so
  a CUDA build on a machine without a GPU runs on the CPU.
- Documentation: install, getting started, desktop interface, Python API,
  plugins and design.

## 0.2 (phase 2)

- Own bundle adjustment in C++ with self-calibration, camera position (GNSS
  and RTK) and GCP constraints, robust loss and outlier rounds; check points
  stay independent.
- True orthomosaic with a depth-buffer visibility test and blended seams.
- DTM with the SMRF ground filter and a ground-classified LAS.
- Tiled raster processing with memory-mapped grids.

## 0.1 (phase 1)

- Image import with EXIF and DJI XMP, position files and trajectories.
- COLMAP SfM, robust georeferencing with GCPs, dense cloud, DSM,
  orthomosaic, HTML report, CLI and Python API.
