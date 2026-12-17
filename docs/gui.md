# Desktop interface

```
pip install "topolux[geo,gui]"
topolux-gui                 # or: topolux gui survey
```

The window speaks English and Turkish and has a dark and a light theme
(**View** at the bottom left; the first start follows the system).

![Start screen](assets/gui-start.png)

## Start

**New project** asks for a folder of photos, **Open project** opens a
`topolux.toml`, and **Try the sample** makes a small rendered survey with
control points in `Documents/Topolux/sample`. Recent projects show with a
preview of their orthomosaic; one click opens them. A folder of photos
passed to `topolux-gui` starts the wizard.

## New project wizard

![New project wizard](assets/gui-wizard.png)

1. **Scenario:** what the project is for, such as an orthophoto, a
   topographic survey, nadir and oblique photos, volumes, a corridor, a
   building, an interior, an inspection, an object, agriculture or thermal,
   or one of your own scenarios; **Open a scenario file** adds one from a
   file. **Automatic** picks the kind of project from the photos. A scenario
   sets the next pages; see [scenarios](scenarios.md).
2. **Photos:** drop or pick the folder, or drop or pick video files
   (**Choose video files**). Topolux reads every photo in the background:
   camera, image size, GPS positions (and RTK fix) and height, and warns
   about photos without GPS or from several cameras. Phone photos (HEIC,
   RAW) and videos (MP4, MOV) in the folder are taken as they are; the key
   frames of the videos are picked when the project runs.
3. **Location:** the coordinate system of the results. Topolux suggests one
   from the photo positions (UTM, and TUREF TM zones in Türkiye) and lists
   the usual systems of the area; **More coordinate systems** opens the whole
   EPSG list (below). A `gcp.csv` and `gcp_obs.csv` next to the photos are
   found by themselves, and the coordinate system of the control points is
   recognised by checking which system puts them under the photos; it can be
   changed under **System of the control points**.
4. **Processing:** the kind of project, quality (Fast, Balanced, High
   quality) and the outputs to make. **Aerial survey** makes surface and
   terrain models and an orthomosaic; **Close range** (buildings, rooms and
   objects, see [close range](closerange.md)) makes a full 3D model. Topolux
   suggests one: close range for videos, phone photos and photos without
   GPS, aerial for drone cameras. Fewer outputs and a lower quality finish
   sooner.
5. **Save:** project name and folder (the photos stay where they are), and
   whether to start right away.

## Coordinate systems

![Coordinate system list](assets/gui-crs.png)

Every coordinate system of the EPSG database (from PROJ, about 6 700) can be
picked from a list: search by name, code or country (`TUREF 30`, `5254`,
`Türkiye`), filter projected, geographic or with heights, and keep only the
systems used at the photo location. The systems suggested for the area come
first; in Türkiye these are TUREF TM27 to TM45, TUREF 3-degree Gauss-Krüger,
ED50 TM and UTM, and WGS 84 / UTM 35N to 38N. The side panel shows where a
system is used, with the photo location on a small map. A system that is not
in the list can be given as WKT or PROJ text. Systems with heights need
their geoid model, which PROJ downloads when its network access is on
(`PROJ_NETWORK=ON`).

## Project

![Project page](assets/gui-project.png)

The project page shows what Topolux found (photos, positions, coordinate
system, control points) and the choices that matter most: the kind of
project, quality, outputs,
coordinate system and control point files (marking them in the photos is on
the **Points** page). **All settings** opens every
option, grouped by section with a search box, and the project file itself as
text (**Apply** checks and loads it). Changes are saved before a run;
**Save** (Ctrl+S) saves them at once.

The **Scenario** card shows the [scenario](scenarios.md) the project was
set up from; picking another one sets the project up for it. When settings
were changed since, the card says how many, and **Apply again** sets them
back. **Save as scenario…** keeps the project's settings as one of your
scenarios for new projects, and **Import…** adds a scenario file.

The **Photo folders** card lists the folder of the photos and any more
folders, such as a second flight or the oblique cameras; **Add folder…**
adds one, **Include sub folders** also takes the photos in their sub
folders. A photo that is in two folders (DJI keeps one in `images` and an
edited copy in `output`) is used once, and the card says which copies were
left out.

The **Photo check** card lists the photos that may harm the result, right
after the photos are chosen: blurred or badly exposed photos, copies,
missing GPS, and low overlap, with the estimated overlap and ground
resolution and a coverage map. Tick **Leave out** next to a photo, or leave
out every photo with a warning, to skip them in processing. See
[photo check](check.md).

Under **Camera positions** you choose where the photo positions come from:
the photos' own GPS or RTK tags, an RTK/PPK positions file (with its
coordinate system), raw GNSS data, or none. For a positions file that
belongs to an antenna away from the camera, enter the **Antenna offset**;
**Find the timing offset** and **Find the antenna offset** let the
adjustment solve them (see [RTK/PPK positions](gnss.md#rtkppk-camera-positions)).

## Control points

![Control points](assets/gui-control.jpg)

The control points page is where ground control points (GCPs) and check
points are measured in the photos.

1. **Import points…** reads the surveyed points from a CSV or TXT file
   (`name, X, Y, Z` and optionally `sx, sy, sz, role`, or an ODM
   `gcp_list.txt`). The columns are found by their names (for example
   `Label`, `Easting`, `Northing`, `Elevation`); when Topolux cannot tell
   them apart, it shows the first rows of the file and asks which column
   holds the name and each coordinate (**Choose columns…**). Topolux
   guesses the coordinate system of the file from the photo positions, or
   takes the EPSG code in the file name (`points_EPSG32635.csv`) when the
   points fit it, and asks you to confirm it. **New control point…**
   types in one point by hand instead: name, role, X, Y, Z and the accuracy
   of each coordinate (0.02, 0.02 and 0.03 m unless you change them).
2. Pick a point in the table. The photo list shows the photos it is marked
   in (✓) and the photos that should show it, best first (the predicted
   spot nearest the photo centre first, where a prediction is most
   reliable). A dashed cross marks the most likely spot and a shaded circle
   the area where the point should be; the photo opens zoomed on that area.
   The circle is sized from the accuracy of the prediction: wide while the
   model is placed only with the photo GPS, tight once the point is marked
   in two photos. Hover a photo in the list for the size in pixels.
3. Click the centre of the target to mark it; the next photo opens by
   itself. The line above the photo says what a click does for the point
   and photo shown: mark the point, move its mark, or mark a tie point.
   After the first mark, the other photos show a dashed line: the line of
   sight through that mark, on which the point must lie. The photo list is
   ranked again and each photo opens on the spot where that line meets the
   aligned model, so the next photos show the same target even when the
   model is placed metres off by the photo GPS. Drag to move,
   scroll to zoom, right click (or Delete) removes the mark, N and P go to
   the next and previous photo, F shows the whole photo. While zoomed in, a
   small overview in the corner shows the whole photo with the part in view
   framed; click it to move there, press O (or the button above the photo)
   to hide or show it.
4. Each mark is checked against the prediction made without it. The photo
   list shows the reprojection error of each mark (in pixels) once the
   point is marked in two photos; a mark that lies outside the expected area
   of the others (or, for a first mark, outside the shaded circle) is shown
   in red with a warning, and the point's photo count in the table turns
   red. With two marks that disagree, the one inside the circle of the
   prediction is usually the right one; a third mark settles it.
   Once four or more points are marked, each point is also checked against
   the others: a point whose marks sit on another target, or under another
   point's name, is shown in red in the table with how far the others place
   it, and the line under the table names it. The errors in the table come
   from a fit to all marked control points, so one such point spreads its
   error over every point (often growing across the block); fix its marks or
   set it to **Check** before reading the errors. The same line says how far
   the model's ground lies above or below the surveyed heights before any
   mark (photo heights above sea level or from a barometer give such an
   offset); the predicted places already allow for it.
5. Set the **Role** of each point: **Control** points fix the model,
   **Check** points are left out of the adjustment and measure its accuracy.
6. **New tie point** adds a manual tie point (MTP1, MTP2, ...): a point
   without coordinates, marked in a few photos where automatic matching is
   weak, such as a roof corner seen from the nadir and the oblique cameras,
   or photos from two flying heights. The bundle adjustment ties those
   photos through it; the report lists its photos and reprojection error.
   Tie points show in italics, without coordinates.
7. Double-click a name or a coordinate in the table to correct it; type a
   comma or a point as the decimal mark. A new name keeps the point's marks.
   Right click a point for **Edit point…** (every field, including the
   accuracies, and coordinates for a tie point, which turns it into a
   control point) and **Remove point…**, which asks first.

Where the expected positions come from:

- before any processing, from the GPS position, height and gimbal angles of
  each photo (drone photos looking down); expect tens of pixels of error.
  Only the photos whose ground footprint can hold the point are listed,
  nearest first; when the tags give no usable height or gimbal angle, the
  20 nearest photos are listed without an expected position. The line above
  the photo list says how the photos were found, says when the positions
  are still being read, and says why, when the photo positions cannot place
  a point (no coordinate system, no GPS positions, no photo near the point)
  and every photo is listed. **All photos** lists every photo in any case.
  Marking is quicker after the alignment: a run started before any mark
  stops after the alignment for it;
- after **Find the points in the photos**, which runs the steps up to
  georeferencing, from the aligned model. Photo GPS heights often differ
  from the heights of the survey by metres or tens of metres (barometric
  or ellipsoidal heights); since control targets lie on the ground, the
  height of the model's ground around the points measures that offset
  before any mark, and the predictions are corrected by it. A height error
  moves a prediction towards or away from the photo centre, differently in
  each photo, which is why the photos nearest the centre come first.
  Points marked in two photos then measure how the model sits against the
  survey: one or two give its offset, three or more its offset, rotation
  and scale;
- after the first mark of a point, from where the line of sight through
  that mark meets the aligned model (its tie points around the line). This
  needs no georeferencing and does not depend on the photo heights;
- once a point is marked in two aligned photos, from the point
  triangulated from those marks (a fraction of a pixel).

When the project has control or check points that are not yet marked in
two photos, **Start processing** stops after the alignment and
georeferencing and says so: mark the points on the aligned model, then press
**Continue processing**. The model is adjusted on the marks and the
remaining steps run without aligning the photos again. Set
`[control] pause = "never"` to run everything at once.

Every change is saved at once to `control_points.csv` and
`control_marks.csv` beside `topolux.toml`, and the project points to them
(the original points file is not changed). After a run the table shows the
horizontal and vertical error of each point and the RMSE of the control and
check points; **Save accuracy table…** writes them as CSV. The HTML report
has the same tables and an `accuracy.csv` beside it.

## Process

![Processing](assets/gui-process.png)

**Start processing** (F5) runs every step that is not up to date and
continues from the cache, so a changed setting only redoes what depends on
it. Each step shows its state, its progress (for example depth map 120 of
480) and its time, and the header shows the elapsed time and an estimate of
the time left, which learns from earlier runs on this computer. **Stop**
(Esc) ends the run after the current step; **Process all again** starts
from the beginning. The log can be copied.

## Map and 3D

![Map](assets/gui-map.jpg)

The map shows the orthomosaic, surface model, terrain model and other
rasters with a height legend, the camera positions and the control and check
points. Drag to move, wheel to zoom, double-click or **Fit** to see it all.
**Measure** opens the measuring panel: coordinates, distances, areas,
profiles, cross-sections and volumes drawn on the map and saved with the
project (see [measuring](measure.md)).
**Digitize** opens the drawing panel: point, line and polygon layers with
an attribute table, snapping, vertex editing and heights from the DSM or
DTM, index statistics per polygon and application maps, import and export
of GeoPackage, Shapefile, GeoJSON, KML and DXF (see
[vector digitizing](digitize.md)).
**Seamlines** shows where the orthomosaic changes from one photo to the
next and which photo is under the cursor; draw an area, pick the photo it
should come from in the list of photos that see it, and **Update
orthomosaic** rebuilds only the tiles the change touches (see
[seamline editing](seamlines.md)).

![3D view](assets/gui-3d.jpg)

The 3D view shows the dense, classified or sparse point cloud in photo
colours, by height or by class, with depth shading and the camera
positions. Drag to orbit, right-drag to pan, wheel to zoom, double-click to
reset. **Measure distance** picks points on the cloud and shows the 3D
length and height difference between them.

Large clouds and meshes are drawn on the graphics card when it works,
otherwise on the processor, with levels of detail so the view stays smooth;
**View settings** (the sliders button) chooses the renderer, detail, point
and face budgets, shading and texture (see [viewing](viewing.md)).

## 3D drawing

**3D drawing** opens the textured mesh, all of it, the processing area or
the current view, and draws points, lines and polygons on it or on the
photos that see it, with snapping to corners and edges, right angles,
rectangles, shared walls and heights from the mesh, DSM or DTM. The shapes
go into the vector layers of the map page; **Cadastre layers** adds
building, parcel, wall, fence, road and point layers in Turkish or
English (see [3D drawing](draw3d.md)).

The **Buildings** tab beside the photos finds building candidates, shows
the chosen one on the mesh and accepts or rejects it; accepted buildings go
into the building layer and can be written as LOD2 CityJSON, OBJ or 3D DXF
(see [building extraction](extract.md)).

## Results

![Results](assets/gui-results.png)

Photos aligned, reprojection error, control and check point errors, ground
sample distance and area, the warnings of the run, the error of each point,
the key frames taken from each video (a strip of thumbnails and their
folder) and every output file (double-click opens it). **Open full report** opens
the HTML report and **Open PDF report** the same report as a PDF.

## COLMAP

The **COLMAP** button shows which COLMAP is in use and, on Windows,
downloads the official build with CUDA. On the first start on Windows with
an NVIDIA GPU and no COLMAP, the window offers that download with a progress
bar; see [Install](install.md#colmap).

The window uses the same pipeline as the command line, so a project can be
started in one and continued in the other.
