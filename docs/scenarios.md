# Scenarios

A scenario is a ready setup for one kind of work: which steps run, and with
which settings. Choosing one sets up a project in one go; every setting can
still be changed afterwards, and the project remembers which scenario it came
from (`[project] scenario`, a label only: it changes nothing that is
computed).

Topolux comes with eleven scenarios, and you can save your own from any
project, share them as files and use them in new projects.

## Built-in scenarios

| Key | Name | Kind | Quality | Outputs | For |
|-----|------|------|---------|---------|-----|
| `map` | Orthophoto and map | aerial | balanced | dense, dsm, ortho, report | A nadir flight to a true orthophoto and a surface model: the shortest way to an up-to-date map. |
| `topo` | Topographic survey | aerial | quality | dense, dsm, dtm, contours, ortho, classify, report | Terrain model, contour lines and classified points for mapping, design and earthworks. |
| `oblique` | Nadir and oblique | aerial | balanced | dense, dsm, dtm, ortho, mesh, report | Nadir and oblique flights, or a multi-camera head, in one block: textured 3D model of buildings together with the orthophoto. |
| `volume` | Volume calculation | aerial | balanced | dense, dsm, dtm, contours, ortho, report | Stockpiles, excavations and fills: surface and terrain models for cut and fill, contour lines and an orthophoto to draw the base on. |
| `corridor` | Corridor | aerial | balanced | dense, dsm, dtm, contours, ortho, report | Roads, railways, rivers, pipelines and power lines: long, narrow flights processed in overlapping parts when they are large. |
| `heritage` | Buildings and heritage | closerange | quality | dense, mesh, report | Drone and ground photos of a building, monument or ruin in one model: detailed textured mesh and dense point cloud. |
| `interior` | Interior | closerange | balanced | dense, mesh, report | Rooms, corridors, stairs and underground spaces from photos or a phone video: 3D mesh and point cloud, scaled with targets or a known distance. |
| `inspection` | Facade and structure inspection | closerange | quality | dense, mesh, report | Close views of walls, bridges, towers and other structures for cracks and damage: full-resolution texture and dense points. |
| `object` | Close-range object | closerange | quality | dense, mesh, report | Small objects and finds on a table or turntable: one camera, photos from all sides, masks to hide the background. |
| `agriculture` | Agriculture | aerial | fast | dense, dsm, ortho, report | Multispectral cameras: reflectance maps of each band and plant indices such as NDVI over the fields. |
| `thermal` | Thermal | aerial | fast | dense, dsm, ortho, report | Radiometric thermal cameras: a temperature map for roofs, solar panels, pipelines and fields. |

Some details of each:

- `map`: the aerial setup with a true orthophoto (buildings without
  lean) as the main result.
- `topo`: high quality, a 0.5 m terrain grid, contour lines from the terrain
  model and classified points. As in every project, a run pauses after the
  alignment while the control points are not marked yet.
- `oblique`: nadir and oblique photos, or a multi-camera head, in one block:
  camera heads found by themselves, 30 neighbours per photo, full 3D
  surface textured from the photos that see it best.
- `volume`: surface model with mean cell heights (no single high points on
  stockpiles), terrain model and contour lines; volumes are measured with the
  volume tools after processing.
- `corridor`: matching by position with fewer neighbours and processing in
  overlapping parts (100 m) when the block is large.
- `heritage`: close-range kind with high quality and photo sub folders read,
  so drone, ground and interior photos can sit in their own folders; GPS
  positions and control points are used where there are any.
- `interior`: close-range kind for rooms and underground spaces, videos in
  the folder included; GPS positions are not used (they are poor indoors),
  scale comes from targets or a known distance.
- `inspection`: close-range kind, high quality, 8192 px texture pages and a
  stricter sharpness check.
- `object`: close-range kind, every photo pair matched, one camera, no GPS.
- `agriculture` (multispectral cameras only): band reflectance maps and the
  NDVI, NDRE and GNDVI indices; fast quality.
- `thermal` (radiometric thermal cameras only): temperature map; fast
  quality.

`topolux scenarios show <key>` prints every setting of a scenario.

## Using a scenario

In the desktop window the first step of the new project wizard is
**Scenario**. **Automatic** lets Topolux pick the kind of project from the
photos, as before. A scenario sets the kind of project, the quality and the
outputs of the next pages; you can still change them there. If the photos
look like another kind of project than the scenario's, the wizard says so on
the processing page.

On the project page the **Scenario** card shows the scenario of the project.
Picking another one sets the project up for it. When settings were changed
since, the card shows how many, and **Apply again** sets them back.
**None** only removes the label; the settings stay as they are.

From the command line:

```
topolux scenarios                       # list built-in and your own scenarios
topolux init survey --scenario topo     # new project set up for a scenario
topolux init monument --scenario heritage --more-images ../ground --recursive
```

`--scenario` takes a key (`topo`), the name of one of your scenarios, or a
scenario file. `--mode` is not needed with a scenario: it sets its own.

In Python:

```python
from topolux import scenarios
from topolux.core.config import load_config

cfg = load_config("survey/topolux.toml")
cfg = scenarios.apply(cfg, scenarios.find("volume"))
print(scenarios.changes(cfg, scenarios.find("volume")))   # [] while it follows the scenario
```

## Your own scenarios

**Save as scenario…** on the project page, or

```
topolux scenarios save survey --title "Quarry, monthly" --summary "Stockpiles of the north pit"
```

keeps the project's kind, quality and every processing setting that differs
from the defaults as a scenario. Files, folders, coordinate systems and
control points of the project are not part of a scenario.

Scenarios are TOML files in your scenario folder
(`topolux scenarios folder` prints it):

| System | Folder |
|--------|--------|
| Windows | `%APPDATA%\Topolux\scenarios` |
| macOS | `~/Library/Application Support/Topolux/scenarios` |
| Linux | `~/.config/topolux/scenarios` (`$XDG_CONFIG_HOME`) |

The environment variable `TOPOLUX_SCENARIOS` points to another folder, for
example a shared folder for a whole team.

A scenario file:

```toml
[scenario]
name = "Quarry, monthly"
summary = "Stockpiles of the north pit"
mode = "aerial"            # aerial or closerange
quality = "balanced"       # fast, balanced, quality, or "" to keep the settings below as they are
needs = ""                 # "multispectral" or "thermal" for those cameras only
hints = ["Use the same control points every month."]

[settings.dsm]
reducer = "mean"
resolution = 0.05

[settings.mesh]
enabled = false
```

Under `[settings.<section>]` go the options of the project file
([configuration](configuration.md)). An option this version does not know
is left out with a warning, so a scenario from a newer version still works;
a value that is not valid stops with a message naming the option. Project
names, photo folders, work folders, masks and exclusions, coordinate
systems, control points and other files of a project are never taken from a
scenario.

**Import…** on the project page, or `topolux scenarios import file.toml`,
adds a scenario file to your folder after checking it. To remove one, delete
its file.
