# GNSS processing (direct georeferencing)

With `positions.source = "gnss"` Topolux computes the camera positions
itself from the aircraft receiver's raw observations, instead of taking
them from EXIF or a finished file. The `gnss` stage runs before `import`.

```toml
[positions]
source = "gnss"

[gnss]
solver = "pride_pppar"                        # or "rtklib", "python", a plugin
rover_obs = "gnss/rover.24o"                  # RINEX observations of the aircraft
nav = ["gnss/brdm0010.24p"]                   # broadcast ephemeris
events = ["images/DJI_202401011200_Timestamp.MRK"]
```

## Solvers

| Name | Program | License | Solution |
|------|---------|---------|----------|
| `pride_pppar` | `pdp3` from [PRIDE PPP-AR](https://github.com/PrideLab/PRIDE-PPPAR) | GPL-3.0 | PPP with ambiguity resolution, no base station |
| `rtklib` | `rnx2rtkp` from [RTKLIB](https://github.com/tomojitakasu/RTKLIB) | BSD-2-Clause | `relative` (PPK with `base_obs`), `ppp` or `spp` |
| `python` | a Python function, `function = "pkg.module:solve"` | yours | anything |

Both programs run as separate processes, so no GPL code is linked into
Topolux. Their output goes to `gnss/pride.log` or `gnss/rtklib.log` in the
output folder.

**PRIDE PPP-AR installs itself.** Topolux builds PRIDE PPP-AR unchanged
from its published source for Linux (x86-64), macOS (Apple silicon) and
Windows (x86-64) and attaches the builds to each Topolux release, with the
source commit they came from (`SOURCE.txt`) and the GPL licence. The first
project that processes raw GNSS data downloads the build for the computer
(about 20 to 40 MB) into the Topolux data folder and writes a configuration
file whose table folder points into it; no compiler, bash or Fortran
runtime has to be installed. The Windows build carries the few Cygwin
programs that `pdp3` (a bash script) needs. A `pdp3` on the `PATH`, or the
program or folder in `executable`, is used instead when there is one. Ahead
of time, or to check it:

```
topolux setup pride              # download Topolux's PRIDE PPP-AR build
topolux setup pride --remove     # delete it
topolux doctor                   # the pdp3 line says which one is used
```

`TOPOLUX_NO_DOWNLOAD=1` stops the download. On other computers build PRIDE
PPP-AR from its source and put `pdp3` on the `PATH`. RTKLIB is not
downloaded; install `rnx2rtkp` yourself.

In the desktop interface, choose **Computed from raw GNSS data** under
**Camera positions** on the project page and pick the receiver's RINEX
observation file, optionally a navigation file, and the flight's exposure
file (DJI `*_Timestamp.MRK`).

- **PRIDE PPP-AR** runs `pdp3 -m K` (kinematic). It downloads the precise
  products it needs unless `config` names a configuration file that points
  to local ones; without `config`, the downloaded build's own configuration
  is passed. The broadcast ephemeris files in `nav` are copied next to
  the observations, where `pdp3` looks for them. Topolux reads the
  `kin_YYYYDOY_SITE` result.
- **RTKLIB** runs `rnx2rtkp -p 2` (relative), `-p 7` (PPP) or `-p 0` (single),
  or with `config` the options of that file (`-k`). Files in `nav` and
  `products` (SP3, CLK) are passed after the observations.

Arguments in `extra_args` go to the program unchanged, for example
`extra_args = ["-sys", "GREC"]` for PRIDE PPP-AR.

## Exposure events

A trajectory alone gives camera positions only through the image times,
and EXIF times are often off by a fraction of a second or a time zone.
DJI aircraft with an RTK module write a `*_Timestamp.MRK` file per flight
with the GPS time of each exposure and the offset from the antenna to the
camera. List these files in `events`: the stage interpolates the trajectory
at each exposure, applies the offset (`apply_offsets = true`) and matches
images by the photo number in their names (`DJI_..._0042_D.JPG` is 42). With
several flights, keep each MRK file in the folder of its photos.

Without `rover_obs`, the stage uses the real-time positions written in the
MRK files, with the offsets applied.

Without `events`, the import stage matches images to the trajectory by
their EXIF time; use `positions.time_offset_s` to correct the clock.

## RTK/PPK camera positions

Precise positions enter the bundle adjustment as weighted constraints, each
with its own 1-sigma accuracy (from the file's `std_e`, `std_n`, `std_u`
columns, the DJI RTK tags of the photos, or `positions.sigma_h` and
`sigma_v`). Positions with a vertical sigma of 0.3 m or less are always used,
also next to GCPs.

A positions file holds either one row per photo (by name) or a trajectory
(by time, for example an RTKLIB `.pos` file). In the desktop app, choose
**From a file (RTK/PPK)** under **Camera positions** on the Project page.

```toml
[positions]
source = "file"
file = "ppk/camera_positions.csv"   # image, lat, lon, h, std_e, std_n, std_u
crs = "EPSG:4979"
lever_arm = [0.0, 0.0, -0.12]       # x, y, z from the camera to the antenna (m)
estimate_time_offset = true
```

**Antenna offset (lever arm).** A position belongs to the antenna. When the
antenna is not at the camera, set `lever_arm` to the offset from the camera
centre to the antenna in the camera frame: x to the right of the image, y
down the image, z along the view direction. The offset turns with the
camera, so it suits cameras fixed to the airframe (most fixed-wing PPK
aircraft). DJI RTK photo positions and MRK events with `apply_offsets`
already refer to the camera: leave it at zero.

**Finding the offsets.** `estimate_time_offset` solves a delay between the
photo times and the positions: the positions are moved along the flight
path by speed × delay. It needs photo times, and lines flown in both
directions or GCPs. `estimate_lever_arm` solves the antenna offset and needs
three or more measured GCPs. Over a nadir block the antenna offset moves the
photos the way the principal point (across the view) and the focal length
(along the view) do, so when these are refined the offset cannot be found
and is kept at its set value: measure it on the aircraft. An offset along
the flight direction also cannot be told from a timing offset when both are
solved; it then keeps its set value. The adjustment report (`accuracy.json`,
`offsets`) and the HTML report give the values found with their sigma, and
notes on what could not be solved. Put the values in the project once they
are stable across flights.

## Options

| Key | Default | Meaning |
|-----|---------|---------|
| `solver` | `"pride_pppar"` | Solver plugin name. |
| `executable` | `pdp3` / `rnx2rtkp` | Program to run. |
| `function` | | `module:function` for `solver = "python"`; it gets a `GnssJob` and returns a `Trajectory`. |
| `rover_obs` | | RINEX observations of the aircraft receiver. |
| `base_obs` | | Base station observations, for `solution = "relative"`. |
| `nav`, `products`, `antex` | | Ephemerides, precise products, antenna model. |
| `solution` | `"ppp"` | `ppp`, `relative` or `spp` (RTKLIB). |
| `config` | | Solver configuration file. |
| `extra_args` | `[]` | Extra program arguments. |
| `events` | `[]` | Exposure event files (DJI `Timestamp.MRK`). |
| `events_time` | `"gpst"` | Time system of the events, `gpst` or `utc`. |
| `events_week` | | GPS week for event files without one. |
| `apply_offsets` | `true` | Move antenna positions to the camera centre. |
| `sigma_h`, `sigma_v` | 0.03, 0.06 | Lowest 1-sigma given to solved positions (m). |
| `max_time_gap_s` | 1.0 | Largest gap of trajectory epochs around an exposure. |

The stage writes `gnss/trajectory.csv` and, with events,
`gnss/camera_positions.csv`. When the median vertical sigma is 0.3 m or
less, the adjustment keeps the positions as constraints even with GCPs
(see `adjust.use_positions`).

## Adding a solver

A solver has a `name`, `capabilities()` and `solve(job) -> Trajectory`.
Register it in the `topolux.gnss_solvers` entry-point group and select it
by name:

```toml
[project.entry-points."topolux.gnss_solvers"]
mysolver = "my_package.gnss:MySolver"
```

The constructor may take `executable` and `function`; Topolux passes the
values of `gnss.executable` and `gnss.function` when they are set.
`Trajectory.times` are UTC seconds since 1970 and `coords` are latitude,
longitude and ellipsoidal height (`EPSG:4979`).
