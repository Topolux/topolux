# Rolling shutter

Most small drone cameras have an electronic rolling shutter: the sensor is
read out row by row, top to bottom, over a few tens of milliseconds. A drone
flying at 10 m/s moves 33 cm during a 33 ms readout, so the bottom of the
photo is taken from a different place than the top. Straight edges lean and
points shift by several pixels. Left uncorrected, the bundle adjustment
absorbs the motion into the focal length and the camera positions, and
heights and check points carry errors of centimetres to decimetres.

Topolux models the motion during the readout of every photo in the bundle
adjustment and uses the same model for the orthophotos and the check points.

## The model

For each photo the adjustment solves an angular velocity (rad/s) and a
velocity (m/s), both in the camera frame, next to the usual position and
orientation (Vautherin et al. 2016, "Photogrammetric accuracy and modeling of
rolling shutter cameras", ISPRS Annals III-3). A point seen in image row `v`
of an image `H` rows high was exposed at

    s = readout × (v / H − 0.5)

seconds from the middle of the readout, and its camera coordinates are

    x = (I + s [ω]×) (R X + t − s d)

with `R`, `t` the orientation at the middle of the readout, `ω` the angular
velocity and `d` the velocity. The row of a projected point depends on `s`,
so projections find it by a few fixed-point steps. The compiled core and its
NumPy twin implement the same model; the tests check that they agree.

A nadir block alone cannot tell the motion apart from the focal length and
the flying height, so each photo needs a prior on its velocity. Topolux takes,
in this order:

1. the flight speed that DJI drones write into the photo (`FlightXSpeed`,
   `FlightYSpeed`, `FlightZSpeed` in the XMP);
2. the velocity from the photo times and the camera positions (EXIF GPS,
   RTK/PPK or a positions file);
3. the velocity from the photo times and the camera centres of the model.

A photo with none of these is not corrected. The angular velocity gets a
prior of 0 ± 0.03 rad/s (about 1.7 °/s), which keeps a hovering block
unchanged.

## When it is applied

`[adjust] rolling_shutter = "auto"` (the default) corrects cameras that the
table below lists as rolling shutter with a measured readout time. Cameras
with a mechanical or global shutter, and cameras that are not in the table,
are left as they are.

| Camera (EXIF model) | Drone | Shutter | Readout | Source |
|---|---|---|---|---|
| FC200 | DJI Phantom 2 Vision+ | rolling | 74 ms | Vautherin et al. 2016 |
| FC300C, FC300S, FC300X | DJI Phantom 3 Standard, Advanced, Professional | rolling | 33 ms | Pix4D |
| FC330 | DJI Phantom 4 | rolling | 33 ms | Pix4D |
| FC350 | DJI Inspire 1, Zenmuse X3 | rolling | 33 ms | Pix4D |
| FC550 | DJI Inspire 1, Zenmuse X5 | rolling | 47 ms | Pix4D |
| L1D-20c | DJI Mavic 2 Pro | rolling | 51 ms | pix-pro measurements |
| L2D-20c | DJI Mavic 3, 3 Classic, 3 Pro | rolling | 16 ms | pix-pro measurements |
| HERO4 Black | GoPro Hero 4 Black | rolling | 30 ms | Vautherin et al. 2016 |
| FC3411 | DJI Air 2S | rolling | unknown | Bruno and Forlani 2023 |
| FC7103 | DJI Mavic Mini | rolling | unknown | Bruno and Forlani 2023 |
| FC6310, FC6310S | DJI Phantom 4 Pro, Pro V2 | mechanical | - | (41 ms when switched to the electronic shutter) |
| FC6310R | DJI Phantom 4 RTK | mechanical | - | |
| ZenmuseP1 | DJI Zenmuse P1 | mechanical | - | |
| M3E | DJI Mavic 3 Enterprise | mechanical | - | |
| Canon PowerShot S110 | senseFly eBee | global | - | Vautherin et al. 2016 |

`topolux shutter` prints the table, and `topolux shutter FC330` looks up one
camera.

For a camera that is not in the table, or a Phantom 4 Pro flown with the
electronic shutter, set the readout time yourself:

```toml
[adjust]
rolling_shutter = true
readout_ms = 41
```

`readout_ms` always wins over the table. `rolling_shutter = false` switches
the correction off, for example for photos taken while hovering
(stop-and-shoot flights) from a drone that writes no flight speed.

On the command line, `topolux run --rolling-shutter on|off|auto` and
`--readout-ms 41` override the project for one run. In the desktop interface
both keys are under **Bundle adjustment** in the settings.

## What uses the correction

- **Bundle adjustment:** the motion of every photo is solved with the other
  parameters, and the poses are written at the middle of the readout.
- **Check points and GCP triangulation:** each measurement uses the camera of
  its own image row.
- **Orthophoto and true orthophoto:** every ground cell is looked up in the
  row of each photo that saw it, with the photo's motion.
- **Control point marking:** predicted target positions in the photos follow
  the motion.
- **Dense matching** uses the corrected mid-readout orientations without the
  motion. The quality report states the image shift that remains there: the
  median over the photos of the largest shift in each photo.
- **Mesh texturing** does not use the motion yet.

## In the report

The quality report has a **Rolling shutter** part under the bundle
adjustment: the readout time used for each camera and why, the number of
photos corrected, the flight speed and where its prior came from, the
fitted speed and turn rate, and the image shift caused by the motion. The
same values are in `topolux_out/adjust/accuracy.json` under
`rolling_shutter`.

## Trying it

`topolux sample DIR --rolling-shutter` renders the sample survey as if taken
in flight at 9 m/s with 2.5 m/s of cross wind by a DJI FC330: every image row
is rendered from where the drone was when the row was read out. On the
default sample, the check point error is 0.7 cm with the correction and
41.5 cm with `--rolling-shutter off`, where the focal length takes up the
motion (1360 px instead of 1400 px).

## Python

```python
import topolux
from topolux.core import rolling_shutter

rolling_shutter.lookup("DJI", "FC330")      # Shutter(model='FC330', rolling=True, readout_ms=33.0, ...)
rolling_shutter.resolve("DJI", "FC6310")    # Readout(seconds=0.0, reason='... mechanical shutter')

project = topolux.Project("survey")
project.config.adjust.readout_ms = 41
project.run(force=["adjust"])
```

`Pose.motion` holds the six motion parameters of a corrected photo and
`Pose.readout` its readout time in seconds; `rolling_shutter.project` and
`rolling_shutter.pose_project` project points with them.
