# Photo check

Before processing, Topolux looks at every photo and lists the ones that may
harm the result. Nothing is removed by itself: you decide which photos to
leave out.

```
topolux check -c survey              # warnings, overlap and ground resolution
topolux check -c survey --all        # every photo, also those without warnings
topolux check -c survey --exclude    # leave every photo with a warning out
topolux check -c survey --json       # the full result for scripts
```

The check also runs as the first step of `topolux run` (the `check` step,
`[check] enabled`); it never stops the run. The result is in
`topolux_out/check/check.json`, the coverage map in
`topolux_out/check/coverage.png`, and a "Photo check" section in the report.
In the desktop window the Photo check card on the project page lists the
warnings right after the photos are chosen, with a box to leave each photo
out.

## What is checked

**Blur.** Each photo is matched with the next two photos that overlap it
(the shift between them is predicted from GPS and gimbal angles, so the
match is fast and safe), and the fine detail of the ground both show is
compared in four directions. A sharp photo shows as much detail as its
neighbours; a blurred one clearly less. The weakest direction counts, so
motion blur along the flight line is found too, and a darker or brighter
exposure does not count as blur. Photos at the end of a line, at turns, or
without an overlapping partner are compared by the steepness of their edges
with the photos around them. Warning below `[check] min_sharpness` (half the
detail of the neighbours by default).

**Exposure.** The share of pure white or pure black pixels
(`max_clipped`), and the brightness against the photos around it in EV
(`max_exposure_ev`).

**Copies.** The same file twice, and a photo nearly identical to the one
taken just before it while the drone did not move.

**Metadata.** Photos without GPS among photos with GPS, a different camera
or zoom setting, long pauses in the flight, photos taken near the ground at
take-off or landing, and positions far from all other photos.

**Overlap.** From the GPS positions, the height above the take-off point
(DJI `RelativeAltitude`, or `[check] flight_height`) and the gimbal angles,
over flat ground: the forward overlap along each flight line, the side
overlap with the neighbouring lines, how many photos see each spot, gaps in
the coverage, and the ground sampling distance (GSD). Photos without gimbal
angles are assumed to have the image top pointing along the flight line.
Hilly ground and tall buildings lower the real overlap on the high parts.

## Leaving photos out

`[project] exclude` lists the photos left out:

```toml
[project]
exclude = ["DJI_0008.JPG", "DJI_0013.JPG"]
```

`topolux check --exclude` writes it for you and keeps the rest of the file,
comments included. From Python:

```python
import topolux

prj = topolux.Project("survey")
result = prj.check()
prj.exclude(result.flagged())           # leave them out
prj.exclude(["DJI_0013.JPG"], add=False)  # put one back
```

Results of unchanged photos are kept in `topolux_out/check/pixels.json`, so
a second check is fast.
