# Close-range and terrestrial photogrammetry

The close-range mode models buildings, rooms, monuments, excavations,
statues and small objects from photos or videos taken on the ground, with any
camera: a phone, a compact, a mirrorless or DSLR camera, an action camera. It
works indoors and outdoors, and drone images can join the same project.

```
topolux init myproject --mode closerange
topolux run -c myproject
```

Put the photos, videos or both in `myproject/images` (sub folders are fine
with `recursive = true`). Nothing has to be converted first.

## What the mode changes

`[project] mode = "closerange"` changes the defaults below. Any key you set
yourself wins.

| Section | Aerial default | Close-range default |
|---------|----------------|---------------------|
| `[sfm] pairing` | `spatial` (camera positions) | `auto`: all pairs up to 300 photos, otherwise similar-looking images plus neighbouring video frames; video key frames always take the second way |
| `[video] scan` | `false` | `true`: videos in the image folder are used |
| `[mesh] backend` | `auto` (2.5D for nadir flights) | `poisson`: full 3D surface of the dense cloud |
| `[dsm]`, `[dtm]`, `[ortho]`, `[classify]` | on | off |
| `[georef] positions` | `auto` | `auto` (see [GPS](#gps)) |

The result is a textured 3D mesh (OBJ with MTL and JPEG pages, and PLY), the
dense cloud (PLY, LAS) and the HTML report, in metres in a local frame or in a
map CRS when GPS or control points allow it.

## Phone photos and videos

Every format a phone writes is read as it is:

| Files | How they are read |
|-------|-------------------|
| JPEG, PNG, TIFF | Directly. |
| HEIC / HEIF (iPhone, many Android phones) | Converted once to JPEG in the work folder, upright, with EXIF, XMP and GPS kept. |
| RAW (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2, ...) | Developed once to JPEG with the camera white balance, EXIF kept. |
| Video (MP4, MOV, M4V, 3GP, MKV, AVI, MTS, WEBM) | Key frames are picked automatically (below). H.264 and HEVC, 8 and 10 bit, rotated phone videos. |

When a shot exists in two formats (`IMG_1.JPG` and `IMG_1.DNG`), the JPEG is
used. An iPhone Live Photo (`IMG_1.HEIC` with `IMG_1.MOV`) counts as one
photo: the short clip is skipped.

The libraries for this come with Topolux (`opencv-python-headless`,
`pi-heif`, `rawpy`), so there is nothing to install.

### Key frames from video

A video has far more frames than SfM needs, and many are blurred by motion.
Topolux reads up to `max_fps` frames per second and keeps a new frame once
the view has moved by `advance` of the frame width (0.2 by default, about 80 %
overlap between neighbours), choosing the sharpest frame in that stretch.
Standing still adds no frames; walking fast adds more.

Frames go to `<images>/video_<name>/` as JPEG with the camera make, model,
35 mm equivalent focal length, time and the GPS location of the video when the
phone recorded one. Neighbouring frames of one video are matched with each
other, and frames that look alike are matched too, so walking back past the
start closes the loop.

```toml
[video]
files = ["walk.mov"]   # videos outside the image folder
max_fps = 4
advance = 0.2          # smaller: more frames
max_frames = 0         # per video, 0 = no limit
focal_35mm = 26        # when the file does not say (most Android videos)
max_size = 0           # longest side of the saved frames, 0 = full size
```

`topolux frames clip.mov -o frames` extracts the key frames without a
project, to look at them first.

Tips for video: walk slowly and steadily, keep the object in view, avoid
zooming, and use 4K at 30 frames per second when the phone offers it. Photos
are still sharper than video frames; use them when the detail matters.

## Shooting

- Overlap: each point should be seen in at least three photos, from
  directions 10 to 20 degrees apart. Around an object, about 24 to 36 photos
  per ring, and a second ring higher up.
- Keep the zoom fixed. Turning the camera between portrait and landscape is
  fine.
- Plain, shiny or transparent surfaces have no features to match; a pattern
  (tape, chalk, projected light) helps.
- Mixed cameras are fine: each camera model gets its own calibration.

## Scale and axes

Without GPS or control points a model has no scale. Topolux then gives it
one from known distances and puts it in a local frame in metres.

```toml
[scale]
observations = "targets.csv"     # point,image,u,v in pixels
distances = [
  { a = "A", b = "B", length = 1.000 },             # a scale bar
  { a = "C", b = "D", length = 2.345, sigma = 0.002 },
  { a = "A", b = "D", length = 3.120, check = true }, # reported, not used
]
origin = "A"    # optional axes: A at the origin,
x_axis = "B"    # B on +X,
plane = "C"     # C in the XY plane on the +Y side
```

- A distance needs both ends measured in two or more images.
- The scale is a weighted mean of all distances; a distance that disagrees
  with the others is dropped and shown in the report.
- `check = true` distances give the independent accuracy.
- Without axis points, +Z is the up direction of the photos (cameras are
  usually held upright) and the origin is under the middle of the model.

### Coded targets

Printed ArUco markers are found automatically:

```toml
[scale]
targets = "aruco"
dictionary = "DICT_4X4_50"
target_size = 0.10   # printed side in metres
```

Marker 7 becomes point `T7` (its centre) and `T7.0` to `T7.3` (its corners).
With `target_size`, every marker seen in two or more images scales the model
by itself. Target names can be used as axis points and in `distances`.

### Local control points

Points measured with a total station in a local system go in `[control]`
without a CRS (and no `[crs] target`). The model is fitted onto them, and
check points (`role = cp`) give the accuracy.

## GPS

Phone GPS is a few metres off. Over a building that is fine; around a statue
or inside a room it would twist the model. `[georef] positions = "auto"`
(the default) uses the image positions only when they spread over more than
a few times their noise, and the report says when they were left out. Set
`"use"` or `"ignore"` to decide yourself.

## Masks

A mask hides parts of the images: the background, a turntable, people, the
sky. Put PNG masks in a folder and name it:

```toml
[project]
masks = "masks"
```

A mask is named `<image name>.png` (`IMG_1.JPG.png`, also `IMG_1.HEIC.png`
for a phone photo) or `<image stem>.png`, black where the image is to be
ignored. No tie points are taken there, and dense points that fall on masked
pixels in most images that see them are removed.

## Aerial and terrestrial images together

Drone images and ground photos of the same site can be one project, in sub
folders of the image folder:

```toml
[project]
mode = "closerange"
recursive = true
groups = [{ folder = "ground", positions = "none" }]   # phone GPS left out
```

The drone images bring the georeference, the ground photos the facades and
the details under the eaves. Keep `mode = "aerial"` instead when the DSM and
orthomosaic are the main products.

## Full 3D mesh

The Poisson surface follows walls, overhangs and the back of objects.
Normals come from local plane fits turned toward the cameras, so a room
(cameras inside) and an object (cameras outside) both come out right. Surface
far from any dense point is cut away, and the mesh is reduced to
`[mesh] max_faces`. `poisson_depth` sets the detail (11 by default; 9 or 10
for a quick look). The texture comes from the original photos, chosen per
face by visibility and viewing angle.

Without CUDA, the dense cloud is the SfM tie points; the mesh then shows the
shape but little detail.

## Licences

The format libraries are used as Python packages: OpenCV (Apache-2.0) with
its FFmpeg (LGPL on Linux and Windows), libheif and libde265 (LGPL, through
pi-heif) and LibRaw (LGPL, through rawpy). The macOS OpenCV wheels carry an
FFmpeg build that includes GPL parts; this matters only for redistributing a
bundled macOS installer, which then needs the GPL notices and source offer.
