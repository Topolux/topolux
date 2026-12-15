# Oblique and multi-camera blocks

Topolux processes oblique photos together with nadir ones: five-camera
oblique heads, a single camera turned by the gimbal (DJI Smart Oblique and
Mavic 3 Enterprise oblique capture), and blocks that combine a low oblique
flight with a high nadir flight, as cadastre and city projects do. Everything
goes into one alignment and one bundle adjustment, and the main product of
such a block is a textured 3D mesh with walls and eaves.

## Five-camera oblique heads (rigs)

A rig is a set of cameras fixed to each other that take their photos at the
same moment. Put each camera's photos in its own sub folder of the images
folder, as the heads write them:

```
images/
  nadir/IMG_0001.JPG  IMG_0002.JPG ...
  forward/IMG_0001.JPG ...
  backward/ ...
  left/ ...
  right/ ...
```

With `[rig] mode = "auto"` (the default) Topolux finds the rig by itself
when the photos of one moment share a file name or a capture time. A preset
names the cameras and their nominal tilts:

```toml
[rig]
preset = "oblique-5x45"   # or "oblique-5x30"; topolux rigs lists them
```

or on the command line: `topolux run --rig on --rig-preset oblique-5x45`.

How it is solved:

- **One pose per moment.** The photos of one frame take the pose of the
  reference camera (the one looking most straight down), and every other
  camera is tied to it by a rotation and an offset that are the same for all
  frames. Five photos give one pose instead of five, which ties the tilted
  photos firmly to the nadir ones.
- **Rig constants are solved.** The rotations and offsets of the cameras are
  unknowns of the bundle adjustment, started from the median of the relative
  poses that structure from motion found; the preset's nominal values are
  used as priors only when `rotation_sigma_deg` / `offset_sigma_m` are set,
  or held with `constants = "fixed"`. The report gives each camera's
  rotation and offset with their standard deviations, and how much the
  cameras moved against each other before the rig was imposed.
- **Folders that are not part of the head stay single photos.** With a
  preset, only folders named like its cameras (`nadir`, `forward`,
  `backward`, `left`, `right`) belong to the rig; a `high` folder with a
  second flight, say, is adjusted in the same block, each photo with its
  own pose. With other folder names, every sub folder is a camera, or name
  them in `[[rig.sensors]]` (`name`, `folder`, `rotation_deg`, `offset_m`).
- Rolling shutter correction is switched off for rig photos.

Sensor rotations are omega, phi, kappa in degrees about the reference
camera's axes (x to the right of the image, y down, z along the view);
offsets are the camera centre in those axes, in metres.

## DJI Smart Oblique and Mavic 3 Enterprise

The presets `dji-p1-smart-oblique` and `dji-m3e-oblique` are **not rigs**:
one camera is turned by the gimbal and takes its photos one after another,
so there is nothing fixed to share between photos. The preset only marks
the block as oblique; matching and dense matching then treat it as below.

## Matching nadir and oblique photos

Photo pairs are chosen by where each camera looks, not where it is: the
centre of each photo's ground footprint comes from its position, gimbal
angles and height, and photos are paired with the photos whose footprints
are near and whose viewing directions differ by less than 120 degrees.
Photos of one rig frame are also paired with the four nearest frames. The
report names the pairing as `spatial-oblique`.

## Dense matching

`[dense] backend = "auto"` picks by the share of near-vertical photos (tilt
up to 20 degrees):

| Block | With a CUDA build of COLMAP | Without |
|-------|-----------------------------|---------|
| Nadir flight (80 % or more vertical) | SGM | SGM |
| Mixed nadir and oblique | `hybrid`: SGM for the vertical photos, PatchMatch for the tilted ones | SGM |
| All oblique, close range, `quality` preset | PatchMatch | SGM |

In `hybrid` mode PatchMatch computes depth maps only for the tilted photos
(the vertical ones still serve as their source images) and SGM matches the
vertical pairs; the two clouds are joined. SGM never pairs photos whose
viewing directions differ by more than 45 degrees, or whose distances to
the ground differ by more than 1.5 times, so a 150 m oblique flight and a
400 m nadir flight are never matched against each other by SGM: each is
matched within itself, and the bundle adjustment ties them together.

## Mesh

`[mesh] backend = "auto"` meshes a block where a fifth or more of the photos
look obliquely as a full 3D surface of the dense cloud (screened Poisson),
so facades, eaves and overhangs are in the mesh, and textures it from the
original photos, each face from the photo that sees it best. Nadir flights
keep the faster 2.5D mesh of the DSM. The textured mesh (`mesh/mesh.obj`) and
the point cloud are the base for drawing building outlines and roof lines;
drawing directly on the mesh and the oblique photos comes in 1.18.

## Cadastre blocks: low oblique and high nadir together

A typical cadastre renewal flies a five-camera head at about 150 m over the
village and a nadir camera at 350 to 400 m over the wider area. Put both in
one project:

```
images/
  nadir/ forward/ backward/ left/ right/   # the oblique head, 150 m
  high/                                    # the nadir camera, 400 m
```

```toml
[rig]
preset = "oblique-5x45"
```

The head becomes a rig, the high photos are single photos in the same
adjustment, ground control and check points are measured in both, and the
products (point cloud, DSM, orthomosaic, textured mesh) come out in one
coordinate system. Where the two flights share few matches, mark a few
**manual tie points** on the Points page (below).

`topolux sample --rig --high-nadir 100` makes a small synthetic block of
this kind to try: a five-camera head at 40 m and a nadir camera at 100 m
over a town. In a run of it, all 39 photos were oriented, the check points
came back within 2 mm, the camera rotations of the head within 0.2 degrees,
and no SGM pair mixed the two heights.

## Manual tie points

On the **Points** page, **New tie point** adds a point without coordinates
(MTP1, MTP2, ...). Mark it in a few photos, for example a roof corner in a
nadir photo and in two oblique ones, or the same corner from both flying
heights. The bundle adjustment triangulates it and ties those photos
through it; it never fixes the model like a GCP. In a control file, the
role `mtp` marks such a point. The report lists each tie point with its
photos, reprojection error and adjusted coordinates.

## Synthetic results

On the five-camera sample (`topolux sample --rig`, 12 frames, 60 photos):
with the rig the horizontal camera centre errors are about three times
smaller (heights about the same) and the check point height error drops from
2.6 mm to 1.0 mm compared with the same photos processed one by one
(`[rig] mode = "off"`). These are rendered
photos with exact geometry; real heads add vibration, time offsets and lens
changes, so judge real blocks by their check points.
