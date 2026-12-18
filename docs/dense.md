# Dense matching speed

The dense stage turns the oriented images into a dense point cloud. It is
usually the longest step, so `[dense] preset` sets how much detail to trade
for time.

```toml
[dense]
preset = "balanced"   # "fast", "balanced" or "quality"
backend = "auto"      # "sgm", "colmap", "hybrid" or "sparse"
```

## Two engines

| Engine | Runs on | Made for | Picked by `auto` |
|---|---|---|---|
| `sgm` semi-global matching | CPU, all cores | nadir surveys | nadir blocks with `fast` or `balanced`; every block when COLMAP has no CUDA |
| `colmap` PatchMatch stereo | NVIDIA GPU | oblique, close-range and final products | the `quality` preset and blocks that are not nadir, when COLMAP has CUDA |
| `sparse` | anywhere | | only when there are no tie points to match from |

A block counts as nadir when it is georeferenced and at least 80 % of the
images look within 20 degrees of straight down.

### SGM

For each image SGM picks the neighbours it shares the most tie points with
at a useful angle (best between 8 and 30 degrees), rectifies each pair,
matches it with OpenCV's semi-global block matching and triangulates the
disparities. The search range of each pair comes from the tie points both
images see, so no setting is needed for the flight height or the relief.
The clouds of all pairs go into a voxel grid in the compiled core; a voxel
is kept when enough pairs agree on it (the voxels just above and below
count too), which removes most wrong matches. The voxel size is about two
matching pixels on the ground, or `resolution` when it is set. Three pairs
are matched at the same time (OpenCV and the image loading release Python's
lock; fewer when `[compute] max_memory_gb` would be exceeded), and the results are fused in a fixed order, so a run gives the same
cloud every time.

| | `fast` | `balanced` | `quality` |
|---|---|---|---|
| Image size | as for PatchMatch below | | |
| Partners per image (`pairs_per_image`) | 1 | 2 | 3 |
| Pairs that must agree (`min_pairs`) | 1 | 2 | 2 |
| Block size | 5 | 5 | 3 |

On a synthetic nadir block of 2400 x 1800 px images, SGM matches and fuses a
pair in about 0.7 s on four CPU cores, with half of the points within 0.6
pixels of the true surface. For the 86-image test flight below that should
come to a few minutes against 44 minutes of PatchMatch on a laptop GPU; this
estimate is not yet measured on the real images.

### Census SGM on the GPU

With an NVIDIA GPU, SGM matches with its own census matcher in CUDA
(`[dense] sgm_matcher`, `auto` by default): a 9 x 7 census transform,
Hamming costs summed over 5 x 5 pixels, aggregation along 8 paths,
sub-pixel winner-takes-all with a uniqueness test and a left-right check.
The same kernels are compiled for the CPU (OpenMP) and have a NumPy twin;
the CPU and NumPy results are equal bit for bit, and the GPU is checked
against the CPU each time it starts. A GPU that fails the check, runs out of
memory on a pair or is not there leaves the pair to OpenCV on the CPU, so
the result never depends on the GPU being present. `TOPOLUX_CUDA=0` turns the
GPU off. The kernels ship as PTX and are loaded through the NVIDIA driver,
so neither the CUDA toolkit nor a CUDA build of COLMAP is needed; `topolux
doctor` shows whether the GPU is used.

On a synthetic 640 x 480 pair with known depth, census SGM and OpenCV give:

| Matcher | Valid pixels | Within 1 px | Within 0.5 px | Median error | RMSE |
|---|---|---|---|---|---|
| OpenCV SGBM | 99.7 % | 99.65 % | 92.3 % | 0.181 px | 0.458 px |
| Census SGM | 98.6 % | 99.49 % | 90.7 % | 0.188 px | 0.407 px |

SGM needs texture. Water, snow, glass and very smooth or repeating
surfaces stay empty or noisy; PatchMatch (`backend = "colmap"`) handles them
somewhat better.

## The PatchMatch presets

| | `fast` | `balanced` (default) | `quality` |
|---|---|---|---|
| Image size | 1/4 of the camera, at most 1600 px | 1/3, at most 2400 px | 1/2, at most 2400 px |
| Geometric pass | off | on, 2 iterations | on, 5 iterations |
| Iterations (photometric) | 3 | 4 | 5 |
| Window radius / step | 4 / 2 | 5 / 1 | 5 / 1 |
| Sampled images per pixel | 8 | 10 | 15 |
| Source images per depth map | 8 | 10 | 20 |
| View selection | each point in 4 depth maps | each point in 5 depth maps | off |
| Fusion: agreeing depth maps | 3 | 4 | 5 |

The image size never goes below 800 pixels or above the camera's own size.
`fast` follows COLMAP's own medium quality mode (window 4 with step 2, fewer
samples, no geometric pass). `quality` is COLMAP's default PatchMatch at
COLMAP's high quality size.

Any key set in `[dense]` wins over the preset, for example:

```toml
[dense]
preset = "balanced"
max_image_size = 2000     # pixels, longest side
geom_consistency = false
```

`resolution = 0.05` (metres) sets the image size from the ground sampling
distance instead: with 1.5 cm GSD the images are matched at 30 % of their size.

## What makes it faster

- **Image size.** Time grows with the number of pixels: 1500 pixels instead
  of 2000 takes about 56 % of the time.
- **Geometric pass.** COLMAP first computes every depth map from the photos
  alone (photometric), then once more checking each map against its
  neighbours (geometric). The second pass cleans the cloud but cost 25 of 43
  minutes in a test flight. `balanced` starts it from the photometric maps
  and runs 2 iterations instead of 5.
- **Matching cost.** Each pixel compares a window of pixels with sampled
  source images for several depth guesses per iteration. A window step of 2
  uses a quarter of the window pixels; fewer samples, source images and
  iterations cut the rest.
- **View selection.** In a block with 80 % forward and 70 % side overlap
  every spot of the ground is seen by about 15 images, so depth maps of
  every image repeat each other. Topolux picks the images whose depth maps
  see every sparse point at least `min_views` times; images at the edges of
  the block are always kept. All images still serve as source images of
  the photometric pass. The geometric pass checks each depth map against the
  other selected images that share most tie points with it, seen from
  directions at least 1° apart; a depth map that shares none is left out of
  that check and of the cloud. `view_selection = false` makes a depth map
  for every image.
- **Several jobs per GPU.** PatchMatch sweeps an image one row or column at
  a time with one GPU thread per pixel of that row, so one job keeps only a
  small part of a GPU busy (a 2000-pixel run used about 1 GB of a 6 GB
  card). `workers = 0` (default) runs up to three jobs on each GPU, as many
  as its free memory allows; `workers = 2` fixes two.

## When COLMAP stops on an error

A COLMAP PatchMatch run that stops on an error is handled step by step:

- When every depth map of the pass was written before it stopped, the
  dense step goes on with them and the log says how COLMAP stopped.
- Otherwise the missing maps are computed in a second run with one GPU job
  (COLMAP skips the maps that exist).
- When the geometric pass still misses more than half of its maps, the
  cloud is fused from the photometric maps, which are not checked against
  each other and give a noisier cloud; with half or more, from the
  geometric maps that exist. The log says which.
- When the photometric pass still misses more than half of its maps, the
  step stops with the exit code in plain words, COLMAP's last error lines
  and what to change (`workers = 1`, a faster preset or a smaller
  resolution).

Before PatchMatch, every image of the model must have an undistorted copy;
an image COLMAP could not read stops the step with its name.

## Estimates for a test flight

86 nadir images of 20 MP (DJI FC6310 at 55 m, 1.5 cm GSD) on an RTX 4050
Laptop with 6 GB. Measured with Topolux 1.2 at 2000 pixels with the
geometric pass: PatchMatch 43 minutes (17 photometric, 25 geometric), fusion
41 seconds, all other stages 3.5 minutes together.

The other rows are estimates for one GPU job from the number of cost
evaluations; they leave out the fixed cost of reading images for each depth
map and the gain from several jobs, which still has to be measured.

| Settings | Depth maps | PatchMatch, estimated |
|---|---|---|
| Topolux 1.2, 2000 px, geometric pass (measured) | 86 | 43 min |
| 1.2 with `max_image_size = 1500`, `geom_consistency = false` | 86 | about 10 min |
| `quality` | 86 | about 60 min |
| `balanced` | about 67 | about 10 min |
| `fast` | about 53 | 1 to 3 min |

`topolux bench-dense` measures the presets on your own data and computer:

```
topolux bench-dense -c my_project --views 6
```

It runs the project up to the orientation (finished stages are skipped),
times 6 depth maps near the middle of the block with each preset, writes
into `topolux_out/bench` and prints the time per depth map and the
estimated time for the whole block.

## Resuming and changed settings

COLMAP skips every depth map that already exists. Topolux therefore keeps
the depth maps of an earlier run only when the settings and the sparse model
are the same, so a cancelled run resumes where it stopped, and starts from
an empty folder otherwise. `reuse = false` always starts from an empty folder.

With Topolux 1.2 and earlier, delete `topolux_out/dense/work/colmap_dense`
before you rerun with other dense settings.
