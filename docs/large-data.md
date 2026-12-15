# Large data

Topolux processes blocks of any size on the computer it runs on. Four parts
work together:

- a **memory limit** that every heavy step sizes its work from,
- **blocks in parts**: a block that would need more memory than allowed is
  split, processed part by part and merged in one `topolux run`,
- **dense matching on the GPU** (census SGM in CUDA) when an NVIDIA GPU is
  there,
- **point cloud files** that other programs stream: COPC and LAZ.

## Memory limit

`[compute] max_memory_gb` (or `TOPOLUX_MAX_MEMORY_GB`) is the memory
Topolux may use; by default 75 % of the memory available to it, which is the
computer's memory or a container or job limit when that is lower. Raster
bands and tiles, chunks of points, SGM pairs matched at once and the COPC
writer are all sized from it, steps that run side by side share it, and a
step that still runs out of memory runs again in smaller pieces before
Topolux stops with a message. Each step hands its memory back to the system
when it ends. The rules every step follows are in [memory.md](memory.md).

## Blocks in parts

With `[compute] split = "auto"` (the default) a run first estimates the
peak memory of the whole block from the number and size of the photos.
When the estimate is above the limit, the run splits the block into
overlapping parts that each fit, processes them one after another and
merges their DSM, DTM, orthomosaic and clouds. The progress shows three
steps: split, parts and merge. A block that fits always runs in one piece.

| Setting | Default | Meaning |
| --- | --- | --- |
| `split` | `auto` | `off` always runs in one piece. |
| `images_per_submodel` | 0 | Photos per part; 0 = from the memory limit. |
| `submodel_overlap` | 50 m | Shared area around each part. |

To run the parts on several machines, see [large projects in
parts](distributed.md).

### The estimate

    peak = 0.5 GB + photos x (features x 1250 B + dense pixels x 0.06 x 170 B)

- *features*: SIFT features per photo, about 0.0054 per pixel of the photo
  as it is aligned (at most 3200 px on the long side), up to `[sfm]
  max_num_features` (8192). A 20 MP photo reaches the cap.
- *dense pixels*: pixels of a photo as the dense step matches it (the
  preset's scale, or `[dense] max_image_size`). The fused cloud holds about
  0.06 points per such pixel.

For 400 photos of 20 MP with the default settings this gives about 12.7 GB,
so a computer with 32 GB runs them in one piece and one with 16 GB in parts.

## Measured memory

`benchmarks/large_block.py` renders a synthetic nadir block of 640 x 480
photos, runs it in one piece with the default settings and records the time
and the peak memory of each step. On a 4-core container with a 13.3 GB
limit:

| Photos | Dense points | Time | Peak memory | Estimate |
| --- | --- | --- | --- | --- |
| 36 | 0.74 million | 28 s | 0.68 GB | 0.67 GB |
| 144 | 2.72 million | 158 s | 1.12 GB | 1.20 GB |
| 400 | 7.28 million | 446 s | 1.76 GB | 2.44 GB |

Alignment and bundle adjustment peak at 1.3 GB for 400 photos; the dense
cloud and the steps after it (rasters, ground filter, classes, COPC) at
1.7 GB. With `max_memory_gb = 2` every step of the 400-photo block stays
under 1.4 GB.

```
python benchmarks/large_block.py --lines 20 --per-line 20 --split off --out block400
python benchmarks/large_block.py --lines 20 --per-line 20 --max-memory 2 --out block400
```

## Dense matching on the GPU

With an NVIDIA GPU the SGM engine matches with its own census matcher in
CUDA (`[dense] sgm_matcher = "auto"`); without one, or when the GPU fails its
start check or runs out of memory on a pair, OpenCV matches on the CPU. The
GPU needs only the NVIDIA driver. See [dense matching](dense.md#census-sgm-on-the-gpu).

## Point cloud files

Every cloud (dense, ground, classified) is written as LAS chunk by chunk,
and next to it, as `[cloud] formats` asks:

- `copc`: a Cloud Optimized Point Cloud (`.copc.laz`), an octree in one LAZ
  file that viewers and web maps read part by part. One COPC file sorts every
  point in memory, so a cloud that does not fit the limit is written as LAZ
  instead, with a warning.
- `laz`: compressed LAS, written block by block.

Topolux reads LAS 1.0 to 1.4 (point formats 0 to 10) and LAZ piece by
piece, for example a laser scan to [compare](compare.md) the dense cloud
with.
