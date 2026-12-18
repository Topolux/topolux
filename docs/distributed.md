# Large projects in parts

A flight with thousands of images can be cut into submodels that run on
their own, in parallel on one machine or on several machines, and are merged
into one DSM, DTM, orthomosaic and point cloud at the end.

On one machine nothing of this is needed: `topolux run` (and **Process** in
the interface) splits, runs and merges by itself when the block needs more
memory than allowed. See [Large data](large-data.md). The commands below are
for several machines, or to choose the parts yourself.

```
topolux split -c survey --images-per-model 300 --overlap 50
topolux run-split -c survey --workers 2          # run every submodel here, then merge
```

or, with the project folder on a shared disk:

```
topolux worker survey      # on each machine, as many as you like
topolux merge -c survey    # once every submodel is done
```

## How the area is cut

`split` runs the import stage of the parent project for the camera positions
(from the EXIF, a positions file or the `gnss` stage) and cuts the area in
the target CRS: the longer side is halved at the median camera until every
part has at most `--images-per-model` cameras. Each part is a **core box**.
A submodel takes every camera inside its core box grown by `--overlap`
metres, so neighbouring submodels share images and tie points along the cut.
Images without a position go with the image before them in name order.

Every submodel is a normal Topolux project in
`<workdir>/submodels/sm_NNN/` with:

- `topolux.toml`: the parent settings, with absolute paths, the same target
  CRS and `[project] image_list = "images.txt"`;
- `images.txt`: the images of the submodel, relative to the image folder.
  For multispectral projects every band of a capture is listed.

With `[positions] source = "gnss"`, the submodels read the camera positions
the parent's GNSS stage wrote, so GNSS processing runs once.

`split.json` lists the submodels with their core boxes, and `jobs.txt` has
one `topolux run` line per submodel for other job schedulers (Slurm and the
like).

## Workers

A worker claims a submodel by creating its `.lock` folder, which is atomic
on local and network file systems, runs it, writes `done.json` (or
`failed.json` with the error) and takes the next free one until none is
left. Workers on different machines need only the shared folder; they do not
talk to each other.

| Option | Meaning |
|--------|---------|
| `--threads N` | Threads per worker. `run-split` gives each of its workers an equal share of the cores by default. |
| `--retry-failed` | Run submodels that failed before again. |
| `--unlock` | Clear claims left by a worker that was stopped (only when no worker is running). |

`topolux worker` prints the state of every submodel (pending, running, done,
failed) and exits with 0 when all are done. A finished submodel is cached
like any project, so running it again costs nothing.

Worker processes started by `run-split` load plugins through entry points.
Plugin modules that are not installed as a package can be named in the
`TOPOLUX_PLUGINS` environment variable (comma separated).

## Merge

`merge` reads the finished submodels and writes `<workdir>/merged/`:

| File | What it is |
|------|------------|
| `dsm.tif`, `dtm.tif` | Heights on one grid at the finest submodel resolution, aligned to multiples of it. |
| `orthomosaic.tif` | RGBA orthomosaic. |
| `cloud.las` | The classified cloud of each submodel (or the dense cloud), cut to its core box, so no point is doubled. |
| `mesh/mesh.obj`, `mesh/mesh.ply` | One mesh of the block: from each submodel's textured mesh, the faces whose centre lies in its core box. The texture pages stay as written by the submodels: they are linked into `mesh/` where the file system allows it, otherwise the material file refers to them in the submodel folders. |
| `tiles3d/` | `mesh.glb` and the 3D Tiles of the joined mesh and the merged cloud (`[tiles3d]`), written once for the block; the submodels write none. |
| `*_preview.png`, `metrics.json` | Previews and the merge summary. |

Where submodels overlap, each cell is a weighted mean: a submodel's weight
grows from the edge of its core box inwards over `--blend` metres (half the
overlap by default), so seams fade out instead of showing a step. Merging is
done in windows of 2048 cells and reads only the source tiles a window
needs, so the merged rasters can be larger than memory.

Unfinished submodels are left out with a warning; run `merge` again once
they are done. The mesh and the 3D Tiles are written again only when the
submodels' meshes, the merged cloud or the `[tiles3d]` settings changed. A
project merged by an earlier release, whose meshes stayed in the submodels,
gets its joined mesh the first time it is opened.

## Python

```python
from topolux.distributed import merge, run_submodels, split

out = split("survey/topolux.toml", max_images=300, overlap=50)
run_submodels(out, workers=2)
metrics = merge(out)
```
