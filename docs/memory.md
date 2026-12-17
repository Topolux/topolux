# Memory

Topolux works within one memory budget. A large project takes longer on a
small computer, but it does not stop because a grid or a point cloud is
larger than the memory. This page explains the budget for users and sets the
rules that every step, and every new step, follows.

## The budget

| Setting | Meaning |
|---------|---------|
| `[compute] max_memory_gb` | Memory Topolux may use, in GB. 0 (default) = 75 % of the memory available to Topolux. |
| `TOPOLUX_MAX_MEMORY_GB` | Environment variable with the same meaning, for scripts and job schedulers. |

"Available" is the computer's memory, or the limit of the container or job
(Linux cgroup) when that is lower, so Topolux in Docker or on a cluster node
does not plan with memory it cannot get.

Steps that run at the same time (`[compute] parallel_stages`) share the
budget: each gets an equal part.

When a step still runs out of memory, Topolux runs it again with half of its
part, then a quarter, so its pieces get smaller. Only then does it stop, with
a message that names the step, the memory it had and what to change (close
other programs, set a lower `max_memory_gb` so the steps work in smaller
pieces, or choose a coarser resolution for that step).

## Rules for steps

These rules hold for every step that can need more memory than a small
computer has: anything that holds a raster grid, a point cloud, a mesh or many
images.

1. **Size pieces from the budget, not from the data.** Before allocating,
   work out the bytes one piece needs (a band of raster rows, a tile, a chunk
   of points, a batch of images) and take as many as fit:

   ```python
   from topolux.core import memory

   rows = memory.rows_for(ncols * bytes_per_cell)    # raster rows per band
   n = memory.count_for(bytes_per_point)             # points per chunk
   t = tiles.budget_tile(cfg.compute.tile_size, bytes_per_cell)  # tile side
   ```

   A piece takes a quarter of the step's budget by default (`share=0.25`),
   which leaves room for the arrays a step keeps between pieces.

2. **Never hold a whole grid or cloud unless it fits.** Large outputs go to
   `memory.array(shape, dtype)`, which is an ordinary array when it fits and
   a temporary memory-mapped file otherwise (removed with the array). Grids
   that are products are written to the stage folder with
   `tiles.create_grid`. Point clouds are read with
   `topolux.io.cloudsource.PointSource`:

   | Need | Use |
   |------|-----|
   | every point once (gridding, statistics, writing) | `for start, xyz, rgb in source.chunks(): ...` |
   | the points of one area at a time (tiles, bands) | `Buckets(source, key, nkeys)` then `buckets.get([k, ...])` |
   | the points inside a box | `read_region(source, bounds)` |
   | all points together (surface reconstruction, training) | `load_thinned(source, bytes_per_point, what)`, an even selection when they do not fit |
   | bounds, densities | `source.sample()` |

   `Buckets` is an external sort: each chunk is sorted by its key and kept on
   disk, so one bucket is read back from every chunk without the rest. When
   the cloud fits, the source reads it in one chunk and the buckets stay in
   memory: small projects take the plain path.

3. **The same result at any budget.** Tiles carry a halo as wide as the
   step's neighbourhood (hole filling, voxel features), and grids that span
   tiles (the voxel grid of the classification, building footprints) are fixed
   for the whole area, so the tiled result equals the one-pass result. Where a
   step has to thin (meshing, splats, a volume over a very large polygon), it
   logs how much it kept.

4. **Single precision where it is enough.** Heights and coordinates in the
   local frame, slopes, weights and colours are float32; sums and
   accumulations are float64.

5. **Let the pipeline retry.** Do not catch `MemoryError` inside a step. The
   pipeline (`core/pipeline.py`) runs each step in `memory.retry_smaller`,
   which lowers the budget and calls the step again; since the step sizes its
   pieces from `memory.active()`, the second run uses smaller ones.

6. **Test under the smallest budget.** `memory.limit(64 * 2**20)` runs a
   block with a 64 MB budget. A new step gets a test that runs it under that
   limit and compares the result with the unlimited run
   (`tests/test_memory.py`, and `test_same_products_under_the_smallest_memory_budget`
   in `tests/test_pipeline_e2e.py` for the whole pipeline).

## What each step does

| Step | Large data |
|------|------------|
| Dense matching | SGM matches as many pairs at once as fit in half of the budget |
| DSM | dense cloud read in chunks and sorted into tiles; tiles sized so the points around one tile fit; a grid above 2 billion cells is made at the next coarser resolution (logged) |
| DTM | lowest points gathered chunk by chunk on the filter grid; ground points sorted into bands of rows |
| Classification | whole cloud when it fits; else tiles with a two-voxel halo and one footprint grid for the whole area |
| Point cloud files | LAS written chunk by chunk; COPC when the cloud fits, else LAZ written block by block |
| Mesh, splats | an even selection of the dense cloud when it does not fit |
| Orthomosaic, thermal, multispectral | tiles sized from the budget, mosaic in a file-backed array or streamed |
| Contours | block means and statistics read in bands of rows |
| Volumes | a polygon window too large for the budget is worked on coarser cells (logged) |
| GeoTIFF writing | bands of rows sized from the budget |
| Large blocks | adjusted as one block (aligned in parts joined into one model when the alignment alone does not fit), then split into parts from the dense cloud on and merged (`[compute] split`, [large-data.md](large-data.md)) |
| 3D view, 3D drawing | point clouds through an octree read from disk node by node within a point budget; meshes simplified above a face budget ([viewing.md](viewing.md)) |
