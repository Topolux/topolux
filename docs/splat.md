# Gaussian splatting

The `splat` stage trains a 3D Gaussian Splatting model of the scene: millions
of small coloured ellipsoids that render the site photorealistically from
any viewpoint, including facades and fine structures that a DSM or a mesh
loses. It is off by default.

```toml
[splat]
enabled = true
iterations = 7000   # 30000 for the best quality
```

## Requirements

The built-in trainer uses [gsplat](https://github.com/nerfstudio-project/gsplat)
(Apache-2.0) and needs PyTorch with an NVIDIA GPU. Nothing has to be set up:
on Windows and Linux (x86-64) the first project with splatting turned on
downloads a Python of its own into the Topolux data folder, with PyTorch 2.4.1
(CUDA 12.4) and gsplat 1.5.3 (about 3 GB to download, 6 GB on disk), and trains
there as a separate program. The NVIDIA driver must be 527.41 or newer on
Windows, 525.60.13 or newer on Linux.

```bash
topolux setup splat            # download it ahead of time
topolux setup splat --remove   # delete it
topolux doctor                 # the gsplat line says whether it can run
```

When PyTorch and gsplat are already installed in the Python that runs
Topolux (`pip install "topolux[splat]"`), they are used instead, which is the
way on macOS and other platforms. `TOPOLUX_NO_DOWNLOAD=1` stops the download.
The training images are sized to the memory budget by default (see below), and
a run that fills the GPU memory starts again with smaller images and fewer
Gaussians, so no setting has to be lowered by hand. Other trainers can be added as plugins in the
`topolux.splat` entry-point group (see [Plugins](plugins.md)); a trainer
gets the views and the starting Gaussians and returns trained ones.

## How it works

1. The starting Gaussians sit on the dense cloud (or the sparse points),
   sampled down to `max_points`, each as wide as the local point spacing.
2. Every registered image is resampled to a pinhole camera with the lens
   distortion removed, at `image_scale` of its size (by default a scale that
   gives a long side of about 1600 pixels). When the views would not fit in
   their share of the memory budget, the scale is lowered first (to a long side
   of 800 pixels at least) and then fewer images, spread evenly over the block,
   are used. The log names the choice. The views are read from disk one at a
   time while they are handed to the trainer.
3. gsplat optimises positions, shapes, opacities and colours with an L1 and
   SSIM loss, splits and clones Gaussians where the error is large and
   prunes transparent ones (its default strategy). Splitting and cloning stop
   at `max_gaussians`, by default the number that fits in part of the free GPU
   memory. View-dependent colour grows to `sh_degree` spherical harmonics
   during training.
4. When the GPU runs out of memory, training starts again with images and a
   Gaussian limit 30 % smaller, at most twice.

## Keys

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `false` | Run the stage. |
| `backend` | `"gsplat"` | Trainer plugin. |
| `iterations` | `7000` | Training steps; one image per step. |
| `sh_degree` | `3` | View-dependent colour, 0 (none) to 3. |
| `image_scale` | `0` | Training image size as a scale of the photos; 0 = automatic, a long side of about 1600 pixels. Lowered when the views do not fit the memory budget. |
| `max_images` | `0` | Use at most this many images, spread over the flight; 0 = all that fit the memory budget. |
| `max_points` | `1000000` | Starting Gaussians. |
| `max_gaussians` | `0` | Splitting and cloning stop at this many Gaussians; 0 = from the free GPU memory. |
| `ssim_weight` | `0.2` | Weight of the SSIM term in the loss. |
| `densify` | `true` | Split, clone and prune Gaussians during training. |
| `device` | `"cuda"` | PyTorch device. |
| `seed` | `0` | Random seed. |

## Outputs (`splat/`)

- `splats.ply`: the model in the PLY layout of the reference 3DGS code, which
  web and desktop splat viewers open directly.
- `frame.json`: CRS and offset; true coordinates are the PLY coordinates
  plus the offset (the model is stored near the origin so that 32-bit floats
  keep millimetres).
- `metrics.json`: number of Gaussians, views and steps.
