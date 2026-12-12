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
(Apache-2.0) and needs PyTorch with a CUDA GPU:

```bash
pip install "topolux[splat]"
topolux doctor     # the gsplat line says whether it can run
```

Install the PyTorch build that matches your CUDA version first if pip picks
the wrong one. Other trainers can be added as plugins in the
`topolux.splat` entry-point group (see [Plugins](plugins.md)); a trainer
gets the views and the starting Gaussians and returns trained ones.

## How it works

1. The starting Gaussians sit on the dense cloud (or the sparse points),
   sampled down to `max_points`, each as wide as the local point spacing.
2. Every registered image is resampled to a pinhole camera with the lens
   distortion removed, at `image_scale` of its size. Pixels outside the
   original image are masked out of the loss.
3. gsplat optimises positions, shapes, opacities and colours with an L1 and
   SSIM loss, splits and clones Gaussians where the error is large and
   prunes transparent ones (its default strategy). View-dependent colour
   grows to `sh_degree` spherical harmonics during training.

## Keys

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `false` | Run the stage. |
| `backend` | `"gsplat"` | Trainer plugin. |
| `iterations` | `7000` | Training steps; one image per step. |
| `sh_degree` | `3` | View-dependent colour, 0 (none) to 3. |
| `image_scale` | `0.5` | Training image size. The views are kept in memory, so lower it for large flights. |
| `max_images` | `0` | Use at most this many images, spread over the flight; 0 = all. |
| `max_points` | `1000000` | Starting Gaussians. |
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
