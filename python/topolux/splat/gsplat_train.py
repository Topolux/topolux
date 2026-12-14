"""3D Gaussian Splatting training with the gsplat CUDA rasterizer.

This file imports only NumPy, PyTorch and gsplat, so it runs both inside
Topolux (when PyTorch and gsplat are installed there) and as a script in the
Python that Topolux installs for splatting (:mod:`topolux.splat.install`)::

    python gsplat_train.py job.npz result.npz

The job file holds the training views (``image<i>``, ``mask<i>``, ``K``,
``viewmat``), the initial Gaussians and the options (JSON in ``options``).
The script prints ``@progress <fraction> <message>`` lines while it trains
and ``@error <message>`` before it exits with code 2 on a known problem.
"""

from __future__ import annotations

import json
import sys

import numpy as np

GAUSSIAN_KEYS = ("means", "scales", "quats", "opacities", "sh0", "shN")


class TrainError(RuntimeError):
    pass


def ssim(torch, x, y, window: int = 11, sigma: float = 1.5):
    """Mean structural similarity of two (1, 3, H, W) images in [0, 1]."""
    g = torch.exp(-((torch.arange(window, device=x.device) - window // 2) ** 2) / (2 * sigma * sigma))
    g = (g / g.sum()).to(x.dtype)
    w = (g[:, None] * g[None, :]).expand(3, 1, window, window).contiguous()
    conv = lambda a: torch.nn.functional.conv2d(a, w, padding=window // 2, groups=3)  # noqa: E731
    mx, my = conv(x), conv(y)
    sxx, syy, sxy = conv(x * x) - mx * mx, conv(y * y) - my * my, conv(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return s.mean()


def load_cuda_code():
    """Load gsplat's prebuilt CUDA code before training, so that a broken install shows up here.

    gsplat falls back to compiling its CUDA code on the spot when the prebuilt module is missing,
    which needs the CUDA toolkit and a C++ compiler that a user does not have.
    """
    try:
        import gsplat.csrc  # noqa: F401  (the prebuilt module)
        from gsplat.cuda import _backend
    except ImportError as exc:
        raise TrainError(f"gsplat's prebuilt CUDA code does not load ({exc}); "
                         "to install it again: topolux setup splat --force") from exc
    if _backend._C is None or _backend._C.__name__ != "gsplat.csrc":
        raise TrainError("gsplat did not take its prebuilt CUDA code; to install it again: topolux setup splat --force")
    return _backend._C


def train(images, masks, Ks, viewmats, init: dict, opt: dict, progress=None) -> dict:  # pragma: no cover - CUDA
    """Train the Gaussians ``init`` on the views; returns the trained Gaussians as NumPy arrays."""
    try:
        import torch
        from gsplat import rasterization
        from gsplat.strategy import DefaultStrategy
    except ImportError as exc:
        raise TrainError(f"PyTorch and gsplat cannot be loaded: {exc}") from exc
    load_cuda_code()
    device = str(opt.get("device", "cuda"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise TrainError("gsplat needs a CUDA GPU, and PyTorch finds none (is the NVIDIA driver installed?)")
    if not len(images):
        raise TrainError("no training views")
    iterations = int(opt.get("iterations", 7000))
    sh_degree = int(opt.get("sh_degree", 3))
    sh_interval = int(opt.get("sh_degree_interval", 1000))
    ssim_weight = float(opt.get("ssim_weight", 0.2))
    densify = bool(opt.get("densify", True))
    seed = int(opt.get("seed", 0))
    s = float(opt.get("scene_scale", 1.0))
    dev = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
    n = len(init["means"])
    k = (sh_degree + 1) ** 2 - 1
    shn = np.zeros((n, k, 3))
    src = np.asarray(init["shN"]).reshape(n, -1, 3)
    m = min(k, src.shape[1])
    shn[:, :m] = src[:, :m]
    lrs = {"means": 1.6e-4 * s, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
           "shN": 2.5e-3 / 20}
    values = {"means": init["means"], "scales": init["scales"], "quats": init["quats"],
              "opacities": init["opacities"], "sh0": init["sh0"], "shN": shn}
    params = torch.nn.ParameterDict({name: torch.nn.Parameter(t(v)) for name, v in values.items()})
    optimizers = {name: torch.optim.Adam([{"params": params[name], "lr": lr, "name": name}], eps=1e-15)
                  for name, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / iterations))
    strategy = DefaultStrategy(verbose=False, refine_stop_iter=max(iterations // 2, 600),
                               reset_every=3000 if iterations > 6000 else iterations + 1)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=s)
    # views stay on the CPU as uint8 and go to the GPU one at a time
    imgs = [torch.from_numpy(np.ascontiguousarray(a)) for a in images]
    msks = [torch.from_numpy(np.ascontiguousarray(a)) for a in masks]
    Ks_t = [t(a) for a in Ks]
    vms = [t(a) for a in viewmats]
    nv = len(imgs)
    order = rng.permutation(nv)
    last = 0.0
    for step in range(iterations):
        i = int(order[step % nv])
        if step % nv == nv - 1:
            order = rng.permutation(nv)
        gt = imgs[i].to(dev, non_blocking=True).float() / 255.0
        mask = msks[i].to(dev, non_blocking=True)[..., None].float()
        h, w = gt.shape[:2]
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        sh = min(step // sh_interval, sh_degree)
        renders, _, info = rasterization(
            means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]), colors=colors, viewmats=vms[i][None],
            Ks=Ks_t[i][None], width=w, height=h, sh_degree=sh, packed=False)
        img = renders[0].clamp(0, 1) * mask
        gt = gt * mask
        loss = (1 - ssim_weight) * (img - gt).abs().mean()
        if ssim_weight > 0:
            loss = loss + ssim_weight * (1 - ssim(torch, img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        if densify:
            strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        if densify:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        for o in optimizers.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        last = float(loss.detach())
        if progress and (step % 100 == 0 or step == iterations - 1):
            progress((step + 1) / iterations,
                     f"step {step + 1}/{iterations}, {len(params['means'])} Gaussians, loss {last:.4f}")
    out = {name: p.detach().cpu().numpy().astype(np.float64) for name, p in params.items()}
    q = out["quats"]
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    out["loss"] = np.float64(last)
    return out


def explain(exc: BaseException) -> str | None:
    """A plain message for the usual training failures, else None."""
    text = str(exc)
    if "out of memory" in text.lower():
        return ("the GPU ran out of memory; lower splat.image_scale, splat.max_points or splat.max_images, "
                "or close other programs that use the GPU")
    return None


def write_job(path, images, masks, Ks, viewmats, init: dict, opt: dict) -> None:
    arrays = {f"image{i}": np.asarray(a, np.uint8) for i, a in enumerate(images)}
    arrays.update({f"mask{i}": np.asarray(a, bool) for i, a in enumerate(masks)})
    arrays["K"] = np.asarray(Ks, np.float64).reshape(-1, 3, 3)
    arrays["viewmat"] = np.asarray(viewmats, np.float64).reshape(-1, 4, 4)
    arrays.update({f"init_{name}": np.asarray(init[name], np.float64) for name in GAUSSIAN_KEYS})
    arrays["options"] = np.array(json.dumps(opt))
    np.savez(path, **arrays)


def read_job(path):
    with np.load(path, allow_pickle=False) as z:
        n = len(z["K"])
        images = [z[f"image{i}"] for i in range(n)]
        masks = [z[f"mask{i}"] for i in range(n)]
        init = {name: z[f"init_{name}"] for name in GAUSSIAN_KEYS}
        return images, masks, z["K"], z["viewmat"], init, json.loads(str(z["options"]))


def main(argv=None) -> int:  # pragma: no cover - runs in the splatting Python
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--check"]:
        import gsplat
        import torch

        load_cuda_code()
        print(f"@ok torch {torch.__version__} cuda {torch.version.cuda} gsplat {gsplat.__version__}", flush=True)
        return 0
    if len(argv) != 2:
        print("usage: gsplat_train.py job.npz result.npz", file=sys.stderr)
        return 1

    def report(f, msg):
        print(f"@progress {f:.4f} {msg}", flush=True)

    images, masks, Ks, vms, init, opt = read_job(argv[0])
    try:
        out = train(images, masks, Ks, vms, init, opt, report)
    except TrainError as exc:
        print(f"@error {exc}", flush=True)
        return 2
    except Exception as exc:  # noqa: BLE001
        msg = explain(exc)
        if msg is None:
            raise
        print(f"@error {msg}", flush=True)
        return 2
    np.savez(argv[1], **out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
