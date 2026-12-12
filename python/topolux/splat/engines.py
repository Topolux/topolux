"""Gaussian splatting trainers (``topolux.splat`` registry).

A trainer turns the training views and the initial Gaussians into trained
Gaussians in the same frame. The built-in ``gsplat`` trainer uses the gsplat
library (Apache-2.0) and needs PyTorch with a CUDA GPU; install it with
``pip install topolux[splat]``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from topolux.core.registry import SPLAT_BACKENDS
from topolux.splat.gaussians import Gaussians
from topolux.splat.views import View

log = logging.getLogger(__name__)


class SplatError(RuntimeError):
    pass


@dataclass
class TrainOptions:
    iterations: int = 7000
    sh_degree: int = 3
    sh_degree_interval: int = 1000  # one more SH degree every so many steps
    ssim_weight: float = 0.2
    densify: bool = True
    device: str = "cuda"
    seed: int = 0
    scene_scale: float = 1.0


@runtime_checkable
class SplatBackend(Protocol):
    name: str

    def train(self, views: list[View], init: Gaussians, opt: TrainOptions,
              progress: Callable[[float, str], None] | None = None) -> Gaussians: ...


def _ssim(torch, x, y, window: int = 11, sigma: float = 1.5):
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


@SPLAT_BACKENDS.register("gsplat")
class GsplatTrainer:
    """3D Gaussian Splatting with the gsplat CUDA rasterizer and its default densification."""

    name = "gsplat"

    def train(self, views, init, opt, progress=None):  # pragma: no cover - needs a CUDA GPU
        try:
            import torch
            from gsplat import rasterization
            from gsplat.strategy import DefaultStrategy
        except ImportError as exc:
            raise SplatError("the gsplat trainer needs PyTorch and gsplat: pip install topolux[splat]") from exc
        if opt.device.startswith("cuda") and not torch.cuda.is_available():
            raise SplatError("the gsplat trainer needs a CUDA GPU; none is available")
        if not views:
            raise SplatError("no training views")
        dev = torch.device(opt.device)
        torch.manual_seed(opt.seed)
        rng = np.random.default_rng(opt.seed)
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
        k = (opt.sh_degree + 1) ** 2 - 1
        shn = np.zeros((len(init), k, 3))
        m = min(k, init.shN.shape[1])
        shn[:, :m] = init.shN[:, :m]
        s = opt.scene_scale
        lrs = {"means": 1.6e-4 * s, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
               "shN": 2.5e-3 / 20}
        values = {"means": init.means, "scales": init.scales, "quats": init.quats, "opacities": init.opacities,
                  "sh0": init.sh0, "shN": shn}
        params = torch.nn.ParameterDict({n: torch.nn.Parameter(t(v)) for n, v in values.items()})
        optimizers = {n: torch.optim.Adam([{"params": params[n], "lr": lr, "name": n}], eps=1e-15)
                      for n, lr in lrs.items()}
        sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / opt.iterations))
        strategy = DefaultStrategy(verbose=False, refine_stop_iter=max(opt.iterations // 2, 600),
                                   reset_every=3000 if opt.iterations > 6000 else opt.iterations + 1)
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state(scene_scale=s)
        # views stay on the CPU as uint8 and go to the GPU one at a time
        imgs = [torch.from_numpy(v.image) for v in views]
        masks = [torch.from_numpy(v.mask) for v in views]
        Ks = [t(v.K) for v in views]
        vms = [t(v.viewmat) for v in views]
        order = rng.permutation(len(views))
        last = 0.0
        for step in range(opt.iterations):
            i = int(order[step % len(views)])
            if step % len(views) == len(views) - 1:
                order = rng.permutation(len(views))
            gt = imgs[i].to(dev, non_blocking=True).float() / 255.0
            mask = masks[i].to(dev, non_blocking=True)[..., None].float()
            h, w = gt.shape[:2]
            colors = torch.cat([params["sh0"], params["shN"]], 1)
            sh = min(step // opt.sh_degree_interval, opt.sh_degree)
            renders, _, info = rasterization(
                means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]), colors=colors, viewmats=vms[i][None],
                Ks=Ks[i][None], width=w, height=h, sh_degree=sh, packed=False)
            img = renders[0].clamp(0, 1) * mask
            gt = gt * mask
            l1 = (img - gt).abs().mean()
            loss = (1 - opt.ssim_weight) * l1
            if opt.ssim_weight > 0:
                ssim = _ssim(torch, img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
                loss = loss + opt.ssim_weight * (1 - ssim)
            if opt.densify:
                strategy.step_pre_backward(params, optimizers, state, step, info)
            loss.backward()
            if opt.densify:
                strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
            for o in optimizers.values():
                o.step()
                o.zero_grad(set_to_none=True)
            sched.step()
            last = float(loss.detach())
            if progress and (step % 100 == 0 or step == opt.iterations - 1):
                progress((step + 1) / opt.iterations, f"step {step + 1}/{opt.iterations}, "
                                                      f"{len(params['means'])} Gaussians, loss {last:.4f}")
        log.info("gsplat: %d Gaussians, final loss %.4f", len(params["means"]), last)
        out = {n: p.detach().cpu().numpy().astype(np.float64) for n, p in params.items()}
        q = out["quats"]
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        return Gaussians(out["means"], out["scales"], q, out["opacities"], out["sh0"], out["shN"])


def available() -> tuple[bool, str]:
    """Whether the gsplat trainer can run here, and why not."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False, "PyTorch not installed"
    try:
        import gsplat  # noqa: F401
    except ImportError:
        return False, "gsplat not installed"
    import torch

    if not torch.cuda.is_available():
        return False, "no CUDA GPU"
    return True, f"gsplat {getattr(gsplat, '__version__', '')} on {torch.cuda.get_device_name(0)}"


def warn_if_large(views: list[View], limit_gb: float = 8.0) -> None:
    size = sum(v.image.nbytes for v in views) / 1e9
    if size > limit_gb:
        log.warning("training views take %.1f GB of memory; lower splat.image_scale", size)
