"""Gaussians and the PLY layout used by 3D Gaussian Splatting viewers.

Parameters are stored the way trainers optimise them: log scales, opacity
logits, unit quaternions (w, x, y, z) and spherical harmonics coefficients
(degree 0 as ``sh0``, higher degrees as ``shN``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814


@dataclass
class Gaussians:
    means: np.ndarray  # (N, 3)
    scales: np.ndarray  # (N, 3) log
    quats: np.ndarray  # (N, 4) w x y z
    opacities: np.ndarray  # (N,) logit
    sh0: np.ndarray  # (N, 1, 3)
    shN: np.ndarray  # (N, K, 3), K = (degree + 1)^2 - 1

    def __len__(self) -> int:
        return len(self.means)

    @property
    def sh_degree(self) -> int:
        return int(round(np.sqrt(self.shN.shape[1] + 1))) - 1


def rgb_to_sh(rgb01: np.ndarray) -> np.ndarray:
    return (np.asarray(rgb01, np.float64) - 0.5) / SH_C0


def init_from_points(xyz: np.ndarray, rgb: np.ndarray, sh_degree: int = 3, max_points: int | None = None,
                     opacity: float = 0.1, seed: int = 0) -> Gaussians:
    """Isotropic Gaussians at the points; each one as wide as the local point spacing."""
    xyz = np.asarray(xyz, np.float64)
    rgb = np.asarray(rgb)
    if max_points and len(xyz) > max_points:
        keep = np.sort(np.random.default_rng(seed).choice(len(xyz), max_points, replace=False))
        xyz, rgb = xyz[keep], rgb[keep]
    n = len(xyz)
    if n == 0:
        raise ValueError("no points to start the Gaussians from")
    spacing = point_spacing(xyz)
    k = (sh_degree + 1) ** 2 - 1
    return Gaussians(
        means=xyz.copy(),
        scales=np.repeat(np.log(spacing)[:, None], 3, 1),
        quats=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        opacities=np.full(n, np.log(opacity / (1 - opacity))),
        sh0=rgb_to_sh(rgb[:, :3] / 255.0)[:, None, :],
        shN=np.zeros((n, k, 3)),
    )


def point_spacing(xyz: np.ndarray) -> np.ndarray:
    """Typical distance to the neighbouring points, from the point density on a coarse grid."""
    xyz = np.asarray(xyz, np.float64)
    ext = np.ptp(xyz, axis=0)
    area = max(float(ext[0] * ext[1]), 1e-6)
    cell = max(np.sqrt(area / len(xyz)) * 4.0, 1e-3)  # about 16 points per cell on a surface
    ij = np.floor((xyz[:, :2] - xyz[:, :2].min(axis=0)) / cell).astype(np.int64)
    key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    d = cell / np.sqrt(cnt[inv.ravel()])  # points spread over the cell area
    return np.clip(d, 1e-4, None)


def write_ply(path, g: Gaussians) -> Path:
    """Binary little-endian PLY with the attribute names of the reference 3DGS code."""
    n = len(g)
    k = g.shN.shape[1]
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(3 * k)] + ["opacity"] + [f"scale_{i}" for i in range(3)]
             + [f"rot_{i}" for i in range(4)])
    data = np.empty((n, len(names)), np.float32)
    data[:, 0:3] = g.means
    data[:, 3:6] = 0
    data[:, 6:9] = g.sh0[:, 0, :]
    # the reference layout stores the higher coefficients channel by channel
    data[:, 9:9 + 3 * k] = np.transpose(g.shN, (0, 2, 1)).reshape(n, 3 * k)
    o = 9 + 3 * k
    data[:, o] = g.opacities
    data[:, o + 1:o + 4] = g.scales
    data[:, o + 4:o + 8] = g.quats
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    head += [f"property float {nm}" for nm in names] + ["end_header"]
    path = Path(path)
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode())
        fh.write(data.astype("<f4").tobytes())
    return path


def read_ply(path) -> Gaussians:
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    lines = raw[:end].decode().splitlines()
    n = int(next(ln for ln in lines if ln.startswith("element vertex")).split()[-1])
    names = [ln.split()[-1] for ln in lines if ln.startswith("property")]
    data = np.frombuffer(raw[end:], "<f4", count=n * len(names)).reshape(n, len(names)).astype(np.float64)
    col = {nm: i for i, nm in enumerate(names)}
    rest = sorted((nm for nm in names if nm.startswith("f_rest_")), key=lambda s: int(s.rsplit("_", 1)[1]))
    k = len(rest) // 3
    shn = data[:, [col[nm] for nm in rest]].reshape(n, 3, k).transpose(0, 2, 1) if k else np.zeros((n, 0, 3))
    return Gaussians(
        means=data[:, [col["x"], col["y"], col["z"]]],
        scales=data[:, [col[f"scale_{i}"] for i in range(3)]],
        quats=data[:, [col[f"rot_{i}"] for i in range(4)]],
        opacities=data[:, col["opacity"]],
        sh0=data[:, [col[f"f_dc_{i}"] for i in range(3)]][:, None, :],
        shN=shn,
    )
