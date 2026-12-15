"""Image pair selection for feature matching.

Spatial pairing uses the camera position priors: each image is matched
only with its nearest neighbours, which cuts matching time from O(N^2) to
O(N k) for large blocks.
"""

from __future__ import annotations

import numpy as np


def spatial_pairs(xyz: np.ndarray, k: int, max_distance: float | None = None, chunk: int = 2048) -> np.ndarray:
    """Unique (i, j) pairs, i < j, of each point with its k nearest neighbours.

    Distances are computed in chunks so memory stays bounded for many
    thousands of images.
    """
    xyz = np.asarray(xyz, float)
    n = len(xyz)
    if n < 2:
        return np.zeros((0, 2), np.int64)
    k = min(k, n - 1)
    sq = np.sum(xyz**2, axis=1)
    out = []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d2 = sq[s:e, None] + sq[None, :] - 2.0 * xyz[s:e] @ xyz.T
        d2[np.arange(e - s), np.arange(s, e)] = np.inf
        nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
        rows = np.repeat(np.arange(s, e), k)
        cols = nn.ravel()
        if max_distance is not None:
            ok = d2[rows - s, cols] <= max_distance**2
            rows, cols = rows[ok], cols[ok]
        out.append(np.stack([rows, cols], axis=1))
    p = np.concatenate(out)
    p = np.sort(p, axis=1)
    return np.unique(p, axis=0)


OBLIQUE_DEG = 15.0  # a photo tilted more than this from straight down counts as oblique
MAX_VIEW_ANGLE_DEG = 120.0  # photos looking in more different directions share little and are not paired


def footprints(xyz: np.ndarray, view: np.ndarray, height: np.ndarray, max_tilt_deg: float = 70.0) -> np.ndarray:
    """Centre of the ground each photo sees: where its view ray meets the ground ``height`` below.

    Photos without a view direction (NaN) or height keep their own position.
    """
    xyz = np.asarray(xyz, float)
    view = np.asarray(view, float)
    h = np.asarray(height, float)
    down = np.maximum(-view[:, 2], np.cos(np.radians(max_tilt_deg)))
    ok = np.isfinite(view).all(axis=1) & np.isfinite(h) & (h > 0)
    out = xyz.copy()
    out[ok] = xyz[ok] + view[ok] * (h[ok] / down[ok])[:, None]
    return out


def view_angle_ok(pairs: np.ndarray, view: np.ndarray, max_deg: float = MAX_VIEW_ANGLE_DEG) -> np.ndarray:
    """Pairs whose view directions are within ``max_deg``, or unknown."""
    if not len(pairs):
        return np.ones(0, bool)
    a, b = view[pairs[:, 0]], view[pairs[:, 1]]
    c = np.einsum("ij,ij->i", a, b)
    return ~np.isfinite(c) | (c >= np.cos(np.radians(max_deg)))


def oblique_pairs(xyz: np.ndarray, view: np.ndarray, height: np.ndarray, k: int,
                  frame: np.ndarray | None = None, frame_neighbors: int = 4,
                  max_distance: float | None = None) -> np.ndarray:
    """Pairs for nadir and oblique photos in one block.

    Photos are paired by the ground they see (:func:`footprints`), not by
    where they were taken, so a camera looking forward is matched with the
    photos that see the same ground from elsewhere; pairs looking in very
    different directions are dropped. With rig ``frame`` numbers (-1: none)
    every photo of a frame is also paired with every photo of the
    ``frame_neighbors`` nearest frames that looks the same way.
    """
    xyz = np.asarray(xyz, float)
    view = np.asarray(view, float)
    fp = footprints(xyz, view, height)
    known = np.isfinite(view).all(axis=1) & np.isfinite(np.asarray(height, float))
    kk = k if known.all() else 2 * k  # without directions the footprints are only the positions
    p = spatial_pairs(fp, kk, max_distance)
    parts = [p[view_angle_ok(p, view)]]
    if frame is not None:
        frame = np.asarray(frame)
        ids = np.unique(frame[frame >= 0])
        if len(ids) >= 2:
            centre = np.array([xyz[frame == f].mean(axis=0) for f in ids])
            fpairs = spatial_pairs(centre, min(frame_neighbors, len(ids) - 1))
            fpairs = np.r_[fpairs, np.stack([np.arange(len(ids))] * 2, axis=1)]
            members = [np.flatnonzero(frame == f) for f in ids]
            rows = []
            for a, b in fpairs:
                i, j = np.meshgrid(members[a], members[b], indexing="ij")
                rows.append(np.stack([i.ravel(), j.ravel()], axis=1))
            q = np.sort(np.concatenate(rows), axis=1)
            q = q[q[:, 0] != q[:, 1]]
            parts.append(q[view_angle_ok(q, view, 90.0)])
    out = np.concatenate(parts)
    return np.unique(np.sort(out, axis=1), axis=0) if len(out) else np.zeros((0, 2), np.int64)


def sequential_pairs(n: int, overlap: int) -> np.ndarray:
    i = np.repeat(np.arange(n), overlap)
    j = i + np.tile(np.arange(1, overlap + 1), n)
    ok = j < n
    return np.stack([i[ok], j[ok]], axis=1)


def exhaustive_pairs(n: int) -> np.ndarray:
    i, j = np.triu_indices(n, k=1)
    return np.stack([i, j], axis=1)


# -- image retrieval ---------------------------------------------------------

DESCRIPTOR_SIZE = 64


def image_descriptor(path) -> np.ndarray:
    """Small global descriptor of an image: gradient orientations in a 4 x 4 grid and colour.

    Similar views give similar descriptors; used to find pairs among
    unordered photos and loop closures in video, where no positions exist.
    """
    from PIL import Image

    with Image.open(path) as im:
        im.draft("RGB", (4 * DESCRIPTOR_SIZE, 4 * DESCRIPTOR_SIZE))
        rgb = np.asarray(im.convert("RGB").resize((DESCRIPTOR_SIZE, DESCRIPTOR_SIZE), Image.BILINEAR),
                         np.float32) / 255.0
    g = rgb.mean(2)
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    b = np.minimum((ang / np.pi * 8).astype(np.int64), 7)
    cell = DESCRIPTOR_SIZE // 4
    cy = cx = np.arange(DESCRIPTOR_SIZE) // cell
    idx = (cy[:, None] * 4 + cx[None, :]) * 8 + b
    hog = np.bincount(idx.ravel(), mag.ravel(), 128)
    hog = np.sqrt(hog / max(hog.sum(), 1e-9))
    q = np.minimum((rgb * 4).astype(np.int64), 3)
    col = np.bincount((q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]).ravel(), minlength=64).astype(np.float64)
    col = np.sqrt(col / col.sum())
    d = np.concatenate([hog, 0.5 * col])
    return (d / max(np.linalg.norm(d), 1e-12)).astype(np.float32)


def descriptors(paths, threads: int = 4) -> np.ndarray:
    from concurrent.futures import ThreadPoolExecutor

    paths = list(paths)
    if threads <= 1 or len(paths) < 8:
        return np.array([image_descriptor(p) for p in paths], np.float32)
    with ThreadPoolExecutor(max_workers=min(threads, 16)) as ex:
        return np.array(list(ex.map(image_descriptor, paths)), np.float32)


def retrieval_pairs(desc: np.ndarray, k: int, exclude: np.ndarray | None = None) -> np.ndarray:
    """Unique (i, j) pairs of each image with its ``k`` most similar images (cosine similarity).

    ``exclude`` (n,) labels: pairs with the same label and index gap below 2 are skipped (neighbouring
    frames of one video are already matched sequentially).
    """
    d = np.asarray(desc, np.float32)
    n = len(d)
    if n < 2:
        return np.zeros((0, 2), np.int64)
    k = min(k, n - 1)
    sim = d @ d.T
    np.fill_diagonal(sim, -np.inf)
    nn = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    p = np.sort(np.stack([rows, nn.ravel()], 1), axis=1)
    if exclude is not None:
        lab = np.asarray(exclude)
        keep = ~((lab[p[:, 0]] == lab[p[:, 1]]) & (p[:, 1] - p[:, 0] < 2) & (lab[p[:, 0]] != ""))
        p = p[keep]
    return np.unique(p, axis=0)


def group_sequential_pairs(labels, overlap: int) -> np.ndarray:
    """Sequential pairs inside each group of consecutive equal non-empty labels (one video each)."""
    labels = list(labels)
    out = []
    s = 0
    while s < len(labels):
        e = s
        while e + 1 < len(labels) and labels[e + 1] == labels[s]:
            e += 1
        if labels[s]:
            out.append(sequential_pairs(e - s + 1, overlap) + s)
        s = e + 1
    return np.unique(np.concatenate(out), axis=0) if out else np.zeros((0, 2), np.int64)


def merge_pairs(*sets) -> np.ndarray:
    sets = [np.asarray(p, np.int64).reshape(-1, 2) for p in sets if p is not None and len(p)]
    if not sets:
        return np.zeros((0, 2), np.int64)
    p = np.sort(np.concatenate(sets), axis=1)
    p = p[p[:, 0] != p[:, 1]]
    return np.unique(p, axis=0)
