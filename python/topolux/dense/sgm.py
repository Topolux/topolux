"""Semi-global matching (SGM) dense engine for nadir surveys.

Fast dense clouds without a GPU. For each image the engine picks the one or
two neighbours with the best baseline, rectifies every pair, matches it
with OpenCV's semi-global block matching (C++, SIMD, all CPU cores),
triangulates the disparities and fuses the clouds of all pairs on a voxel
grid. A voxel is kept only when enough pairs agree on it, which removes most
wrong matches.

Steps per pair:

1. undistort and rectify both images at the matching size (``max_image_size``
   of the dense plan; a vertical baseline is matched on transposed images),
2. disparity search range from the tie points both images see,
3. SGBM with left-right check, uniqueness test and speckle filter,
4. disparity to 3D points in the georeferenced frame, colours from the
   left image, added to the voxel fusion (compiled core, NumPy fallback).

The fused cloud has one mean point per voxel. The support of a voxel is the
number of pairs that put a point in it or in the voxels just above and below
it; voxels with less support than ``min_pairs`` are dropped.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from topolux import accel
from topolux.core.config import DenseSection
from topolux.core.model import Reconstruction
from topolux.core.registry import DENSE_BACKENDS
from topolux.dense.base import DenseInput, DenseResult
from topolux.dense.plan import make_plan
from topolux.raster.dsm import ground_sampling_distance

log = logging.getLogger(__name__)

# per preset: partners per image, SGBM block size, pairs that must agree on a voxel
SGM_PRESETS = {
    "fast": dict(partners=1, block=5, support=1),
    "balanced": dict(partners=2, block=5, support=2),
    "quality": dict(partners=3, block=3, support=2),
}
MAX_DISPARITIES = 512
MIN_ANGLE = math.radians(2.0)
MAX_ANGLE = math.radians(45.0)
MAX_VIEW_ANGLE = math.radians(45.0)  # pairs looking in more different directions are not rectified well
# memory of one pair being matched, per pixel of the matching size: images, rectification maps, masks and
# disparities, plus the cost volumes of census SGM on the CPU (two uint16 volumes of up to 256 disparities)
PAIR_BYTES_PER_PX = 120
PAIR_BYTES_PER_PX_CENSUS = PAIR_BYTES_PER_PX + 4 * 256
MAX_SCALE_RATIO = 1.5  # nor pairs whose ground resolution differs more (mixed flying heights)


# --- pair selection ---------------------------------------------------------------------------------

def _aspect(recon: Reconstruction) -> float:
    """Short side over long side of the largest camera."""
    cams = [c for c in recon.cameras.values() if c.width and c.height]
    if not cams:
        return 0.75
    c = max(cams, key=lambda c: c.width * c.height)
    return min(c.width, c.height) / max(c.width, c.height)


def pairs_in_memory(budget: int, image_size: int, aspect: float, census_cpu: bool) -> int:
    """How many pairs may be matched at once in half of ``budget`` bytes (at least one)."""
    px = image_size * image_size * aspect
    each = px * (PAIR_BYTES_PER_PX_CENSUS if census_cpu else PAIR_BYTES_PER_PX)
    return max(1, int(0.5 * budget / each))


def view_dirs(recon: Reconstruction, ids) -> np.ndarray:
    """Viewing direction (camera z axis) of each image in the world frame."""
    return np.array([recon.poses[i].R[2] for i in ids]).reshape(-1, 3)


def nadir_share(recon: Reconstruction, max_tilt_deg: float = 20.0) -> float:
    """Share of the registered images that look straight down within ``max_tilt_deg``.

    Only meaningful in a georeferenced frame, where z points up; otherwise 0.
    """
    ids = recon.registered_ids
    if not ids or not recon.frame.is_georeferenced:
        return 0.0
    down = -view_dirs(recon, ids)[:, 2]
    return float(np.mean(down >= math.cos(math.radians(max_tilt_deg))))


def split_views(recon: Reconstruction, max_tilt_deg: float = 20.0) -> tuple[list[int], list[int]]:
    """Registered images split into near-vertical (nadir) and tilted (oblique) ones.

    Needs a georeferenced frame (z up); otherwise every image counts as oblique.
    """
    ids = list(recon.registered_ids)
    if not ids or not recon.frame.is_georeferenced:
        return [], ids
    down = -view_dirs(recon, ids)[:, 2] >= math.cos(math.radians(max_tilt_deg))
    return [i for i, d in zip(ids, down) if d], [i for i, d in zip(ids, down) if not d]


def angle_weight(angle: float) -> float:
    """Preference for a triangulation angle: rises up to 8 degrees, flat to 30, then falls."""
    if angle < MIN_ANGLE or angle > MAX_ANGLE:
        return 0.0
    a = math.degrees(angle)
    w = min(1.0, a / 8.0)
    return w if a <= 30.0 else w * math.exp(-(a - 30.0) / 10.0)


@dataclass
class StereoPair:
    left: int
    right: int
    shared: int
    angle: float  # median triangulation angle at the shared tie points (radians)
    score: float


def choose_pairs(recon: Reconstruction, partners: int = 2, min_shared: int = 30,
                 max_points: int = 400, images=None) -> list[StereoPair]:
    """Up to ``partners`` stereo partners per image, ranked by shared tie points and angle.

    A pair chosen by both of its images is kept once. Pairs whose viewing
    directions differ by more than 45 degrees, or whose distances to the
    shared points differ by more than 1.5 times (a nadir flight at 400 m and
    one at 150 m), are left out: semi-global matching needs similar views.
    ``images`` limits the pairs to those images.
    """
    seen: dict[int, list[int]] = defaultdict(list)  # point index -> images
    pidx = {int(p): k for k, p in enumerate(recon.point_ids)}
    allowed = None if images is None else {int(i) for i in images}
    for i in recon.registered_ids:
        if allowed is not None and i not in allowed:
            continue
        obs = recon.observations.get(i)
        if obs is None:
            continue
        for p in np.unique(obs.point_ids[obs.point_ids >= 0]):
            k = pidx.get(int(p))
            if k is not None:
                seen[k].append(i)
    shared: dict[tuple[int, int], list[int]] = defaultdict(list)
    for k, imgs in seen.items():
        imgs = sorted(set(imgs))
        for a in range(len(imgs)):
            for b in range(a + 1, len(imgs)):
                shared[(imgs[a], imgs[b])].append(k)
    rng = np.random.default_rng(0)
    cand: dict[int, list[StereoPair]] = defaultdict(list)
    for (a, b), pts in shared.items():
        if len(pts) < min_shared:
            continue
        sel = np.asarray(pts)
        if len(sel) > max_points:
            sel = rng.choice(sel, max_points, replace=False)
        X = recon.points[sel]
        ra = X - recon.poses[a].center
        rb = X - recon.poses[b].center
        da, db = np.linalg.norm(ra, axis=1), np.linalg.norm(rb, axis=1)
        cos = np.sum(ra * rb, 1) / (da * db)
        ang = float(np.median(np.arccos(np.clip(cos, -1, 1))))
        ratio = float(np.median(da / db))
        if max(ratio, 1.0 / ratio) > MAX_SCALE_RATIO:
            continue
        if float(np.dot(recon.poses[a].R[2], recon.poses[b].R[2])) < math.cos(MAX_VIEW_ANGLE):
            continue
        w = angle_weight(ang)
        if w <= 0:
            continue
        pair = StereoPair(a, b, len(pts), ang, len(pts) * w)
        cand[a].append(pair)
        cand[b].append(pair)
    chosen: dict[tuple[int, int], StereoPair] = {}
    for i in sorted(cand):
        for pair in sorted(cand[i], key=lambda p: -p.score)[:partners]:
            chosen[(pair.left, pair.right)] = pair
    return [chosen[k] for k in sorted(chosen)]


# --- rectification ----------------------------------------------------------------------------------

def opencv_camera(brown: np.ndarray, sx: float, sy: float):
    """OpenCV camera matrix and rational distortion for an image scaled by (sx, sy).

    Topolux (like COLMAP) puts pixel centres at +0.5, OpenCV at integers.
    """
    fx, fy, cx, cy = brown[:4]
    K = np.array([[fx * sx, 0, cx * sx - 0.5], [0, fy * sy, cy * sy - 0.5], [0, 0, 1.0]])
    return K, np.asarray(brown[4:12], np.float64)


@dataclass
class Rectified:
    left: int
    right: int
    vertical: bool  # baseline along the image rows: matched on transposed images
    size: tuple[int, int]  # (width, height) of the rectified images
    maps: tuple  # (map1x, map1y, map2x, map2y)
    R1: np.ndarray  # left camera -> rectified frame
    P1: np.ndarray
    P2: np.ndarray


def rectify(recon: Reconstruction, a: int, b: int, scales: dict[int, tuple[float, float, int, int]]):
    """Rectification of images ``a`` and ``b``; swaps them so that disparities are positive."""
    import cv2

    for attempt in range(2):
        pa, pb = recon.poses[a], recon.poses[b]
        Ka, Da = opencv_camera(recon.cameras[recon.images[a].camera_id].brown, *scales[a][:2])
        Kb, Db = opencv_camera(recon.cameras[recon.images[b].camera_id].brown, *scales[b][:2])
        R = pb.R @ pa.R.T
        T = (pb.t - R @ pa.t).reshape(3, 1)  # OpenCV 5 wants a column vector
        size = (scales[a][2], scales[a][3])
        R1, R2, P1, P2, _Q, _r1, _r2 = cv2.stereoRectify(Ka, Da, Kb, Db, size, R, T,
                                                         flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1)
        vertical = abs(P2[1, 3]) > abs(P2[0, 3])
        shift = P2[1, 3] if vertical else P2[0, 3]
        if shift > 0 and attempt == 0:  # the right camera sits on the left: swap
            a, b = b, a
            continue
        m1 = cv2.initUndistortRectifyMap(Ka, Da, R1, P1, size, cv2.CV_32FC1)
        m2 = cv2.initUndistortRectifyMap(Kb, Db, R2, P2, size, cv2.CV_32FC1)  # same size as the left
        return Rectified(a, b, bool(vertical), size, (m1[0], m1[1], m2[0], m2[1]), R1, P1, P2)
    return None


def points_seen(recon: Reconstruction, image_id: int) -> np.ndarray:
    """Indices into ``recon.points`` of the tie points observed in an image."""
    obs = recon.observations.get(image_id)
    if obs is None:
        return np.zeros(0, np.int64)
    ids = np.unique(obs.point_ids[obs.point_ids >= 0])
    return recon.point_index(ids) if len(ids) else np.zeros(0, np.int64)


def to_rectified(recon: Reconstruction, rect: Rectified, X: np.ndarray) -> np.ndarray:
    """World points to the rectified frame of the left camera."""
    pose = recon.poses[rect.left]
    return (X @ pose.R.T + pose.t) @ rect.R1.T


def disparity_range(recon: Reconstruction, rect: Rectified, max_points: int = 2000):
    """Disparity range (low, high) of the tie points both images see; None when too few.

    ``P1`` and ``P2`` both project points given in the rectified frame of the
    left camera, so the disparity is the difference of the two projections.
    """
    common = np.intersect1d(points_seen(recon, rect.left), points_seen(recon, rect.right))
    common = common[common >= 0]
    if len(common) < 10:
        return None
    if len(common) > max_points:
        common = np.random.default_rng(1).choice(common, max_points, replace=False)
    Xr = to_rectified(recon, rect, recon.points[common])
    Xh = np.concatenate([Xr, np.ones((len(Xr), 1))], 1)
    ok = Xr[:, 2] > 0
    if ok.sum() < 10:
        return None
    k = 1 if rect.vertical else 0
    ul = (Xh[ok] @ rect.P1[k]) / Xr[ok, 2]
    ur = (Xh[ok] @ rect.P2[k]) / Xr[ok, 2]
    lo, hi = np.percentile(ul - ur, [1, 99])
    return float(lo), float(hi)


# --- matching -------------------------------------------------------------------------------------

def sgbm_disparity(left: np.ndarray, right: np.ndarray, lo: float, hi: float, block: int = 5) -> np.ndarray:
    """Disparity (float32, NaN where invalid) of rectified grey images; left minus right column."""
    import cv2

    dmin, ndisp = disparity_search(lo, hi)
    m = cv2.StereoSGBM_create(minDisparity=dmin, numDisparities=ndisp, blockSize=block,
                              P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
                              uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                              mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    raw = m.compute(left, right)
    d = raw.astype(np.float32) / 16.0
    d[raw < (dmin * 16)] = np.nan  # SGBM marks invalid pixels (and the left border) with dmin - 1
    return d


CENSUS_P1, CENSUS_P2 = 200, 3200  # path penalties for census costs summed over 5 x 5 pixels
SPECKLE_SIZE, SPECKLE_RANGE = 100, 2  # same as the OpenCV matcher


def disparity_search(lo: float, hi: float) -> tuple[int, int]:
    """(first disparity, number of disparities) searched for the range ``lo .. hi`` of the tie points."""
    span = hi - lo
    margin = max(8.0, 0.15 * span)
    dmin = int(math.floor(lo - margin))
    ndisp = int(math.ceil((span + 2 * margin) / 16.0)) * 16
    return dmin, max(16, min(ndisp, MAX_DISPARITIES))


def census_disparity(left: np.ndarray, right: np.ndarray, lo: float, hi: float, gpu=None) -> np.ndarray:
    """Disparity (float32, NaN where invalid) by census SGM, on ``gpu`` when given, else on the CPU."""
    import cv2

    from topolux.accel import census_sgm

    dmin, nd = disparity_search(lo, hi)
    args = (dmin, nd, CENSUS_P1, CENSUS_P2, 10, 1)
    disp16 = gpu.match(left, right, *args) if gpu is not None else census_sgm(left, right, *args)
    cv2.filterSpeckles(disp16, -32768, SPECKLE_SIZE, 16 * SPECKLE_RANGE)
    d = disp16.astype(np.float32) / 16.0
    d[disp16 == -32768] = np.nan
    return d


def valid_mask(mx: np.ndarray, my: np.ndarray, shape, border: int = 3) -> np.ndarray:
    """Rectified pixels that sample the source image at least ``border`` pixels inside it."""
    h, w = shape[:2]
    return (mx >= border) & (mx <= w - 1 - border) & (my >= border) & (my <= h - 1 - border)


def drop_invalid(disp: np.ndarray, valid_l: np.ndarray, valid_r: np.ndarray, vertical: bool) -> None:
    """Clear disparities whose left pixel or matching right pixel lies outside the source images.

    Outside the images the rectified pictures are black, and black matches
    black: without this the borders fill with wrong depths.
    """
    disp[~valid_l] = np.nan
    rows, cols = np.nonzero(np.isfinite(disp))
    d = disp[rows, cols]
    if vertical:
        rr = np.rint(rows - d).astype(np.int64)
        cc = cols
    else:
        rr = rows
        cc = np.rint(cols - d).astype(np.int64)
    h, w = valid_r.shape
    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    ok = np.zeros(len(d), bool)
    ok[inside] = valid_r[rr[inside], cc[inside]]
    disp[rows[~ok], cols[~ok]] = np.nan


def fusion_params(recon: Reconstruction, rect: Rectified):
    """Intrinsics and the rectified-to-world transform that the voxel fusion takes.

    Returns (intr, M, b) with intr = (fx, fy, cx, cy, dc, tf) of the rectified
    left camera, ``dc`` the principal point offset between the two images and
    ``tf`` = -f * baseline, both along the disparity axis.
    """
    k = 1 if rect.vertical else 0
    P1, P2 = rect.P1, rect.P2
    intr = np.array([P1[0, 0], P1[1, 1], P1[0, 2], P1[1, 2], P1[k, 2] - P2[k, 2], P2[k, 3]])
    pose = recon.poses[rect.left]
    M = pose.R.T @ rect.R1.T  # rectified -> left camera -> world
    b = -pose.R.T @ pose.t
    return intr, M, b


# --- engine ---------------------------------------------------------------------------------------

@DENSE_BACKENDS.register("sgm")
class SgmDense:
    """Semi-global matching of image pairs (CPU, or census SGM on an NVIDIA GPU); built for nadir surveys."""

    name = "sgm"

    def __init__(self, cache_images: int = 12, workers: int = 3):
        self.cache_images = cache_images
        self.workers = workers  # pairs matched at the same time

    def run(self, inp: DenseInput, cfg: DenseSection) -> DenseResult:
        import cv2

        from topolux.raster.ortho import load_image

        t_start = time.perf_counter()
        recon = inp.recon
        progress = inp.extra.get("progress") or (lambda *_a, **_k: None)
        if inp.threads > 0:
            cv2.setNumThreads(int(inp.threads))
        gsd = ground_sampling_distance(recon)
        plan = make_plan(cfg, recon, gsd)
        p = SGM_PRESETS[cfg.preset]
        support = int(cfg.min_pairs if cfg.min_pairs is not None else p["support"])
        pairs = choose_pairs(recon, partners=int(cfg.pairs_per_image or p["partners"]),
                             images=inp.extra.get("sgm_images"))
        if not pairs:
            raise RuntimeError("SGM dense matching found no image pairs with enough shared tie points")
        support = min(support, max(1, len(pairs)))
        side = max(max(c.width, c.height) for c in recon.cameras.values())
        scale = min(1.0, plan.max_image_size / side)
        # cell of the fusion grid: about two matching pixels on the ground, or the wanted resolution
        if cfg.resolution is not None:
            cell = float(cfg.resolution)
        elif gsd:
            cell = 2.0 * gsd / scale
        else:
            cell = 2.0 * _median_pixel_footprint(recon) / scale
        origin = recon.points.min(axis=0) - 2000 * cell if len(recon.points) else np.full(3, -1e5 * cell)
        fusion = accel.voxel_fusion(origin, cell)
        setting = getattr(cfg, "sgm_matcher", "auto")
        matcher, gpu = pick_matcher(setting)
        cpu_census = setting == "census"  # on the CPU when there is no GPU or a pair does not fit
        log.info("SGM: %d pairs, images %d px, cell %.3f, support %d, matcher %s", len(pairs), plan.max_image_size,
                 cell, support, matcher)

        def path_of(i):
            rec = recon.images[i]
            q = Path(rec.path) if rec.path else Path(rec.name)
            return q if q.is_absolute() else Path(inp.image_dir) / q

        cache: OrderedDict = OrderedDict()
        scales: dict[int, tuple[float, float, int, int]] = {}
        lock = threading.Lock()
        stats = Counter()
        seconds = Counter()

        def image(i):
            with lock:
                fut = cache.get(i)
                if fut is None:
                    fut = cache[i] = Future()
                    owner = True
                else:
                    cache.move_to_end(i)
                    owner = False
                while len(cache) > self.cache_images:
                    cache.popitem(last=False)
            if owner:
                try:
                    arr, sx, sy = load_image(path_of(i), scale)
                except BaseException as exc:
                    fut.set_exception(exc)
                    raise
                with lock:
                    scales[i] = (sx, sy, arr.shape[1], arr.shape[0])
                fut.set_result(arr)
            return fut.result()

        def match(pair):
            """Load, rectify and match one pair (in a worker thread); None when it is skipped."""
            t0 = time.perf_counter()
            imgs = {pair.left: image(pair.left), pair.right: image(pair.right)}
            t1 = time.perf_counter()
            with lock:
                sc = {i: scales[i] for i in imgs}
            rect = rectify(recon, pair.left, pair.right, sc)
            rng = None if rect is None else disparity_range(recon, rect)
            if rng is None:
                return None, {"load_s": t1 - t0}
            m = rect.maps
            left = cv2.remap(imgs[rect.left], m[0], m[1], cv2.INTER_LINEAR)
            right = cv2.remap(imgs[rect.right], m[2], m[3], cv2.INTER_LINEAR)
            valid_l = valid_mask(m[0], m[1], imgs[rect.left].shape)
            valid_r = valid_mask(m[2], m[3], imgs[rect.right].shape)
            gl = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
            gr = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
            if rect.vertical:
                gl, gr = np.ascontiguousarray(gl.T), np.ascontiguousarray(gr.T)
            t2 = time.perf_counter()
            disp = None
            if gpu is not None:
                try:
                    disp = census_disparity(gl, gr, *rng, gpu=gpu)
                except (MemoryError, RuntimeError) as exc:  # too large for the GPU: this pair on the CPU
                    log.warning("pair %d-%d matched on the CPU: %s", pair.left, pair.right, exc)
                    with lock:
                        stats["cpu_pairs"] += 1
            if disp is None:
                if cpu_census:
                    disp = census_disparity(gl, gr, *rng)
                else:
                    disp = sgbm_disparity(gl, gr, *rng, block=p["block"])
            if rect.vertical:
                disp = np.ascontiguousarray(disp.T)
            drop_invalid(disp, valid_l, valid_r, rect.vertical)
            t3 = time.perf_counter()
            return (disp, left, rect), {"load_s": t1 - t0, "rectify_s": t2 - t1, "match_s": t3 - t2}

        # Pairs are matched in worker threads (OpenCV and NumPy release the GIL) while this
        # thread fuses the finished ones, in pair order so the result does not depend on timing.
        workers = max(1, min(self.workers, inp.threads or os.cpu_count() or 1, len(pairs)))
        budget = inp.extra.get("memory_budget")
        if budget:
            fit = pairs_in_memory(budget, plan.max_image_size, _aspect(recon), cpu_census and gpu is None)
            if fit < workers:
                log.info("SGM: %d pairs at once to stay within the memory limit (%.1f GB)", fit, budget / 2**30)
                workers = fit
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sgm") as ex:
            queue: deque = deque()
            todo = iter(pairs)
            for pair in todo:
                queue.append(ex.submit(match, pair))
                if len(queue) >= 2 * workers:
                    break
            n = 0
            while queue:
                progress(0.02 + 0.9 * n / len(pairs), f"pair {n + 1} of {len(pairs)}")
                done_pair, secs = queue.popleft().result()
                nxt = next(todo, None)
                if nxt is not None:
                    queue.append(ex.submit(match, nxt))
                n += 1
                seconds.update(secs)
                if done_pair is None:
                    stats["skipped"] += 1
                    continue
                disp, left, rect = done_pair
                t0 = time.perf_counter()
                stats["points"] += fusion.add_disparity(disp, left, rect.vertical, *fusion_params(recon, rect))
                seconds["fuse_s"] += time.perf_counter() - t0
                stats["pairs"] += 1
        progress(0.93, "fusing the pairs")
        t0 = time.perf_counter()
        xyz, rgb, _support = fusion.result(support)
        seconds["fuse_s"] += time.perf_counter() - t0
        info = {"voxels": int(fusion.voxels), "fusion": accel.backend_name(), "matcher": matcher}
        if gpu is not None:
            info["gpu"] = gpu.name
            if stats["cpu_pairs"]:
                info["pairs_on_cpu"] = int(stats["cpu_pairs"])
        if stats["pairs"] == 0:
            raise RuntimeError("SGM dense matching could not match any image pair")
        info.update({"engine": "sgm", "points": int(len(xyz)), "preset": cfg.preset,
                     "image_size": plan.max_image_size, "pairs": int(stats["pairs"]),
                     "pairs_skipped": int(stats["skipped"]), "raw_points": int(stats["points"]),
                     "cell": round(cell, 4), "support": int(support),
                     "total_s": round(time.perf_counter() - t_start, 1),
                     **{k: round(v, 1) for k, v in seconds.items()}})
        return DenseResult(xyz, rgb, info)


def pick_matcher(setting: str = "auto"):
    """(matcher name, GPU matcher or None) for the ``dense.sgm_matcher`` setting."""
    if setting == "opencv":
        return "opencv", None
    from topolux.dense.cuda import get_gpu

    gpu = get_gpu()
    if gpu is not None:
        return "census-gpu", gpu
    return ("census-cpu", None) if setting == "census" else ("opencv", None)


def _median_pixel_footprint(recon: Reconstruction) -> float:
    """Pixel size on the ground for frames without a metric scale (depth over focal length)."""
    vals = []
    for i in recon.registered_ids:
        idx = points_seen(recon, i)
        idx = idx[idx >= 0]
        if not len(idx):
            continue
        pose = recon.poses[i]
        z = (recon.points[idx] @ pose.R.T + pose.t)[:, 2]
        f = recon.cameras[recon.images[i].camera_id].brown[0]
        vals.append(float(np.median(z)) / f)
    return float(np.median(vals)) if vals else 1.0
