"""Settings and planning for PatchMatch dense matching.

The run time of PatchMatch grows with the number of pixels matched, the
number of matching-cost evaluations per pixel (window size, sampled and
source images, iterations, the optional geometric pass) and the number of
depth maps computed. A preset picks all of these at once; any key set in the
``[dense]`` section wins over the preset.

The ``fast`` preset follows COLMAP's own medium quality mode (window radius
4 with step 2, fewer samples, photometric pass only) and adds view selection.
``balanced`` refines the photometric depth maps with a short geometric pass
(2 iterations, started from the photometric result). ``quality`` is COLMAP's
default PatchMatch at half the image size (at most 2400 pixels, COLMAP's
own high quality size).
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from topolux.core import proc as procs
from topolux.core.config import DenseSection
from topolux.core.model import Reconstruction

log = logging.getLogger(__name__)

# scale: image size as a fraction of the camera's longest side; cap/floor in pixels
PRESETS: dict[str, dict] = {
    "fast": dict(scale=1 / 4, cap=1600, geom_consistency=False, geom_iterations=2, min_num_pixels=3,
                 num_iterations=3,
                 window_radius=4, window_step=2, num_samples=8, max_sources=8, view_selection=True, min_views=4),
    "balanced": dict(scale=1 / 3, cap=2400, geom_consistency=True, geom_iterations=2, min_num_pixels=4,
                     num_iterations=4,
                     window_radius=5, window_step=1, num_samples=10, max_sources=10, view_selection=True,
                     min_views=5),
    "quality": dict(scale=1 / 2, cap=2400, geom_consistency=True, geom_iterations=5, min_num_pixels=5,
                    num_iterations=5,
                    window_radius=5, window_step=1, num_samples=15, max_sources=20, view_selection=False,
                    min_views=6),
}
MIN_IMAGE_SIZE = 800
KEYS = ("geom_consistency", "geom_iterations", "min_num_pixels", "num_iterations", "window_radius", "window_step",
        "num_samples", "max_sources", "view_selection", "min_views")
GEOM_COST = 1.5  # one geometric iteration against one photometric (25 and 17 min in the 86-image run)


@dataclass
class DensePlan:
    preset: str
    max_image_size: int
    geom_consistency: bool
    geom_iterations: int
    min_num_pixels: int
    num_iterations: int
    window_radius: int
    window_step: int
    num_samples: int
    max_sources: int
    view_selection: bool
    min_views: int
    size_from: str = "preset"  # "preset", "resolution" or "config"

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        geo = (f"photometric + geometric ({self.geom_iterations} iterations)" if self.geom_consistency
               else "photometric only")
        views = f", view selection (>= {self.min_views} views)" if self.view_selection else ""
        return (f"{self.preset}: images {self.max_image_size} px ({self.size_from}), {geo}, "
                f"{self.num_iterations} iterations, window {self.window_radius}/{self.window_step}, "
                f"{self.num_samples} samples, {self.max_sources} sources{views}")


def longest_side(recon: Reconstruction) -> int:
    sides = [max(c.width, c.height) for c in recon.cameras.values() if c.width and c.height]
    return int(max(sides)) if sides else 0


def make_plan(cfg: DenseSection, recon: Reconstruction | None = None, gsd: float | None = None) -> DensePlan:
    """Resolve the preset and the keys set in ``[dense]`` into one set of settings."""
    p = PRESETS[cfg.preset]
    vals = {k: (getattr(cfg, k) if getattr(cfg, k) is not None else p[k]) for k in KEYS}
    side = longest_side(recon) if recon is not None else 0
    if cfg.max_image_size is not None:
        size, source = int(cfg.max_image_size), "config"
    elif cfg.resolution is not None and gsd and side:
        size, source = int(round(side * min(1.0, gsd / cfg.resolution))), "resolution"
    elif side:
        size, source = int(round(min(p["cap"], max(MIN_IMAGE_SIZE, side * p["scale"])))), "preset"
        size = min(size, side)
    else:
        size, source = p["cap"], "preset"
    if cfg.resolution is not None and source == "preset":
        log.warning("dense.resolution needs a georeferenced model; the image size comes from the preset")
    if vals["view_selection"]:
        vals["min_num_pixels"] = min(vals["min_num_pixels"], vals["min_views"])
    return DensePlan(preset=cfg.preset, max_image_size=max(64, size), size_from=source, **vals)


# --- view selection -------------------------------------------------------------------------------

def visible_points(recon: Reconstruction, image_id: int, xyz: np.ndarray, margin: float = 0.05) -> np.ndarray:
    """Indices of ``xyz`` that project inside the image (pinhole, a small margin, no occlusion test)."""
    pose = recon.poses[image_id]
    cam = recon.cameras[recon.images[image_id].camera_id]
    fx, fy, cx, cy = cam.brown[:4]
    pc = xyz @ pose.R.T + pose.t
    z = pc[:, 2]
    ok = z > 0
    u = fx * pc[:, 0] / np.where(ok, z, 1) + cx
    v = fy * pc[:, 1] / np.where(ok, z, 1) + cy
    mw, mh = margin * cam.width, margin * cam.height
    ok &= (u >= mw) & (u < cam.width - mw) & (v >= mh) & (v < cam.height - mh)
    return np.flatnonzero(ok)


def select_views(recon: Reconstruction, names: list[str], min_views: int, max_points: int = 20000,
                 seed: int = 0) -> list[str]:
    """Images whose depth maps are enough to see every part of the area ``min_views`` times.

    The area is sampled by the sparse points (at most ``max_points``), and a
    point counts as seen by an image when it projects into it, which is what
    a depth map of that image covers. A greedy set multicover then takes, at
    each step, the image that sees most of the points still short of their
    target: ``min_views``, or every image for points seen by fewer. Images at
    the edges of a block see points that few others see, so they are always
    kept, as are images without a pose. Returns the chosen names in the order given.
    """
    if min_views <= 0 or len(recon.points) == 0:
        return list(names)
    xyz = np.asarray(recon.points, np.float64)
    if len(xyz) > max_points:
        xyz = xyz[np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)]
    by_name = {im.name: i for i, im in recon.images.items()}
    keep: set[str] = set()
    idx: dict[str, np.ndarray] = {}
    for n in names:
        i = by_name.get(n)
        vis = visible_points(recon, i, xyz) if i in recon.poses else None
        if vis is None or len(vis) == 0:
            keep.add(n)
        else:
            idx[n] = vis
    if not idx:
        return list(names)
    seen = np.zeros(len(xyz), np.int32)
    for s in idx.values():
        seen[s] += 1
    target = np.minimum(seen, min_views)
    cover = np.zeros(len(xyz), np.int32)
    # lazy greedy: gains only shrink, so a stale gain is an upper bound
    heap = [(-len(s), k, n) for k, (n, s) in enumerate(idx.items())]
    heapq.heapify(heap)
    while heap and np.any(cover < target):
        _, k, n = heapq.heappop(heap)
        s = idx[n]
        gain = int(np.count_nonzero(cover[s] < target[s]))
        if gain == 0:
            continue
        if heap and gain < -heap[0][0]:
            heapq.heappush(heap, (-gain, k, n))
            continue
        keep.add(n)
        cover[s] += 1
    return [n for n in names if n in keep]


# --- COLMAP workspace -------------------------------------------------------------------------------

def read_stereo_cfg(path: Path) -> list[str]:
    """Reference image names of a COLMAP ``patch-match.cfg`` (lines alternate reference, sources)."""
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    return lines[0::2]


def write_stereo_cfg(stereo_dir: Path, refs: list[str], max_sources: int,
                     sources: dict[str, list[str]] | None = None) -> None:
    """Depth maps to compute and to fuse. Each takes up to ``max_sources`` source images chosen by
    COLMAP, or the images listed for it in ``sources``."""
    stereo_dir = Path(stereo_dir)
    lines = []
    for n in refs:
        src = sources.get(n) if sources is not None else None
        lines.append(f"{n}\n{', '.join(src)}\n" if src else f"{n}\n__auto__, {max_sources}\n")
    (stereo_dir / "patch-match.cfg").write_text("".join(lines), encoding="utf-8")
    write_fusion_cfg(stereo_dir, refs)


def write_fusion_cfg(stereo_dir: Path, names: list[str]) -> None:
    """Depth maps that the fusion reads."""
    (Path(stereo_dir) / "fusion.cfg").write_text("".join(f"{n}\n" for n in names), encoding="utf-8")


def map_files(workspace: Path, name: str, kind: str) -> tuple[Path, Path]:
    """Depth and normal map of image ``name`` written by COLMAP PatchMatch (``kind``: photometric or
    geometric)."""
    stereo = Path(workspace) / "stereo"
    return (stereo / "depth_maps" / f"{name}.{kind}.bin", stereo / "normal_maps" / f"{name}.{kind}.bin")


def maps_done(workspace: Path, names: list[str], kind: str) -> list[str]:
    """The images of ``names`` whose depth and normal maps of ``kind`` exist, in the order given."""
    return [n for n in names if all(f.is_file() and f.stat().st_size > 0 for f in map_files(workspace, n, kind))]


def geometric_sources(recon: Reconstruction, refs: list[str], max_sources: int, min_shared: int = 5,
                      min_angle_deg: float = 1.0, max_points: int = 100000, max_track: int = 64,
                      seed: int = 0) -> dict[str, list[str]]:
    """Source images for the geometric pass, chosen among ``refs`` only.

    The geometric pass checks each depth map against the depth maps of its
    source images, so a source without a depth map adds nothing. Sources
    picked among all images leave a reference with few or none of them when
    depth maps are made for a part of the images only. Here two references
    count as a pair by the sparse points both see from directions at least
    ``min_angle_deg`` apart; each reference takes the ``max_sources`` images
    with most such points (at least ``min_shared``). A reference without a
    pair gets no entry.
    """
    by_name = {im.name: i for i, im in recon.images.items()}
    keep = [n for n in refs if by_name.get(n) in recon.poses]
    if len(keep) < 2 or len(recon.points) == 0:
        return {}
    xyz = np.asarray(recon.points, np.float64)
    centers = np.array([recon.poses[by_name[n]].center for n in keep], np.float64)
    rows, cols = [], []
    for k, n in enumerate(keep):
        obs = recon.observations.get(by_name[n])
        if obs is not None:
            pid = obs.point_ids
            idx = recon.point_index(pid[pid >= 0])
            idx = np.unique(idx[idx >= 0])
        else:  # no tie point list: the points that project into the image
            idx = visible_points(recon, by_name[n], xyz)
        rows.append(np.full(len(idx), k, np.int64))
        cols.append(idx)
    ref_of = np.concatenate(rows)
    pt_of = np.concatenate(cols)
    n_pts = len(np.unique(pt_of))
    if n_pts > max_points:  # a sample of the points is enough to rank the pairs
        chosen = np.random.default_rng(seed).choice(np.unique(pt_of), max_points, replace=False)
        sel = np.isin(pt_of, chosen)
        ref_of, pt_of = ref_of[sel], pt_of[sel]
    order = np.lexsort((ref_of, pt_of))
    ref_of, pt_of = ref_of[order], pt_of[order]
    cos_min = np.cos(np.radians(min_angle_deg))
    keys = []
    for d in range(1, max_track):  # each pair of images that see the same point, by its distance in the sorted list
        if d >= len(pt_of):
            break
        same = pt_of[:-d] == pt_of[d:]
        if not same.any():
            break
        a, b, p = ref_of[:-d][same], ref_of[d:][same], pt_of[:-d][same]
        va, vb = xyz[p] - centers[a], xyz[p] - centers[b]
        cos = np.einsum("ij,ij->i", va, vb) / np.maximum(
            np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1), 1e-12)
        wide = cos <= cos_min
        a, b = a[wide], b[wide]
        keys.append(a * len(keep) + b)
        keys.append(b * len(keep) + a)
    if not keys:
        return {}
    uniq, counts = np.unique(np.concatenate(keys), return_counts=True)
    first, second = uniq // len(keep), uniq % len(keep)
    ok = counts >= min_shared
    first, second, counts = first[ok], second[ok], counts[ok]
    order = np.lexsort((-counts, first))
    out: dict[str, list[str]] = {}
    for a, b in zip(first[order], second[order]):
        lst = out.setdefault(keep[a], [])
        if len(lst) < max_sources:
            lst.append(keep[b])
    return out


def model_fingerprint(model_dir: Path | None) -> str:
    h = hashlib.sha256()
    if model_dir is not None and Path(model_dir).is_dir():
        for f in sorted(Path(model_dir).iterdir()):
            if f.is_file():
                h.update(f.name.encode())
                h.update(f.read_bytes())
    return h.hexdigest()[:16]


def prepare_workspace(ws: Path, stamp: dict, reuse: bool = True) -> bool:
    """Empty ``ws`` unless it holds depth maps made with the same settings; True when kept.

    COLMAP skips every depth map that already exists, so maps left by a run
    with other settings would be reused silently.
    """
    ws = Path(ws)
    path = ws / "topolux-dense.json"
    if reuse and path.is_file():
        try:
            if json.loads(path.read_text(encoding="utf-8")) == stamp:
                return True
        except (OSError, ValueError):
            pass
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    path.write_text(json.dumps(stamp, indent=1, sort_keys=True), encoding="utf-8")
    return False


# --- GPU jobs -------------------------------------------------------------------------------------

def gpu_free_memory() -> list[tuple[int, int]]:
    """(index, free MiB) of each NVIDIA GPU, empty when nvidia-smi is missing."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = procs.run([exe, "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            try:
                gpus.append((int(parts[0]), int(float(parts[1]))))
            except ValueError:
                continue
    return gpus


def worker_memory_mb(max_image_size: int, aspect: float, sources: int, geom: bool) -> float:
    """GPU memory of one PatchMatch job: per pixel about 12 bytes per source image
    (cost and selection maps), 4 more with the geometric pass, plus about 100."""
    pixels = max_image_size * max_image_size * min(1.0, aspect)
    per_pixel = sources * (16 if geom else 12) + 100
    return pixels * per_pixel / 2**20 + 250


def gpu_index(workers: int, need_mb: float, gpus: list[tuple[int, int]] | None = None, max_auto: int = 3) -> str:
    """COLMAP's ``gpu_index``: each GPU listed once per job it runs.

    PatchMatch sweeps the image one row or column at a time, so one job keeps
    only part of a GPU busy; a second job on the same GPU fills the gaps and
    overlaps the reading of images. With ``workers`` 0 the number of jobs per
    GPU follows its free memory (at most ``max_auto``).
    """
    gpus = gpu_free_memory() if gpus is None else gpus
    if not gpus:
        return "-1" if workers <= 1 else ",".join(["0"] * workers)
    ids = []
    for idx, free in gpus:
        n = workers if workers > 0 else max(1, min(max_auto, int((free - 500) // max(need_mb, 1.0))))
        ids += [str(idx)] * n
    return ",".join(ids)


def aspect_ratio(recon: Reconstruction | None) -> float:
    if recon is None:
        return 0.75
    r = [min(c.width, c.height) / max(c.width, c.height) for c in recon.cameras.values() if c.width and c.height]
    return float(np.median(r)) if r else 0.75


def estimate_minutes(plan: DensePlan, n_views: int, ref: tuple[DensePlan, int, float]) -> float:
    """Rough PatchMatch time from a measured run ``(plan, views, minutes)``.

    Scales with pixels, cost evaluations per pixel (4 hypotheses x samples
    plus the sources) x window pixels, iterations and depth maps. A geometric
    iteration costs about 1.5 photometric ones (25 against 17 minutes in the
    86-image run that set the defaults). Ignores the fixed cost per depth map.
    """
    def work(p: DensePlan, n: int) -> float:
        win = (2 * math.ceil(p.window_radius / p.window_step) + 1) ** 2
        evals = 4 * p.num_samples + 0.5 * p.max_sources
        iters = p.num_iterations + (GEOM_COST * p.geom_iterations if p.geom_consistency else 0.0)
        return p.max_image_size ** 2 * evals * win * iters * n

    rp, rn, rmin = ref
    return rmin * work(plan, n_views) / work(rp, rn)

