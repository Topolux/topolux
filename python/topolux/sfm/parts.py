"""Alignment of a block too large for the memory: overlapping parts, joined into one model.

When aligning all photos of a block at once needs more memory than
``[compute] max_memory_gb`` allows (:func:`topolux.core.memory.alignment_peak`),
the SfM step aligns the block in parts of about ``[sfm] images_per_part``
photos (from the memory by default). The parts are cut by the camera
positions (or, without positions, in name order) so that neighbouring parts
share the photos within ``[compute] submodel_overlap`` metres of their border.

Each part is aligned on its own, in its own frame. The parts are then joined
into one model by the photos they share: the camera centres of those photos
and the tie points seen in them fix the similarity between two parts, and a
tie point both parts found in a shared photo becomes one point, observed by
the photos of both parts. The joined model goes on like the alignment of a
block aligned at once: it is georeferenced and adjusted as one block, on all
control and check points together.

A part that shares too few photos with the others is kept as a further model
(see :mod:`topolux.sfm.blocks`): georeferencing places it by its camera
positions or control points when it can.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from topolux.core import memory
from topolux.core.events import progress_hook, report_progress, reset_progress_hook, set_progress_hook
from topolux.core.model import ImageSet, Reconstruction
from topolux.distributed.partition import partition
from topolux.sfm.base import SfmResult
from topolux.sfm.blocks import MIN_SHARED_PHOTOS, describe, join_parts
from topolux.stages._util import write_json

log = logging.getLogger(__name__)

MIN_PART = 50  # fewer photos per part than this align poorly; the memory limit is then exceeded
CORE_SHARE = 0.7  # photos of a part inside its own area; the rest are the photos it shares
MIN_OVERLAP_PHOTOS = 2 * MIN_SHARED_PHOTOS  # photos a part shares at least with a neighbour
EARTH = 6_371_000.0


def _size(images: ImageSet) -> tuple[int, int]:
    for im in images.images.values():
        if im.width and im.height:
            return im.width, im.height
        cam = images.cameras.get(im.camera_id)
        if cam is not None and cam.width and cam.height:
            return cam.width, cam.height
    return 0, 0


def part_size(cfg, images: ImageSet) -> int:
    """Photos aligned at once in each part, or 0 when the whole block is aligned at once."""
    n = len(images.images)
    if cfg.sfm.images_per_part:
        return cfg.sfm.images_per_part if n > cfg.sfm.images_per_part else 0
    if cfg.compute.split == "off" or n < 2 * MIN_PART:
        return 0
    w, h = _size(images)
    per_photo = memory.features_per_image(w, h, cfg.sfm.max_num_features, cfg.sfm.max_image_size) \
        * memory.BYTES_PER_FEATURE
    peak = memory.alignment_peak(n, w, h, cfg.sfm.max_num_features, cfg.sfm.max_image_size)
    budget = memory.config_budget(cfg)
    if peak <= budget or per_photo <= 0:
        return 0
    per = int((budget - memory.BASE_BYTES) / per_photo) if budget > memory.BASE_BYTES else 0
    if per < MIN_PART:
        log.warning("the memory limit of %.1f GB allows the alignment of only %d photos at once; using %d",
                    budget / memory.GB, max(per, 0), MIN_PART)
        per = MIN_PART
    return per if per < n else 0


def _positions(images: ImageSet, ids: list[int]) -> np.ndarray | None:
    """Local east/north metres of each photo (a photo without a position takes the one before it in name
    order), or None when fewer than half the photos have a position."""
    ll = [(images.images[i].prior.lat, images.images[i].prior.lon) if images.images[i].prior else None
          for i in ids]
    known = [p for p in ll if p is not None]
    if len(known) < max(3, len(ids) // 2):
        return None
    lat0, lon0 = np.median(np.array(known), axis=0)
    last = known[0]
    out = np.zeros((len(ids), 2))
    for k, p in enumerate(ll):
        last = p if p is not None else last
        out[k] = [np.radians(last[1] - lon0) * EARTH * np.cos(np.radians(lat0)), np.radians(last[0] - lat0) * EARTH]
    return out


def _connected(parts: list[np.ndarray]) -> bool:
    """True when every part shares enough photos with another and all parts hang together."""
    sets = [set(p.tolist()) for p in parts]
    linked = {0}
    grew = True
    while grew:
        grew = False
        for k, s in enumerate(sets):
            if k not in linked and any(len(s & sets[j]) >= MIN_OVERLAP_PHOTOS for j in linked):
                linked.add(k)
                grew = True
    return len(linked) == len(sets)


def plan_parts(images: ImageSet, per: int, overlap: float) -> list[list[int]]:
    """The image ids of each part: at most about ``per`` photos, neighbours sharing photos."""
    ids = sorted(images.images, key=lambda i: images.images[i].name)
    core = max(MIN_SHARED_PHOTOS, int(per * CORE_SHARE))
    xy = _positions(images, ids)
    if xy is None:  # in name order, which usually follows the flight or the walk
        shared = max(MIN_OVERLAP_PHOTOS, per - core)
        starts = range(0, max(1, len(ids) - shared), core)
        parts = [np.arange(s, min(len(ids), s + core + shared)) for s in starts]
    else:
        reach = max(overlap, 1.0)
        parts = [idx for _, idx in partition(xy, core, reach)]
        for _ in range(6):  # widen the shared border until every part is linked to the others
            if len(parts) < 2 or _connected(parts):
                break
            wider = [idx for _, idx in partition(xy, core, reach * 1.5)]
            if max(len(p) for p in wider) > per:  # not past the photos a part may hold
                break
            parts, reach = wider, reach * 1.5
        if len(parts) > 1 and not _connected(parts):
            log.warning("some parts share fewer than %d photos with the others and may not be joined; a larger "
                        "[compute] submodel_overlap or [sfm] images_per_part links them", MIN_OVERLAP_PHOTOS)
    big = max(len(p) for p in parts)
    if big > per:
        log.info("the largest part holds %d photos with the ones it shares (%d asked)", big, per)
    return [[ids[k] for k in p] for p in parts]


def _own_cameras(recon: Reconstruction, images: ImageSet) -> Reconstruction:
    """The model with the camera ids of the image set, so that one camera has the same id in every part."""
    to_set: dict[int, int] = {}
    for i, im in recon.images.items():
        orig = images.images.get(i)
        if orig is not None and im.camera_id in recon.cameras:
            to_set[im.camera_id] = min(to_set.get(im.camera_id, orig.camera_id), orig.camera_id)
    if all(k == v for k, v in to_set.items()):
        return recon
    cameras = {to_set.get(c, c): replace(cam, id=to_set.get(c, c)) for c, cam in recon.cameras.items()}
    imgs = {i: replace(im, camera_id=to_set.get(im.camera_id, im.camera_id)) for i, im in recon.images.items()}
    return Reconstruction(cameras, imgs, recon.poses, recon.point_ids, recon.points, recon.colors, recon.errors,
                          recon.observations, recon.frame)


def align_in_parts(engine, images: ImageSet, image_dir, workdir, cfg, threads: int, per: int,
                   **kw) -> SfmResult:
    """Align ``images`` in parts of about ``per`` photos with ``engine`` and join the parts."""
    workdir = Path(workdir)
    parts = plan_parts(images, per, cfg.compute.submodel_overlap)
    n = len(parts)
    log.info("the alignment of the %d photos is too large for the memory at once: aligned in %d parts of "
             "about %d photos that share the photos at their borders, then joined into one model",
             len(images.images), n, per)
    outer = progress_hook()
    results = []
    for k, ids in enumerate(parts):
        sub = ImageSet(cameras=images.cameras, images={i: images.images[i] for i in ids}, root=images.root)

        def hook(f, message, k=k):
            if outer is not None:
                outer(None if f is None else 0.95 * (k + f) / n, f"part {k + 1} of {n}: {message}")

        token = set_progress_hook(hook)
        try:
            res = engine.run(sub, image_dir, workdir / f"part_{k:03d}", cfg.sfm, threads, **kw)
        finally:
            reset_progress_hook(token)
        res.recon = _own_cameras(res.recon, images)
        res.others = [_own_cameras(o, images) for o in res.others]
        log.info("part %d of %d: %d of %d photos aligned, %d points", k + 1, n, len(res.recon.poses), len(ids),
                 len(res.recon.points))
        results.append(res)
    report_progress(0.96, "joining the parts")
    joined, entries, left = join_parts([r.recon for r in results])
    for i, im in images.images.items():
        joined.images.setdefault(i, im)
    others = [results[k].recon for k in left] + [o for r in results for o in r.others]
    # a further model whose photos the joined model already holds adds nothing
    others = [o for o in others if set(o.poses) - set(joined.poses)]
    others.sort(key=lambda m: -len(m.poses))
    workdir.mkdir(parents=True, exist_ok=True)
    write_json(workdir / "parts.json", {
        "images_per_part": per, "parts": [{**e, "images": len(ids), "names": describe(results[k].recon)["names"]}
                                          for k, (e, ids) in enumerate(zip(entries, parts))]})
    info = dict(results[0].info)  # an engine model of the first part is written again from the joined one
    info.update(parts=n, parts_joined=sum(1 for e in entries if e.get("joined")), images_per_part=per)
    log.info("%d of %d parts joined into one model of %d photos and %d points", info["parts_joined"], n,
             len(joined.poses), len(joined.points))
    return SfmResult(joined, info, others)
