"""Take the alignment of some photos from a model that is already aligned.

A run in parts (see :mod:`topolux.distributed.auto`) gives each submodel the
photos of one area. When the whole block was aligned before, for instance to
mark the control points after the alignment, each submodel takes its photos'
poses, cameras and tie points from that model instead of aligning again.
"""

from __future__ import annotations

import numpy as np

from topolux.core.model import ImageRecord, ImageSet, Observations, Reconstruction


def subset_model(model: Reconstruction, images: ImageSet, min_views: int = 2) -> Reconstruction:
    """The part of ``model`` seen by the photos of ``images``, keyed by the ids of ``images``.

    Photos are matched by name. Tie points stay when at least ``min_views`` of the kept photos see
    them; the other observations become untriangulated. Photos of ``images`` that ``model`` does
    not hold stay unregistered, as after an alignment that left them out.
    """
    by_name = images.by_name()
    old_to_new: dict[int, int] = {}
    for i, im in model.images.items():
        rec = by_name.get(im.name)
        if rec is not None and i in model.poses:
            old_to_new[i] = rec.id
    counts = np.zeros(len(model.point_ids), np.int64)
    for i in old_to_new:
        obs = model.observations.get(i)
        if obs is None:
            continue
        idx = model.point_index(obs.point_ids[obs.point_ids >= 0])
        np.add.at(counts, idx[idx >= 0], 1)
    keep = counts >= min_views
    kept_ids = model.point_ids[keep]
    out = Reconstruction(point_ids=kept_ids.copy(), points=model.points[keep].copy(),
                         colors=model.colors[keep].copy() if len(model.colors) == len(keep) else model.colors,
                         errors=model.errors[keep].copy() if len(model.errors) == len(keep) else model.errors,
                         frame=model.frame)
    kept_set = np.sort(kept_ids)
    for old, new in old_to_new.items():
        src = model.images[old]
        rec = ImageRecord.from_dict(by_name[src.name].to_dict())
        rec.camera_id = src.camera_id
        out.images[new] = rec
        out.poses[new] = model.poses[old]
        if src.camera_id in model.cameras:
            out.cameras[src.camera_id] = model.cameras[src.camera_id]
        obs = model.observations.get(old)
        if obs is not None:
            pid = obs.point_ids.copy()
            ok = pid >= 0
            pos = np.searchsorted(kept_set, pid[ok])
            pos = np.clip(pos, 0, max(len(kept_set) - 1, 0))
            hit = kept_set[pos] == pid[ok] if len(kept_set) else np.zeros(int(ok.sum()), bool)
            sub = pid[ok]
            sub[~hit] = -1
            pid[ok] = sub
            out.observations[new] = Observations(obs.xy.copy(), pid)
    for rec in images.images.values():  # unregistered photos stay listed, for the statistics
        out.images.setdefault(rec.id, rec)
    return out
