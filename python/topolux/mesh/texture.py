"""Multi-view texture atlas for a mesh.

1. Every image scores the faces it sees (in front, inside the frame, facing
   it, not hidden behind other faces; C++ kernel ``face_views``); the score
   is the projected area, so close and frontal views win.
2. Each face takes its best view; a few smoothing passes move a face to the
   view of most of its neighbours when that view also sees it well, which
   gives larger patches and fewer seams.
3. Faces that share an edge and a view form a chart. Each chart's pixels are
   cut from its image and packed into atlas pages.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from topolux import accel
from topolux.core.events import report_progress
from topolux.core.model import Reconstruction
from topolux.mesh.mesh import Mesh, Texture
from topolux.raster.ortho import load_image

log = logging.getLogger(__name__)

TOP_K = 3
PAD = 2  # pixels around each chart, against bleeding at mip levels


def _image_path(recon, i, image_root):
    rec = recon.images[i]
    p = Path(rec.path) if rec.path else Path(rec.name)
    return p if p.is_absolute() or image_root is None else Path(image_root) / p


def select_views(mesh: Mesh, recon: Reconstruction, buffer_scale: float = 2.0, depth_tol: float = 0.01,
                 edge_margin: float = 0.01):
    """Top-K views per face: (labels (M, K) int, scores (M, K) float32, uvs (M, K, 6) float32 full-res pixels)."""
    M = mesh.n_faces
    labels = np.full((M, TOP_K), -1, np.int64)
    scores = np.zeros((M, TOP_K), np.float32)
    uvs = np.zeros((M, TOP_K, 6), np.float32)
    ids = list(recon.registered_ids)
    for k, i in enumerate(ids):
        report_progress(0.5 * k / max(len(ids), 1), "")
        cam = recon.cameras[recon.images[i].camera_id]
        pose = recon.poses[i]
        s, uv = accel.face_views(mesh.vertices, mesh.faces, cam.brown, pose.R, pose.t, cam.width, cam.height,
                                 buffer_scale, depth_tol, edge_margin)
        # only faces where this view beats the current K-th best can change; an equal score would sort
        # after the existing one (stable) and be cut, so this keeps the result identical
        hit = np.nonzero((s > 0) & (s > scores[:, -1]))[0]
        if len(hit) == 0:
            continue
        # insert into the sorted top-K lists
        cand_s = np.concatenate([scores[hit], s[hit, None]], axis=1)
        cand_l = np.concatenate([labels[hit], np.full((len(hit), 1), i)], axis=1)
        cand_uv = np.concatenate([uvs[hit], uv[hit, None, :]], axis=1)
        order = np.argsort(-cand_s, axis=1, kind="stable")[:, :TOP_K]
        rows = np.arange(len(hit))[:, None]
        scores[hit] = cand_s[rows, order]
        labels[hit] = cand_l[rows, order]
        uvs[hit] = cand_uv[rows, order]
    return labels, scores, uvs


def smooth_labels(mesh: Mesh, labels, scores, iterations: int = 3, keep: float = 0.5) -> np.ndarray:
    """Index (0..K-1) of the chosen view per face after neighbour smoothing.

    A face switches to the view most of its edge neighbours use when that
    view is among its candidates with at least ``keep`` times its best score.
    """
    M = mesh.n_faces
    choice = np.zeros(M, np.int64)
    if M == 0 or iterations <= 0:
        return choice
    fa, fb = mesh.edges_to_faces()
    if len(fa) == 0:
        return choice
    a = np.concatenate([fa, fb])
    b = np.concatenate([fb, fa])
    best = scores[:, 0]
    for _ in range(iterations):
        cur = labels[np.arange(M), choice]
        nb_label = cur[b]
        changed = False
        for k in range(1, TOP_K):
            cand = labels[:, k]
            ok = (cand >= 0) & (scores[:, k] >= keep * best)
            votes_k = np.bincount(a, weights=(nb_label == cand[a]).astype(float), minlength=M)
            votes_cur = np.bincount(a, weights=(nb_label == cur[a]).astype(float), minlength=M)
            switch = ok & (votes_k >= 2) & (votes_k > votes_cur) & (choice != k)
            if switch.any():
                choice[switch] = k
                cur = labels[np.arange(M), choice]
                nb_label = cur[b]
                changed = True
        if not changed:
            break
    return choice


def connected_charts(mesh: Mesh, label: np.ndarray) -> np.ndarray:
    """Chart id per face: faces joined by an edge and sharing ``label``."""
    M = mesh.n_faces
    parent = np.arange(M)
    fa, fb = mesh.edges_to_faces()
    same = label[fa] == label[fb]
    a, b = fa[same], fb[same]
    while len(a):
        pa, pb = parent[a], parent[b]
        lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
        diff = lo != hi
        if not diff.any():
            break
        np.minimum.at(parent, hi[diff], lo[diff])
        while True:
            nxt = parent[parent]
            if (nxt == parent).all():
                break
            parent = nxt
    return np.unique(parent, return_inverse=True)[1]


def _pack(sizes, page: int):
    """Shelf packing of (h, w) boxes; returns [(page, y, x)] in input order."""
    order = sorted(range(len(sizes)), key=lambda k: -sizes[k][0])
    out = [None] * len(sizes)
    pg, y, x, shelf = 0, 0, 0, 0
    for k in order:
        h, w = sizes[k]
        if x + w > page:
            y += shelf
            x, shelf = 0, 0
        if y + h > page:
            pg += 1
            y, x, shelf = 0, 0, 0
        out[k] = (pg, y, x)
        x += w
        shelf = max(shelf, h)
    return out, pg + 1


def texture_mesh(mesh: Mesh, recon: Reconstruction, image_root=None, image_scale: float = 0.5,
                 page_size: int = 4096, smooth_iterations: int = 3, buffer_scale: float = 2.0,
                 depth_tol: float = 0.01, prefetch: int = 4, loader=load_image,
                 fill_rgb=(128, 128, 128)) -> Texture:
    """Build a texture atlas for ``mesh`` from the oriented images."""
    M = mesh.n_faces
    labels, scores, uvs = select_views(mesh, recon, buffer_scale, depth_tol)
    choice = smooth_labels(mesh, labels, scores, smooth_iterations)
    rows = np.arange(M)
    label = labels[rows, choice]
    uv_px = uvs[rows, choice].reshape(M, 3, 2)
    textured = label >= 0
    chart = connected_charts(mesh, np.where(textured, label, -1))
    # chart boxes in the decoded image (scale known only after decoding; use the nominal one)
    by_image: dict[int, list[int]] = defaultdict(list)
    chart_faces = defaultdict(list)
    for f in np.nonzero(textured)[0]:
        chart_faces[chart[f]].append(f)
    chart_ids = list(chart_faces)
    chart_label = {c: int(label[chart_faces[c][0]]) for c in chart_ids}
    for c in chart_ids:
        by_image[chart_label[c]].append(c)
    boxes = {}
    for c in chart_ids:
        i = chart_label[c]
        cam = recon.cameras[recon.images[i].camera_id]
        sx = max(1, round(cam.width * image_scale)) / cam.width
        sy = max(1, round(cam.height * image_scale)) / cam.height
        p = uv_px[chart_faces[c]].reshape(-1, 2) * (sx, sy)
        x0 = max(0, int(np.floor(p[:, 0].min())) - PAD)
        y0 = max(0, int(np.floor(p[:, 1].min())) - PAD)
        x1 = min(round(cam.width * sx), int(np.ceil(p[:, 0].max())) + PAD)
        y1 = min(round(cam.height * sy), int(np.ceil(p[:, 1].max())) + PAD)
        boxes[c] = (x0, y0, max(x1 - x0, 1), max(y1 - y0, 1), sx, sy)
    sizes = [(boxes[c][3], boxes[c][2]) for c in chart_ids] + [(8, 8)]  # last box: fill colour
    page = max(page_size, max((max(h, w) for h, w in sizes), default=8))
    places, n_pages = _pack(sizes, page)
    used_h = defaultdict(int)
    for (pg, y, _x), (h, _w) in zip(places, sizes):
        used_h[pg] = max(used_h[pg], y + h)
    pages = [np.full((max(used_h[p], 8), page, 3), fill_rgb, np.uint8) for p in range(n_pages)]
    place = dict(zip(chart_ids, places[:-1]))
    fill_pg, fill_y, fill_x = places[-1]
    face_page = np.full(M, fill_pg, np.int32)
    uv = np.zeros((M, 3, 2), np.float32)
    uv[:, :, 0] = fill_x + 4
    uv[:, :, 1] = fill_y + 4
    ids = list(by_image)
    with ThreadPoolExecutor(max_workers=max(1, prefetch)) as ex:
        futs = [ex.submit(loader, _image_path(recon, i, image_root), image_scale) for i in ids]
        for n, (i, fut) in enumerate(zip(ids, futs)):
            report_progress(0.5 + 0.5 * n / max(len(ids), 1), "")
            try:
                img, sx_real, sy_real = fut.result()
            except OSError as exc:
                log.warning("texture: skipping %s: %s", recon.images[i].name, exc)
                continue
            for c in by_image[i]:
                x0, y0, w, h, sx, sy = boxes[c]
                pg, py, px = place[c]
                crop = img[y0 : y0 + h, x0 : x0 + w]
                pages[pg][py : py + crop.shape[0], px : px + crop.shape[1]] = crop[:, :, :3]
                fs = chart_faces[c]
                q = uv_px[fs] * (sx_real, sy_real)
                uv[fs, :, 0] = px + q[:, :, 0] - x0
                uv[fs, :, 1] = py + q[:, :, 1] - y0
                face_page[fs] = pg
    heights = np.array([p.shape[0] for p in pages], np.float32)
    uv_out = np.empty_like(uv)
    uv_out[:, :, 0] = uv[:, :, 0] / page
    uv_out[:, :, 1] = 1.0 - uv[:, :, 1] / heights[face_page][:, None]
    info = {"faces": int(M), "textured_faces": int(textured.sum()), "charts": len(chart_ids), "pages": n_pages,
            "views_used": len(ids), "page_size": int(page)}
    log.info("texture: %d of %d faces, %d charts from %d images, %d pages", info["textured_faces"], M,
             len(chart_ids), len(ids), n_pages)
    return Texture(uv_out, face_page, pages, info)

