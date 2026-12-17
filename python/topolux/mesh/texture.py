"""Multi-view texture atlas for a mesh.

1. Every image scores the faces it sees (in front, inside the frame, facing
   it, not hidden behind other faces; C++ kernel ``face_views``); the score
   is the projected area, so close and frontal views win.
2. Each face takes its best view; a few smoothing passes move a face to the
   view of most of its neighbours when that view also sees it well, which
   gives larger patches and fewer seams.
3. Faces that share an edge and a view form a chart. A chart whose box is
   mostly empty (a long or winding patch) is cut into image tiles; each
   piece's pixels are cut from its image, scaled down where the image is
   finer than the texel size, and packed into atlas pages.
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
SPLIT_FILL = 2.0  # a chart whose box is more than this many times its faces' area is cut up
SPLIT_SMALLEST = 48  # pieces no wider or taller than this (atlas pixels) are not cut further
SPLIT_ROUNDS = 8  # cuts into quarters at most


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


def _tri_area(p: np.ndarray) -> np.ndarray:
    """Areas of triangles ``p`` (N, 3, 2)."""
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))


def _boxes(piece: np.ndarray, n: int, faces_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.full((n, 2), np.inf)
    hi = np.full((n, 2), -np.inf)
    np.minimum.at(lo, piece, faces_px.min(1))
    np.maximum.at(hi, piece, faces_px.max(1))
    return lo, hi


def _pieces(chart: np.ndarray, faces_px: np.ndarray, k_face: np.ndarray, fill: float = SPLIT_FILL,
            smallest: int = SPLIT_SMALLEST, rounds: int = SPLIT_ROUNDS) -> np.ndarray:
    """Piece id per face. A chart whose box is mostly empty (a long, winding or holed patch) is cut
    into quarters of its box, again and again, until each piece's box is mostly its faces' pixels or
    no more than ``smallest`` atlas pixels across, so the atlas holds the faces and not the boxes."""
    piece = np.unique(chart, return_inverse=True)[1].astype(np.int64)
    if not len(piece):
        return piece
    cen = faces_px.mean(1)
    used_f = _tri_area(faces_px) * k_face ** 2
    for _ in range(rounds):
        n = int(piece.max()) + 1
        lo, hi = _boxes(piece, n, faces_px)
        k = np.zeros(n)
        np.maximum.at(k, piece, k_face)
        size = np.maximum(hi - lo, 1.0) * k[:, None]  # atlas pixels
        used = np.bincount(piece, weights=used_f, minlength=n)
        split = (size[:, 0] * size[:, 1] > fill * np.maximum(used, 1.0)) & (size.max(1) > smallest)
        if not split.any():
            break
        mid = (lo + hi) / 2
        quad = (cen[:, 0] > mid[piece, 0]).astype(np.int64) + 2 * (cen[:, 1] > mid[piece, 1])
        quad[~split[piece]] = 0
        piece = np.unique(piece * 4 + quad, return_inverse=True)[1].astype(np.int64)
    return piece


def texture_mesh(mesh: Mesh, recon: Reconstruction, image_root=None, image_scale: float = 0.5,
                 page_size: int = 4096, smooth_iterations: int = 3, buffer_scale: float = 2.0,
                 depth_tol: float = 0.01, prefetch: int = 4, loader=load_image,
                 fill_rgb=(128, 128, 128), texel_size: float = 0.0) -> Texture:
    """Build a texture atlas for ``mesh`` from the oriented images.

    Images are decoded at ``image_scale``. With ``texel_size`` (metres), a
    patch whose image pixels are finer than that on the surface is stored
    at that size, so close or oblique views do not fill the atlas with
    detail the rest of the surface lacks.
    """
    import cv2

    M = mesh.n_faces
    labels, scores, uvs = select_views(mesh, recon, buffer_scale, depth_tol)
    choice = smooth_labels(mesh, labels, scores, smooth_iterations)
    rows = np.arange(M)
    label = labels[rows, choice]
    uv_px = uvs[rows, choice].reshape(M, 3, 2)
    textured = label >= 0
    chart = connected_charts(mesh, np.where(textured, label, -1))
    tf = np.nonzero(textured)[0]
    # face corners in the decoded images (the scale is known only after decoding; use the nominal one)
    nominal = {}
    for i in np.unique(label[tf]):
        cam = recon.cameras[recon.images[int(i)].camera_id]
        nominal[int(i)] = (max(1, round(cam.width * image_scale)) / cam.width,
                           max(1, round(cam.height * image_scale)) / cam.height)
    sxy = np.array([nominal[int(i)] for i in label[tf]], np.float64).reshape(-1, 2)
    fpx = uv_px[tf].astype(np.float64) * sxy[:, None, :]
    # atlas pixels per decoded pixel, per chart: 1, or less where the images resolve finer than texel_size
    k_face = np.ones(len(tf))
    _, ch = np.unique(chart[tf], return_inverse=True)
    if texel_size and texel_size > 0 and len(tf):
        v = mesh.vertices[mesh.faces[tf]]
        area_m = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
        px = np.bincount(ch, weights=_tri_area(fpx))
        m2 = np.bincount(ch, weights=area_m)
        density = px / np.maximum(m2, 1e-12)  # decoded pixels per square metre
        k_face = np.minimum(1.0, np.sqrt(1.0 / (texel_size * texel_size) / np.maximum(density, 1e-12)))[ch]
    piece = _pieces(ch, fpx, k_face) if len(tf) else np.zeros(0, np.int64)
    n_pc = int(piece.max()) + 1 if len(piece) else 0
    order = np.argsort(piece, kind="stable")
    bounds = np.searchsorted(piece[order], np.arange(n_pc + 1))
    pc_faces = [order[bounds[q]:bounds[q + 1]] for q in range(n_pc)]  # indices into tf
    pc_label = np.zeros(n_pc, np.int64)
    pc_label[piece] = label[tf]
    pc_k = np.ones(n_pc)
    pc_k[piece] = k_face
    lo = np.full((n_pc, 2), np.inf)
    hi = np.full((n_pc, 2), -np.inf)
    if n_pc:
        lo, hi = _boxes(piece, n_pc, fpx)
    by_image: dict[int, list[int]] = defaultdict(list)
    boxes = {}
    for q in range(n_pc):
        i = int(pc_label[q])
        by_image[i].append(q)
        k = pc_k[q]
        cam = recon.cameras[recon.images[i].camera_id]
        sx, sy = nominal[i]
        pad = PAD / k  # PAD atlas pixels around each piece
        x0 = max(0, int(np.floor(lo[q, 0] - pad)))
        y0 = max(0, int(np.floor(lo[q, 1] - pad)))
        x1 = min(round(cam.width * sx), int(np.ceil(hi[q, 0] + pad)))
        y1 = min(round(cam.height * sy), int(np.ceil(hi[q, 1] + pad)))
        w, h = max(x1 - x0, 1), max(y1 - y0, 1)
        boxes[q] = (x0, y0, w, h, max(1, int(np.ceil(w * k))), max(1, int(np.ceil(h * k))))
    sizes = [(boxes[q][5], boxes[q][4]) for q in range(n_pc)] + [(8, 8)]  # last box: fill colour
    page = max(page_size, max((max(h, w) for h, w in sizes), default=8))
    places, n_pages = _pack(sizes, page)
    used_h = defaultdict(int)
    for (pg, y, _x), (h, _w) in zip(places, sizes):
        used_h[pg] = max(used_h[pg], y + h)
    pages = [np.full((max(used_h[p], 8), page, 3), fill_rgb, np.uint8) for p in range(n_pages)]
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
            for q in by_image[i]:
                x0, y0, w, h, ow, oh = boxes[q]
                pg, py, px = places[q]
                crop = img[y0 : y0 + h, x0 : x0 + w, :3]
                if crop.size == 0:
                    continue
                ch_, cw_ = crop.shape[:2]
                if (ow, oh) != (cw_, ch_):
                    ow_, oh_ = (max(1, round(cw_ * ow / w)), max(1, round(ch_ * oh / h)))
                    crop = cv2.resize(np.ascontiguousarray(crop), (ow_, oh_), interpolation=cv2.INTER_AREA)
                rx, ry = crop.shape[1] / cw_, crop.shape[0] / ch_
                pages[pg][py : py + crop.shape[0], px : px + crop.shape[1]] = crop
                fs = tf[pc_faces[q]]
                qx = uv_px[fs] * (sx_real, sy_real)
                uv[fs, :, 0] = px + (qx[:, :, 0] - x0) * rx
                uv[fs, :, 1] = py + (qx[:, :, 1] - y0) * ry
                face_page[fs] = pg
    heights = np.array([p.shape[0] for p in pages], np.float32)
    uv_out = np.empty_like(uv)
    uv_out[:, :, 0] = uv[:, :, 0] / page
    uv_out[:, :, 1] = 1.0 - uv[:, :, 1] / heights[face_page][:, None]
    n_charts = int(ch.max()) + 1 if len(tf) else 0
    filled = sum(int(p.shape[0]) * page for p in pages)
    info = {"faces": int(M), "textured_faces": int(textured.sum()), "charts": n_charts, "pieces": n_pc,
            "pages": n_pages, "views_used": len(ids), "page_size": int(page),
            "atlas_megapixels": round(filled / 1e6, 1), "texel_size": float(texel_size or 0.0)}
    log.info("texture: %d of %d faces, %d charts in %d pieces from %d images, %d pages (%.0f megapixels)",
             info["textured_faces"], M, n_charts, n_pc, len(ids), n_pages, filled / 1e6)
    return Texture(uv_out, face_page, pages, info)

