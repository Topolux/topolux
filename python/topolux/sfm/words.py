"""Image similarity from SIFT features grouped into visual words.

Each photo's SIFT descriptors (read from the feature database) are assigned
to a small vocabulary learned from the project's own photos; a photo becomes a
histogram of words weighted by how rare each word is (tf-idf). Photos of the
same object from very different places (the air and the ground, outside and
through a window) share words even where their overall look differs, so the
similarity finds pairs that positions and whole-image descriptors miss.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

WORDS = 1024
PER_IMAGE = 1500  # descriptors of a photo used for its histogram
TRAIN = 100_000  # descriptors used to learn the vocabulary
ITERATIONS = 8


def read_descriptors(db: Path, names: list[str]) -> list[np.ndarray]:
    """SIFT descriptors (rows x 128, uint8) of each photo in ``names``, empty where none."""
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
        ids = dict(con.execute("SELECT name, image_id FROM images").fetchall())
        out = []
        for n in names:
            iid = ids.get(n)
            row = con.execute("SELECT rows, cols, data FROM descriptors WHERE image_id=?", (iid,)).fetchone() \
                if iid is not None else None
            if not row or not row[0] or row[2] is None:
                out.append(np.zeros((0, 128), np.uint8))
                continue
            rows, cols, data = row
            out.append(np.frombuffer(data, np.uint8).reshape(rows, cols)[:, :128])
    return out


def _subset(d: np.ndarray, k: int, rng) -> np.ndarray:
    return d if len(d) <= k else d[np.sort(rng.choice(len(d), k, replace=False))]


def _nearest(x: np.ndarray, centres: np.ndarray, c2: np.ndarray, chunk: int = 8192) -> np.ndarray:
    out = np.empty(len(x), np.int64)
    for a in range(0, len(x), chunk):
        b = x[a:a + chunk]
        out[a:a + chunk] = np.argmax(b @ centres.T - 0.5 * c2, axis=1)
    return out


def vocabulary(descs: list[np.ndarray], words: int = WORDS, seed: int = 0) -> np.ndarray:
    """Word centres (words x 128, float32) by k-means on a sample of the descriptors."""
    rng = np.random.default_rng(seed)
    per = max(1, TRAIN // max(1, len(descs)))
    x = np.concatenate([_subset(d, per, rng) for d in descs if len(d)]).astype(np.float32)
    words = max(2, min(words, len(x) // 4))
    centres = x[rng.choice(len(x), words, replace=False)].copy()
    for _ in range(ITERATIONS):
        lab = _nearest(x, centres, (centres ** 2).sum(1))
        sums = np.zeros_like(centres)
        np.add.at(sums, lab, x)
        cnt = np.bincount(lab, minlength=words)
        empty = cnt == 0
        centres[~empty] = sums[~empty] / cnt[~empty, None]
        if empty.any():  # restart empty words on random descriptors
            centres[empty] = x[rng.choice(len(x), int(empty.sum()), replace=False)]
    return centres


def word_vectors(descs: list[np.ndarray], centres: np.ndarray, seed: int = 1) -> np.ndarray:
    """tf-idf word histograms of the photos (rows of unit length)."""
    rng = np.random.default_rng(seed)
    c2 = (centres ** 2).sum(1)
    hist = np.zeros((len(descs), len(centres)), np.float32)
    for i, d in enumerate(descs):
        if len(d):
            lab = _nearest(_subset(d, PER_IMAGE, rng).astype(np.float32), centres, c2)
            hist[i] = np.bincount(lab, minlength=len(centres))
    df = (hist > 0).sum(0)
    idf = np.log((len(descs) + 1) / (df + 1)).astype(np.float32)
    v = np.sqrt(hist) * idf  # square root: a word repeated many times (texture) counts less
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(norm, 1e-12)


def similarity_vectors(db: Path, names: list[str]) -> np.ndarray | None:
    """Unit word vectors of the photos ``names`` from the feature database, or None without descriptors."""
    descs = read_descriptors(db, names)
    if sum(len(d) > 0 for d in descs) < 2:
        return None
    centres = vocabulary(descs)
    log.info("visual words: %d words from the features of %d photos", len(centres), len(descs))
    return word_vectors(descs, centres)
