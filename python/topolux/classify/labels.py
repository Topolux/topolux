"""Connected components of a boolean grid (8-connected), with array operations only."""

from __future__ import annotations

import numpy as np


def label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Labels 1..n of the 8-connected components of ``mask`` (0 elsewhere) and n.

    Minimum-label propagation over the neighbours with pointer jumping; the
    number of rounds grows with the logarithm of the component size for
    compact shapes.
    """
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    big = h * w
    lab = np.where(mask, np.arange(big).reshape(h, w), big)
    pad = np.full((h + 2, w + 2), big, np.int64)
    while True:
        pad[1:-1, 1:-1] = lab
        best = lab.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    np.minimum(best, pad[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx], out=best)
        best = np.where(mask, best, big)
        flat = np.append(best.ravel(), big)
        for _ in range(4):  # pointer jumping: follow labels to their own labels
            flat = flat[flat]
        best = flat[:-1].reshape(h, w)
        if np.array_equal(best, lab):
            break
        lab = best
    roots, out = np.unique(lab[mask], return_inverse=True)
    res = np.zeros((h, w), np.int64)
    res[mask] = out.ravel() + 1
    return res, len(roots)
