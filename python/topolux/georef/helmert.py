"""Seven-parameter similarity (Helmert) transformation: dst = s R src + t."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Similarity:
    s: float
    R: np.ndarray
    t: np.ndarray

    def apply(self, X: np.ndarray) -> np.ndarray:
        return self.s * np.asarray(X, float) @ self.R.T + self.t

    def to_dict(self) -> dict:
        return {"s": float(self.s), "R": self.R.tolist(), "t": self.t.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Similarity":
        return cls(float(d["s"]), np.array(d["R"], float), np.array(d["t"], float))

    @classmethod
    def identity(cls) -> "Similarity":
        return cls(1.0, np.eye(3), np.zeros(3))


def umeyama(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None,
            with_scale: bool = True) -> Similarity:
    """Weighted least-squares similarity (Umeyama 1991)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if len(src) < 3:
        raise ValueError("at least 3 point pairs are needed")
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    mu_s = w @ src
    mu_d = w @ dst
    a = src - mu_s
    b = dst - mu_d
    cov = (b * w[:, None]).T @ a
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = np.sum(w * np.sum(a * a, axis=1))
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return Similarity(s, R, t)


def _non_degenerate(p: np.ndarray, tol: float = 1e-3) -> bool:
    a, b = p[1] - p[0], p[2] - p[0]
    area = np.linalg.norm(np.cross(a, b))
    scale = max(np.linalg.norm(a), np.linalg.norm(b), 1e-12) ** 2
    return area / scale > tol


def ransac_similarity(src, dst, threshold: float, iterations: int = 500, weights=None, seed: int = 0):
    """Robust similarity; returns (Similarity, inlier mask).

    ``threshold`` is in destination units (meters). The final model is a
    weighted least-squares fit on all inliers.
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    n = len(src)
    if n < 3:
        raise ValueError("at least 3 point pairs are needed")
    rng = np.random.default_rng(seed)
    best_mask, best_cost = None, np.inf
    if n == 3:
        best_mask = np.ones(3, bool)
    else:
        for _ in range(iterations):
            idx = rng.choice(n, 3, replace=False)
            if not _non_degenerate(src[idx]):
                continue
            try:
                m = umeyama(src[idx], dst[idx])
            except np.linalg.LinAlgError:
                continue
            r = np.linalg.norm(m.apply(src) - dst, axis=1)
            cost = np.minimum(r, threshold).sum()  # MSAC
            if cost < best_cost:
                best_cost, best_mask = cost, r < threshold
        if best_mask is None or best_mask.sum() < 3:
            best_mask = np.ones(n, bool)
    model = umeyama(src[best_mask], dst[best_mask], None if weights is None else np.asarray(weights)[best_mask])
    # one refinement round with the inliers of the refined model
    r = np.linalg.norm(model.apply(src) - dst, axis=1)
    mask = r < threshold
    if mask.sum() >= 3 and not np.array_equal(mask, best_mask):
        model = umeyama(src[mask], dst[mask], None if weights is None else np.asarray(weights)[mask])
        best_mask = mask
    return model, best_mask
