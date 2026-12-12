"""GNSS trajectory: positions over time with uncertainty."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GPS_EPOCH_UNIX = 315964800.0  # 1980-01-06T00:00:00Z
GPS_UTC_LEAP_S = 18.0  # GPS - UTC since 2017-01-01


def gps_week_tow_to_unix(week, tow, to_utc: bool = True) -> np.ndarray:
    t = GPS_EPOCH_UNIX + np.asarray(week, dtype=np.float64) * 604800.0 + np.asarray(tow, dtype=np.float64)
    return t - GPS_UTC_LEAP_S if to_utc else t


@dataclass
class Trajectory:
    """Epochs of a GNSS solution.

    ``times`` are UTC seconds since 1970. ``coords`` are in ``crs``; for a
    geographic CRS the order is (lat, lon, h). ``sigma`` holds 1-sigma in
    east, north, up (m). ``quality`` follows RTKLIB: 1 fix, 2 float, 5 single.
    """

    times: np.ndarray
    coords: np.ndarray
    crs: str = "EPSG:4979"
    sigma: np.ndarray | None = None
    quality: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.times = np.asarray(self.times, dtype=np.float64)
        self.coords = np.asarray(self.coords, dtype=np.float64).reshape(-1, 3)
        order = np.argsort(self.times, kind="stable")
        self.times = self.times[order]
        self.coords = self.coords[order]
        if self.sigma is not None:
            self.sigma = np.asarray(self.sigma, dtype=np.float64).reshape(-1, 3)[order]
        if self.quality is not None:
            self.quality = np.asarray(self.quality)[order]

    def __len__(self) -> int:
        return len(self.times)

    def interpolate(self, t, max_gap_s: float = 1.0):
        """Linear interpolation at times ``t``.

        Returns (coords (N, 3), sigma (N, 3) or None, ok (N,) bool). A time is
        accepted only if both neighbouring epochs lie within ``max_gap_s``.
        """
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        n = len(self.times)
        out = np.full((len(t), 3), np.nan)
        sig = None if self.sigma is None else np.full((len(t), 3), np.nan)
        ok = np.zeros(len(t), dtype=bool)
        if n == 0:
            return out, sig, ok
        i1 = np.clip(np.searchsorted(self.times, t), 1, max(n - 1, 1))
        i0 = i1 - 1
        if n == 1:
            i0 = i1 = np.zeros(len(t), dtype=np.int64)
        t0, t1 = self.times[i0], self.times[i1]
        exact = np.isclose(t, t0, atol=1e-6) | np.isclose(t, t1, atol=1e-6)
        within = (t >= t0) & (t <= t1) & ((t - t0) <= max_gap_s) & ((t1 - t) <= max_gap_s)
        ok = np.isfinite(t) & (within | exact)
        span = np.where(t1 > t0, t1 - t0, 1.0)
        w = np.clip((t - t0) / span, 0.0, 1.0)[:, None]
        out = (1 - w) * self.coords[i0] + w * self.coords[i1]
        out[~ok] = np.nan
        if self.sigma is not None:
            sig = np.maximum(self.sigma[i0], self.sigma[i1])
            sig[~ok] = np.nan
        return out, sig, ok
