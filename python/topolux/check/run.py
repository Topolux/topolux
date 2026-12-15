"""The photo check: finds photos that may harm the result, before processing starts.

Nothing is removed by the check. It lists each photo's problems; the user
decides which photos to leave out (``[project] exclude``).

Pixel tests compare a photo with the photos taken just before and after it
by the same camera, so a photo is blurred or dark *for this flight*, whatever
the scene and the camera:

* blur: the photo is matched with the next two overlapping photos (the
  shift is predicted from GPS and gimbal), and the fine detail of the ground
  both show is compared in four directions; the weakest direction counts, so
  motion blur along the flight line is found too, and a darker exposure does
  not count as blur. Photos with no overlapping partner are compared by the
  steepness of their edges with the photos around them;
* exposure: the share of clipped black or white pixels, and the brightness
  against the neighbouring photos in EV (powers of two);
* copies: the same file twice, or a photo nearly identical to the one before.

Metadata tests: photos without GPS among photos with GPS, a different camera
or zoom, long pauses, photos taken near the ground at take-off or landing,
and positions far from all other photos.

Overlap is estimated from the GPS positions, the height above the take-off
point (DJI ``RelativeAltitude``, or ``[check] flight_height``) and the gimbal
angles, over flat ground: forward overlap along each flight line, side
overlap with the neighbouring lines, a map of how many photos see each spot,
gaps in the coverage, and the ground sampling distance.
"""

from __future__ import annotations

import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from topolux.check import footprint as fp
from topolux.check.pixels import STATS_VERSION, grey_image, grey_stats, pair_energies
from topolux.io.exif import ImageMeta, initial_focal_px, read_image_meta

log = logging.getLogger(__name__)

NEIGHBOURS = 7  # photos on each side whose median is the reference of a photo
NEAR_COPY_LEVEL = 1.5  # mean grey difference of the thumbnails below which two photos are near copies
NADIR_PITCH = -60.0  # photos looking down more steeply than this count as nadir for the overlap
GOOD_OVERLAP = 5  # photos over a spot for a reliable 3D point (the usual rule for drone mapping)
PAIR_STEPS = (1, 2)  # each photo is compared with the next and the second next photo it overlaps
CHUNK = 12  # photos per task when reading the photos in parallel
SAME_VIEW_DEG = 20.0  # photos whose gimbal angles differ more than this are not compared

# English texts of the problems; the desktop interface translates them
MESSAGES = {
    "unreadable": "Cannot be read: {error}",
    "blur": "Blurred: {pct} % of the sharpness of the photos around it",
    "overexposed": "Overexposed: {pct} % of the pixels are pure white",
    "underexposed": "Underexposed: {pct} % of the pixels are pure black",
    "exposure_shift": "Brightness differs from the photos around it by {ev} EV",
    "duplicate": "Same file as {other}",
    "near_duplicate": "Nearly the same photo as {other}",
    "no_gps": "No GPS position, unlike the other photos",
    "zoom_differs": "Focal length {f} mm, the other photos have {main} mm",
    "camera_differs": "Taken with another camera ({camera})",
    "time_gap": "Taken {minutes} min after the photo before",
    "on_ground": "Taken {h} m above the take-off point, near the ground",
    "position_outlier": "Position is {d} m away from all other photos",
    "low_forward": "Forward overlap with the next photo is {pct} %",
    "low_side": "Side overlap with the neighbouring flight line is {pct} %",
}
# notes about the whole set of photos
NOTES = {
    "coverage_gap": "{n} gaps in the coverage with no photo, {area} m² in all",
    "no_positions": "Overlap not estimated: the photos have no GPS positions",
    "no_height": "Overlap not estimated: the photos do not store their height above the take-off point; "
                 "set [check] flight_height",
    "no_nadir": "Overlap not estimated: no photo looks down",
}
INFO_KINDS = {"time_gap", "camera_differs"}


@dataclass
class CheckOptions:
    min_sharpness: float = 0.5  # flag photos below this share of the neighbours' sharpness
    max_clipped: float = 0.05  # flag photos with more than this share of pure black or white pixels
    max_exposure_ev: float = 1.0  # flag photos this many EV brighter or darker than their neighbours
    min_forward: float = 0.6  # flag lower forward overlap
    min_side: float = 0.3  # flag lower side overlap
    flight_height: float = 0.0  # height above the ground (m) when the photos do not store it; 0 = from the photos
    overlap: bool = True  # estimate the overlap (drone surveys)
    threads: int = 8

    @classmethod
    def from_config(cls, cfg, threads: int = 0) -> CheckOptions:
        c = cfg.check
        return cls(c.min_sharpness, c.max_clipped, c.max_exposure_ev, c.min_forward_overlap,
                   c.min_side_overlap, c.flight_height, cfg.project.mode == "aerial",
                   threads or cfg.compute.threads or 8)


@dataclass
class Issue:
    kind: str
    values: dict = field(default_factory=dict)

    @property
    def severity(self) -> str:
        return "info" if self.kind in INFO_KINDS else "warning"

    def text(self) -> str:
        return MESSAGES.get(self.kind, NOTES.get(self.kind, self.kind)).format(**self.values)


@dataclass
class PhotoCheck:
    name: str
    issues: list[Issue] = field(default_factory=list)
    excluded: bool = False
    sharpness: float | None = None  # share of the neighbours' sharpness
    exposure_ev: float | None = None  # brightness against the neighbours
    dark: float | None = None
    bright: float | None = None
    forward: float | None = None
    side: float | None = None
    gsd_m: float | None = None
    line: int | None = None

    @property
    def flagged(self) -> bool:
        return any(i.severity == "warning" for i in self.issues)


@dataclass
class CheckResult:
    photos: list[PhotoCheck]
    summary: dict = field(default_factory=dict)
    notes: list[Issue] = field(default_factory=list)
    coverage: np.ndarray | None = None  # photos over each cell (north up)
    origin: tuple[float, float] = (0.0, 0.0)  # west, north edge of the coverage grid (local metres)
    cell: float = 0.0
    centers: np.ndarray | None = None  # (east, north) of the photos with a position, local metres

    def flagged(self) -> list[str]:
        """Names of the photos with a warning."""
        return [p.name for p in self.photos if p.flagged]

    def to_dict(self) -> dict:
        photos = []
        for p in self.photos:
            d = asdict(p)
            d["issues"] = [{"kind": i.kind, "severity": i.severity, "text": i.text(), "values": i.values}
                           for i in p.issues]
            photos.append(d)
        return {"summary": self.summary,
                "notes": [{"kind": n.kind, "text": n.text(), "values": n.values} for n in self.notes],
                "photos": photos}

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path

    @classmethod
    def load(cls, path) -> CheckResult:
        d = json.loads(Path(path).read_text())
        photos = []
        for p in d.get("photos", []):
            issues = [Issue(i["kind"], i.get("values", {})) for i in p.pop("issues", [])]
            photos.append(PhotoCheck(issues=issues, **p))
        notes = [Issue(n["kind"], n.get("values", {})) for n in d.get("notes", [])]
        return cls(photos, d.get("summary", {}), notes)

    def coverage_rgba(self, max_size: int = 900) -> np.ndarray | None:
        """Map of photos per spot: red 1, orange 2, yellow 3 and 4, green 5 or more, gaps magenta."""
        c = self.coverage
        if c is None or c.size == 0:
            return None
        k = max(1, int(math.ceil(max(c.shape) / max_size)))
        c = c[::k, ::k]
        rgba = np.zeros(c.shape + (4,), np.uint8)
        colours = [(0, (0, 0, 0, 0)), (1, (215, 48, 39, 255)), (2, (244, 140, 60, 255)), (3, (240, 200, 60, 255)),
                   (4, (240, 200, 60, 255)), (GOOD_OVERLAP, (60, 160, 80, 255))]
        for n, col in colours:
            sel = c >= n if n == GOOD_OVERLAP else c == n
            rgba[sel] = col
        rgba[fp.holes(c)] = (200, 40, 200, 255)
        if self.centers is not None and len(self.centers):
            cell = self.cell * k
            col = ((self.centers[:, 0] - self.origin[0]) / cell).astype(int)
            row = ((self.origin[1] - self.centers[:, 1]) / cell).astype(int)
            ok = (row >= 0) & (row < c.shape[0]) & (col >= 0) & (col < c.shape[1])
            for r, q in zip(row[ok], col[ok]):
                rgba[max(0, r - 1):r + 2, max(0, q - 1):q + 2] = (30, 30, 30, 255)
        return rgba


# ---------------------------------------------------------------------------


def _pair_guess(ma: ImageMeta, mb: ImageMeta, opt: CheckOptions):
    """How photo ``b`` is shifted against ``a`` (full-size pixels), from GPS and gimbal.

    "skip" when the two look in clearly different directions (a turn at the
    end of a flight line), None when nothing is known (the pair is matched
    without a guess).
    """
    if ma.gimbal is None or mb.gimbal is None:
        return None
    (ya, pa, ra), (yb, pb, _) = ma.gimbal, mb.gimbal
    if abs((ya - yb + 180.0) % 360.0 - 180.0) > SAME_VIEW_DEG or abs(pa - pb) > SAME_VIEW_DEG:
        return "skip"
    h = opt.flight_height if opt.flight_height > 0 else ma.relative_alt
    if not (ma.has_gps and mb.has_gps and pa <= NADIR_PITCH and h and h > 0):
        return None
    f, _ = initial_focal_px(ma)
    e = fp.local_en([ma.lat, mb.lat], [ma.lon, mb.lon])
    d = np.array([e[1, 0] - e[0, 0], e[1, 1] - e[0, 1], 0.0])
    axes = fp.camera_axes(ya, pa, ra)
    return [round(float(d @ axes[:, 0]) * f / h, 1), round(float(d @ axes[:, 1]) * f / h, 1)]


def _pixel_stats(paths, metas, orders, opt: CheckOptions, cache_path, progress):
    """Pixel statistics of every photo and the comparison of overlapping pairs.

    Photos are read in capture order, a few at a time per task, so each photo
    is decoded about once although it is compared with up to four others.
    Results of unchanged files come from ``cache_path``.
    """
    cache = {}
    if cache_path is not None and Path(cache_path).is_file():
        try:
            cache = json.loads(Path(cache_path).read_text())
        except (OSError, ValueError):
            cache = {}
    if cache.get("version") != STATS_VERSION:
        cache = {}
    old_photos, old_pairs = cache.get("photos", {}), cache.get("pairs", {})
    keys: dict[int, list] = {}
    for idx in orders:
        for i in idx:
            try:
                st = paths[i].stat()
                keys[i] = [st.st_size, st.st_mtime_ns]
            except OSError:
                keys[i] = None
    stats: list = [(None, None)] * len(paths)
    pairs: dict[tuple[int, int], dict | None] = {}
    new_photos, new_pairs = {}, {}
    todo = []
    for idx in orders:
        for s0 in range(0, len(idx), CHUNK):
            todo.append((idx, s0))

    def pair_key(i, j):
        return f"{paths[i]}\n{paths[j]}"

    def run(task):
        idx, s0 = task
        greys: dict[int, tuple] = {}
        errors: dict[int, str] = {}

        def grey(i):
            if i not in greys and i not in errors:
                m = metas[i]
                try:
                    greys[i] = grey_image(paths[i], m.width, m.height)
                except Exception as exc:  # noqa: BLE001 - reported as an unreadable photo
                    errors[i] = str(exc) or type(exc).__name__
            return greys.get(i)

        out_stats, out_pairs = {}, {}
        for k in range(s0, min(s0 + CHUNK, len(idx))):
            i = idx[k]
            hit = old_photos.get(str(paths[i]))
            if hit is not None and hit.get("key") == keys[i]:
                out_stats[i] = (hit["stats"], None)
            else:
                g = grey(i)
                out_stats[i] = (grey_stats(*g), None) if g is not None else (None, errors.get(i, "unreadable"))
            for step in PAIR_STEPS:
                if k + step >= len(idx):
                    continue
                j = idx[k + step]
                guess = _pair_guess(metas[i], metas[j], opt)
                if guess == "skip":
                    continue
                pk = pair_key(i, j)
                hit = old_pairs.get(pk)
                if hit is not None and hit.get("keys") == [keys[i], keys[j]] and hit.get("guess") == guess:
                    out_pairs[(i, j)] = (pk, hit)
                    continue
                ga, gb = grey(i), grey(j)
                res = None
                if ga is not None and gb is not None:
                    scale = max(ga[0].shape) / max(metas[i].width, metas[i].height, 1)
                    g = None if guess is None else (guess[0] * scale, guess[1] * scale)
                    try:
                        res = pair_energies(ga[0], gb[0], g)
                    except Exception:  # noqa: BLE001 - the pair is simply not compared
                        res = None
                out_pairs[(i, j)] = (pk, {"keys": [keys[i], keys[j]], "guess": guess, "result": res})
        return out_stats, out_pairs

    done = 0
    total = sum(len(idx) for idx in orders)
    with ThreadPoolExecutor(max_workers=max(1, min(opt.threads or 1, 16))) as ex:
        for out_stats, out_pairs in ex.map(run, todo):
            for i, st in out_stats.items():
                stats[i] = st
                if st[0] is not None:
                    new_photos[str(paths[i])] = {"key": keys[i], "stats": st[0]}
            for ij, (pk, entry) in out_pairs.items():
                pairs[ij] = entry["result"]
                new_pairs[pk] = entry
            done += len(out_stats)
            if progress:
                progress(done / max(1, total), f"checking photo {done} of {total}")
    if cache_path is not None:
        try:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).write_text(json.dumps({"version": STATS_VERSION, "photos": new_photos,
                                                    "pairs": new_pairs}))
        except OSError:
            log.debug("could not write the photo check cache %s", cache_path)
    return stats, pairs


def _pair_sharpness(pairs: dict) -> dict[int, float]:
    """Each photo's detail against its overlapping neighbours over the same ground.

    For every compared pair, the ratio of fine detail (square root of the
    energy ratio, at most 1) is taken in the weakest of four directions, so
    motion blur in one direction counts. A photo's value is its lowest ratio,
    or the second lowest when it has three or more pairs: a photo is blurred
    when overlapping photos show clearly more detail of the same ground, and
    a blurred neighbour (ratio above 1, cut to 1) does not hide anything.
    """
    rel: dict[int, list[float]] = {}
    for (i, j), res in pairs.items():
        if res is None:
            continue
        ea, eb = np.asarray(res["a"], float), np.asarray(res["b"], float)
        ok = (ea > 1e-9) & (eb > 1e-9)
        if not ok.any():
            continue
        r = np.sqrt(ea[ok] / eb[ok])
        rel.setdefault(i, []).append(min(1.0, float(r.min())))
        rel.setdefault(j, []).append(min(1.0, float((1.0 / r).min())))
    out = {}
    for i, v in rel.items():
        v.sort()
        out[i] = v[1] if len(v) >= 3 else v[0]  # with three or more pairs one odd pair is ignored
    return out


def _neighbour_median(values: np.ndarray, order: np.ndarray, k: int = NEIGHBOURS) -> np.ndarray:
    """Median of up to ``k`` valid values on each side of every element, in ``order``."""
    v = values[order]
    ref = np.full(len(v), np.nan)
    for j in range(len(v)):
        w = np.concatenate([v[max(0, j - k):j], v[j + 1:j + 1 + k]])
        w = w[np.isfinite(w)]
        if len(w) >= 2:
            ref[j] = np.median(w)
    out = np.empty_like(ref)
    out[order] = ref
    return out


def _capture_order(idx: list[int], metas, names) -> list[int]:
    if all(metas[i] is not None and metas[i].timestamp is not None for i in idx):
        return sorted(idx, key=lambda i: (metas[i].timestamp, names[i]))
    return sorted(idx, key=lambda i: names[i])


def _fmt(x: float, nd: int = 0) -> str:
    return f"{x:.{nd}f}"


def check_images(paths, root, options: CheckOptions | None = None, metas: list | None = None,
                 excluded=(), cache_path=None, progress=None, names: list[str] | None = None) -> CheckResult:
    """Check ``paths`` (photos under ``root``, or named by ``names``); see the module docs."""
    opt = options or CheckOptions()
    paths = [Path(p) for p in paths]
    root = Path(root)
    if names is None:
        names = [p.relative_to(root).as_posix() if p.is_relative_to(root) else p.name for p in paths]
    excluded = set(excluded)
    photos = [PhotoCheck(n, excluded=n in excluded) for n in names]
    result = CheckResult(photos)
    if not paths:
        return result

    def say(f, msg):
        if progress:
            progress(f, msg)

    if metas is None:
        metas = []
        for p, ph in zip(paths, photos):
            try:
                metas.append(read_image_meta(p))
            except Exception as exc:  # noqa: BLE001
                metas.append(None)
                ph.issues.append(Issue("unreadable", {"error": str(exc) or type(exc).__name__}))
    # -- per camera, in capture order -----------------------------------------------------------------------
    read = [i for i in range(len(paths)) if metas[i] is not None]
    groups: dict[tuple, list[int]] = {}
    for i in read:
        m = metas[i]
        groups.setdefault((m.make, m.model, m.width, m.height), []).append(i)
    orders = {g: _capture_order(idx, metas, names) for g, idx in groups.items()}
    say(0.05, "reading the photos")
    stats, pairs = _pixel_stats(paths, metas, list(orders.values()), opt, cache_path,
                                lambda f, m: say(0.05 + 0.85 * f, m))
    for ph, (_st, err) in zip(photos, stats):
        if err is not None and not any(i.kind == "unreadable" for i in ph.issues):
            ph.issues.append(Issue("unreadable", {"error": err}))
    ok = [i for i in read if stats[i][0] is not None]
    orders = {g: [i for i in idx if stats[i][0] is not None] for g, idx in orders.items()}
    orders = groups = {g: idx for g, idx in orders.items() if idx}
    by_pair = _pair_sharpness(pairs)

    # -- pixel tests against the neighbouring photos ---------------------------------------------------------
    for idx in orders.values():
        edge = np.array([np.nan if stats[i][0]["sharpness"] is None else stats[i][0]["sharpness"] for i in idx],
                        float)
        mean = np.array([stats[i][0]["mean"] for i in idx], float)
        o = np.arange(len(idx))
        ref_e = _neighbour_median(edge, o)
        ref_m = _neighbour_median(mean, o)
        if len(idx) >= 3:  # few photos: compare with all others
            with np.errstate(all="ignore"):
                ref_e = np.where(np.isfinite(ref_e), ref_e, np.nanmedian(edge))
            ref_m = np.where(np.isfinite(ref_m), ref_m, np.median(mean))
        for j, i in enumerate(idx):
            st, ph = stats[i][0], photos[i]
            ph.dark, ph.bright = round(st["dark"], 4), round(st["bright"], 4)
            if i in by_pair:
                ph.sharpness = round(by_pair[i], 3)
            elif np.isfinite(edge[j]) and np.isfinite(ref_e[j]) and ref_e[j] > 0:
                # no overlapping neighbour: edge steepness against the photos around it, squared to
                # match the scale of the detail ratio
                ph.sharpness = round(float(edge[j] / ref_e[j]) ** 2, 3)
            if ph.sharpness is not None and ph.sharpness < opt.min_sharpness:
                ph.issues.append(Issue("blur", {"pct": round(100 * min(ph.sharpness, 1.0))}))
            if st["bright"] > opt.max_clipped:
                ph.issues.append(Issue("overexposed", {"pct": round(100 * st["bright"])}))
            if st["dark"] > opt.max_clipped:
                ph.issues.append(Issue("underexposed", {"pct": round(100 * st["dark"])}))
            if np.isfinite(ref_m[j]) and ref_m[j] > 0 and mean[j] > 0:
                ev = math.log2(mean[j] / ref_m[j])
                ph.exposure_ev = round(ev, 2)
                clipped = any(x.kind in ("overexposed", "underexposed") for x in ph.issues)
                if abs(ev) > opt.max_exposure_ev and not clipped:
                    ph.issues.append(Issue("exposure_shift", {"ev": f"{ev:+.1f}"}))
        # near copies: a photo nearly identical to the one taken just before it
        for a, b in zip(idx, idx[1:]):
            ta = np.asarray(stats[a][0]["thumb"], float)
            tb = np.asarray(stats[b][0]["thumb"], float)
            if ta.shape != tb.shape or float(np.abs(ta - tb).mean()) >= NEAR_COPY_LEVEL:
                continue
            ma, mb = metas[a], metas[b]
            if ma.has_gps and mb.has_gps:
                e = fp.local_en([ma.lat, mb.lat], [ma.lon, mb.lon])
                if float(np.hypot(*(e[1] - e[0]))) > 1.0:  # the drone moved: a hover over the same view
                    continue
            if stats[a][0]["digest"] != stats[b][0]["digest"]:
                photos[b].issues.append(Issue("near_duplicate", {"other": names[a]}))

    # -- identical files ----------------------------------------------------------------------------------
    first: dict[str, int] = {}
    for i in sorted(ok, key=lambda i: names[i]):
        dg = stats[i][0]["digest"]
        if dg in first:
            photos[i].issues.append(Issue("duplicate", {"other": names[first[dg]]}))
        else:
            first[dg] = i

    # -- metadata --------------------------------------------------------------------------------------------
    good = [i for i in range(len(paths)) if metas[i] is not None]
    with_gps = [i for i in good if metas[i].has_gps]
    if len(with_gps) * 2 >= len(good):
        for i in good:
            if not metas[i].has_gps:
                photos[i].issues.append(Issue("no_gps"))
    setups: dict[tuple, list[int]] = {}
    for i in good:
        f = metas[i].focal_mm or metas[i].focal_35mm or 0.0
        setups.setdefault((metas[i].make, metas[i].model, metas[i].width, metas[i].height, round(f, 1)),
                          []).append(i)
    if len(setups) > 1:
        main = max(setups, key=lambda k: len(setups[k]))
        for key, idx in setups.items():
            if key == main:
                continue
            same_camera = key[:4] == main[:4]
            for i in idx:
                if same_camera:
                    photos[i].issues.append(Issue("zoom_differs", {"f": _fmt(key[4], 1), "main": _fmt(main[4], 1)}))
                else:
                    cam = " ".join(x for x in key[:2] if x) or f"{key[2]} x {key[3]}"
                    photos[i].issues.append(Issue("camera_differs", {"camera": cam}))
    for idx in orders.values():
        times = [metas[i].timestamp for i in idx]
        if len(idx) < 3 or any(t is None for t in times):
            continue
        dt = np.diff(np.array(times, float))
        typical = float(np.median(dt[dt > 0])) if np.any(dt > 0) else 0.0
        limit = max(20.0 * typical, 120.0)
        for k, d in enumerate(dt, 1):
            if d > limit:
                photos[idx[k]].issues.append(Issue("time_gap", {"minutes": _fmt(d / 60.0, 1)}))
    rel = np.array([metas[i].relative_alt if metas[i].relative_alt is not None else np.nan for i in good])
    if np.isfinite(rel).sum() >= 3:
        med = float(np.nanmedian(rel))
        if med > 10.0:
            for i, h in zip(good, rel):
                if np.isfinite(h) and h < 0.2 * med:
                    photos[i].issues.append(Issue("on_ground", {"h": _fmt(h, 1)}))
    summary = result.summary
    summary.update({"photos": len(paths), "checked": len(ok), "with_gps": len(with_gps),
                    "cameras": len(groups), "excluded": sum(p.excluded for p in photos)})
    en = None
    if len(with_gps) >= 3:
        en = fp.local_en([metas[i].lat for i in with_gps], [metas[i].lon for i in with_gps])
        d = np.hypot(en[:, None, 0] - en[None, :, 0], en[:, None, 1] - en[None, :, 1]) if len(en) <= 3000 else None
        if d is not None:
            np.fill_diagonal(d, np.inf)
            nn = d.min(axis=1)
            limit = max(10.0 * float(np.median(nn)), 50.0)
            for i, v in zip(with_gps, nn):
                if v > limit:
                    photos[i].issues.append(Issue("position_outlier", {"d": _fmt(v)}))

    # -- overlap ---------------------------------------------------------------------------------------------
    if opt.overlap:  # on the photos that will be processed: not those left out, nor second copies
        use = [k for k, i in enumerate(with_gps)
               if not photos[i].excluded and not any(x.kind == "duplicate" for x in photos[i].issues)]
        _overlap(result, metas, names, [with_gps[k] for k in use], en[use] if en is not None and use else None,
                 orders, opt)
    say(1.0, "photo check done")
    counts: dict[str, int] = {}
    for p in photos:
        for i in p.issues:
            counts[i.kind] = counts.get(i.kind, 0) + 1
    summary["flagged"] = sum(p.flagged for p in photos)
    summary["issues"] = counts
    return result


def _overlap(result: CheckResult, metas, names, with_gps, en, orders, opt: CheckOptions) -> None:
    photos, summary = result.photos, result.summary
    if en is None:
        result.notes.append(Issue("no_positions"))
        return
    pos = dict(zip(with_gps, en))
    heights = {}
    for i in with_gps:
        m = metas[i]
        h = opt.flight_height if opt.flight_height > 0 else m.relative_alt
        if h is not None and h > 0:
            heights[i] = float(h)
    if not heights:
        result.notes.append(Issue("no_height"))
        return
    prints: dict[int, np.ndarray] = {}
    nadir: set[int] = set()
    gsd = []
    for i, h in heights.items():
        m: ImageMeta = metas[i]
        yaw, pitch, roll = m.gimbal if m.gimbal is not None else (0.0, -90.0, 0.0)
        f, _ = initial_focal_px(m)
        p = fp.footprint(pos[i], h, m.width, m.height, f, yaw, pitch, roll)
        if p is None:
            continue
        prints[i] = p
        down = -fp.camera_axes(yaw, pitch, roll)[2, 2]
        photos[i].gsd_m = round(h / max(down, 1e-3) / f, 4)
        if pitch <= NADIR_PITCH:
            nadir.add(i)
            gsd.append(photos[i].gsd_m)
    if not prints:
        result.notes.append(Issue("no_nadir"))
        return
    # photos without gimbal angles: assume the image top points along the flight line
    no_yaw = [i for i in prints if metas[i].gimbal is None]
    fwd_all, side_all = [], []
    line_of: dict[int, int] = {}
    base = 0
    for idx in orders.values():
        seq = [i for i in idx if i in nadir]
        if len(seq) < 2:
            continue
        lines = fp.flight_lines(np.array([pos[i] for i in seq])) + base
        base = int(lines.max()) + 1
        if no_yaw:
            for k, i in enumerate(seq):
                if i in no_yaw:
                    j = seq[k + 1] if k + 1 < len(seq) else seq[k - 1]
                    dx, dy = (pos[j] - pos[i]) * (1 if k + 1 < len(seq) else -1)
                    m = metas[i]
                    f, _ = initial_focal_px(m)
                    prints[i] = fp.footprint(pos[i], heights[i], m.width, m.height, f,
                                             math.degrees(math.atan2(dx, dy)))
        for k, i in enumerate(seq):
            line_of[i] = int(lines[k])
            photos[i].line = int(lines[k])
            nxt = seq[k + 1] if k + 1 < len(seq) and lines[k + 1] == lines[k] else None
            prv = seq[k - 1] if k > 0 and lines[k - 1] == lines[k] else None
            other = nxt if nxt is not None else prv
            if other is None:
                continue
            v = fp.overlap_fraction(prints[i], prints[other])
            photos[i].forward = round(v, 3)
            fwd_all.append(v)
            if v < opt.min_forward:
                photos[i].issues.append(Issue("low_forward", {"pct": round(100 * v)}))
    # side overlap: the most overlapping photo of another line
    ids = [i for i in line_of]
    if ids and len(set(line_of.values())) > 1:
        c = np.array([prints[i].mean(axis=0) for i in ids])
        r = np.array([np.max(np.hypot(*(prints[i] - prints[i].mean(axis=0)).T)) for i in ids])
        for a, i in enumerate(ids):
            near = np.flatnonzero(np.hypot(*(c - c[a]).T) < r + r[a])
            best = 0.0
            for b in near:
                j = ids[b]
                if line_of[j] != line_of[i]:
                    best = max(best, fp.overlap_fraction(prints[i], prints[j]))
            photos[i].side = round(best, 3)
            side_all.append(best)
            if best < opt.min_side:
                photos[i].issues.append(Issue("low_side", {"pct": round(100 * best)}))
    # coverage map and gaps
    short = [min(np.ptp(p[:, 0]), np.ptp(p[:, 1])) for p in prints.values()]
    cell = max(0.05, float(np.median(short)) / 80.0)
    count, origin, cell = fp.coverage_grid(list(prints.values()), cell)
    gaps = fp.holes(count)
    result.coverage, result.origin, result.cell = count, origin, cell
    result.centers = np.array([pos[i] for i in prints])
    covered = count > 0
    if gaps.any():
        import cv2

        n, _ = cv2.connectedComponents(gaps.astype(np.uint8), connectivity=4)
        area = float(gaps.sum() * cell * cell)
        result.notes.append(Issue("coverage_gap", {"n": n - 1, "area": _fmt(area)}))
    summary.update({
        "flight_height_m": round(float(np.median(list(heights.values()))), 2),
        "gsd_m": round(float(np.median(gsd)), 4) if gsd else None,
        "forward_overlap": round(float(np.median(fwd_all)), 3) if fwd_all else None,
        "side_overlap": round(float(np.median(side_all)), 3) if side_all else None,
        "lines": len(set(line_of.values())),
        "area_m2": round(float(covered.sum() * cell * cell), 1),
        f"area_seen_by_{GOOD_OVERLAP}_or_more": round(float((count >= GOOD_OVERLAP).sum() / max(1, covered.sum())),
                                                      3),
        "gaps_m2": round(float(gaps.sum() * cell * cell), 1),
        "height_from": "setting" if opt.flight_height > 0 else "photos",
    })


def check_project(cfg, progress=None, threads: int = 0) -> CheckResult:
    """Check the photos of a project, including those it leaves out (marked as excluded)."""
    from topolux.stages.importer import image_names, project_images

    paths = project_images(cfg, keep_excluded=True)
    cache = cfg.workdir / "check" / "pixels.json"
    return check_images(paths, cfg.image_dir, CheckOptions.from_config(cfg, threads),
                        excluded=cfg.project.exclude, cache_path=cache, progress=progress,
                        names=image_names(cfg, paths))
