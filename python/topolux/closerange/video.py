"""Key frames from video files.

Frames are examined at ``max_fps`` on small grey copies. A new key frame is
taken once the view has moved ``advance`` of the frame width since the last
one (phase correlation), choosing the sharpest frame (variance of the
Laplacian) of the stretch where the move is reached, so blurred frames are
skipped. A frame whose content no longer correlates with the last key frame
(fast turn, walking forward) also counts as moved. The chosen frames are
then decoded at full size and saved as JPEG with the camera make, model,
35 mm focal length and, when the video has one, its location in EXIF, so
the import stage groups them as one camera.

Decoding uses OpenCV, whose wheels carry an LGPL build of FFmpeg: phone
videos (H.264 and HEVC, also 10-bit HDR, in MOV or MP4, portrait or
landscape) need nothing else installed. Tags come from
:mod:`topolux.closerange.mp4meta`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from topolux.closerange.mp4meta import parse_iso6709, read_tags

log = logging.getLogger(__name__)

SMALL = 320  # width of the grey copies used for selection
DEFAULT_FOCAL_35MM = 28.0  # typical phone main camera in video mode
VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".3gp", ".avi", ".mkv", ".mts", ".m2ts", ".webm", ".insv")


class VideoError(RuntimeError):
    pass


def _cv2():
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - a dependency of topolux
        raise VideoError("video input needs OpenCV (pip install opencv-python-headless)") from exc
    return cv2


@dataclass
class VideoInfo:
    width: int = 0  # as displayed, after rotation
    height: int = 0
    fps: float = 0.0
    frames: int = 0
    rotation: int = 0  # degrees the decoder turns the frames
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.frames / self.fps if self.fps else 0.0

    @property
    def make(self) -> str:
        for k in ("com.apple.quicktime.make", "com.android.manufacturer", "make", "manufacturer"):
            if self.tags.get(k):
                return self.tags[k]
        return ""

    @property
    def model(self) -> str:
        for k in ("com.apple.quicktime.model", "com.android.model", "model"):
            if self.tags.get(k):
                return self.tags[k]
        return ""

    @property
    def focal_35mm(self) -> float | None:
        for k, v in self.tags.items():
            if "35mm" in k and "focal" in k:
                try:
                    f = float(re.findall(r"[\d.]+", v)[0])
                except (IndexError, ValueError):
                    continue
                if 8 <= f <= 400:
                    return f
        return None

    @property
    def location(self) -> tuple[float, float, float | None] | None:
        for k, v in self.tags.items():
            if "location" in k or k == "xyz":
                loc = parse_iso6709(v)
                if loc:
                    return loc
        return None


def _open(path: Path):
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"{path}: cannot open the video (unknown format or damaged file)")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def probe(path: Path) -> VideoInfo:
    cv2 = _cv2()
    cap = _open(path)
    try:
        rot = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META))) % 360
        ok, img = cap.read()  # size as displayed: the decoder already turned the frame
        h, w = img.shape[:2] if ok else (0, 0)
        info = VideoInfo(w, h, float(cap.get(cv2.CAP_PROP_FPS) or 0.0), max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))),
                         rot, read_tags(path))
    finally:
        cap.release()
    if not info.width:
        raise VideoError(f"{path}: no video stream found")
    return info


def _step(info: VideoInfo, max_fps: float) -> int:
    return max(1, int(round(info.fps / max_fps))) if info.fps and max_fps > 0 else 1


def grey_frames(path: Path, step: int, width: int = SMALL):
    """Yield (frame index, grey uint8 array ``width`` pixels wide) for every ``step``-th frame."""
    cv2 = _cv2()
    cap = _open(path)
    k = 0
    try:
        while True:
            if k % step:
                if not cap.grab():
                    break
            else:
                ok, img = cap.read()
                if not ok:
                    break
                h = max(2, int(round(width * img.shape[0] / img.shape[1])))
                small = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
                yield k, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            k += 1
    finally:
        cap.release()
    if k == 0:
        raise VideoError(f"{path}: no frame could be decoded")


def sharpness(g: np.ndarray) -> float:
    """Variance of the Laplacian: low for blurred frames."""
    f = g.astype(np.float32)
    lap = -4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]
    return float(lap.var())


def _window(shape) -> np.ndarray:
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1])).astype(np.float32)


def phase_shift(a: np.ndarray, b: np.ndarray, win: np.ndarray | None = None) -> tuple[float, float, float]:
    """Translation (dy, dx) in pixels from ``a`` to ``b`` and the correlation peak (0 to 1)."""
    win = _window(a.shape) if win is None else win
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    cross = fb * np.conj(fa)
    cross /= np.maximum(np.abs(cross), 1e-9)
    corr = np.fft.irfft2(cross, s=a.shape)
    k = int(np.argmax(corr))
    dy, dx = np.unravel_index(k, corr.shape)
    peak = float(corr.flat[k])
    if dy > a.shape[0] // 2:
        dy -= a.shape[0]
    if dx > a.shape[1] // 2:
        dx -= a.shape[1]
    return float(dy), float(dx), peak


@dataclass
class _Cand:
    t: float
    grey: np.ndarray
    sharp: float
    motion: float = 0.0


def select_keyframes(samples, advance: float = 0.2, min_sharpness: float = 0.6, max_frames: int = 0,
                     min_peak: float = 0.06) -> list[float]:
    """Keys (frame indices or times) of the key frames among ``samples``, an iterable of (key, grey array).

    ``motion`` of a frame is its shift from the last key frame as a fraction of
    the frame width, or 1 when its content no longer correlates (``min_peak``).
    """
    keys: list[float] = []
    key: _Cand | None = None
    win = None
    buf: list[_Cand] = []
    sharp_hist: list[float] = []

    def ok_sharp(c: _Cand) -> bool:
        ref = np.median(sharp_hist[-50:]) if sharp_hist else c.sharp
        return c.sharp >= min_sharpness * ref

    def motion(c: _Cand) -> float:
        dy, dx, peak = phase_shift(key.grey.astype(np.float32), c.grey.astype(np.float32), win)
        if peak < min_peak:
            return 1.0
        return float(np.hypot(dy, dx) / c.grey.shape[1])

    for t, g in samples:
        c = _Cand(float(t), np.asarray(g), sharpness(np.asarray(g)))
        sharp_hist.append(c.sharp)
        if win is None:
            win = _window(c.grey.shape)
        if key is None:
            buf.append(c)
            if len(buf) >= 3:  # first key frame: sharpest of the first frames
                key = max(buf, key=lambda x: x.sharp)
                keys.append(key.t)
                buf = [b for b in buf if b.t > key.t]
                for b in buf:
                    b.motion = motion(b)
            continue
        c.motion = motion(c)
        buf.append(c)
        if c.motion >= advance:
            pool = [b for b in buf if b.motion >= 0.7 * advance and ok_sharp(b)] or [c]
            best = max(pool, key=lambda x: x.sharp)
            key = best
            keys.append(best.t)
            if max_frames and len(keys) >= max_frames:
                return keys
            buf = [b for b in buf if b.t > best.t]
            for b in buf:
                b.motion = motion(b)
    if key is None and buf:
        keys.append(max(buf, key=lambda x: x.sharp).t)
    elif buf and buf[-1].motion >= 0.7 * advance:  # end of the video: close the last stretch
        pool = [b for b in buf if b.motion >= 0.7 * advance and ok_sharp(b)] or buf[-1:]
        keys.append(max(pool, key=lambda x: x.sharp).t)
    return keys


def _exif(make: str, model: str, focal35: float, width: int, height: int, location=None,
          when: str | None = None) -> bytes:
    from PIL import Image
    from PIL.TiffImagePlugin import IFDRational as Fraction

    ex = Image.Exif()
    ex[0x010F] = make or "video"  # Make
    ex[0x0110] = model or "video"  # Model
    sub = ex.get_ifd(0x8769)
    sub[0xA405] = int(round(focal35))  # FocalLengthIn35mmFilm
    sub[0xA002] = width
    sub[0xA003] = height
    if when:
        sub[0x9003] = when  # DateTimeOriginal
    if location:
        lat, lon, alt = location

        def dms(v: float):
            v = abs(v)
            d = int(v)
            m = int((v - d) * 60)
            sec = Fraction(round((v - d - m / 60) * 3600 * 10000), 10000)
            return (Fraction(d), Fraction(m), sec)

        gps = ex.get_ifd(0x8825)
        gps[0x0001] = "N" if lat >= 0 else "S"
        gps[0x0002] = dms(lat)
        gps[0x0003] = "E" if lon >= 0 else "W"
        gps[0x0004] = dms(lon)
        if alt is not None:
            gps[0x0005] = 0 if alt >= 0 else 1
            gps[0x0006] = Fraction(round(abs(alt) * 1000), 1000)
    return ex.tobytes()


def _video_time(tags: dict[str, str]) -> str | None:
    """Recording time as an EXIF date ("YYYY:MM:DD HH:MM:SS") from the video tags."""
    for k in ("com.apple.quicktime.creationdate", "creation_time", "date"):
        m = re.match(r"(\d{4})-(\d\d)-(\d\d)[T ](\d\d):(\d\d):(\d\d)", tags.get(k, ""))
        if m:
            return "{}:{}:{} {}:{}:{}".format(*m.groups())
    return None


@dataclass
class FramesResult:
    folder: Path
    files: list[Path]
    times: list[float]
    info: VideoInfo
    focal_35mm: float
    focal_source: str


def save_frames(path: Path, indices: list[int], fps: float, folder: Path, exif: bytes, max_size: int = 0,
                quality: int = 95, progress=None) -> list[Path]:
    """Decode the frames ``indices`` at full size in one pass and save them as JPEG."""
    from PIL import Image

    cv2 = _cv2()
    want = sorted(set(indices))
    cap = _open(path)
    out: list[Path] = []
    k = 0
    try:
        for n, idx in enumerate(want):
            while k < idx:
                if not cap.grab():
                    raise VideoError(f"{path}: video ended before frame {idx}")
                k += 1
            ok, img = cap.read()
            k += 1
            if not ok:
                raise VideoError(f"{path}: cannot decode frame {idx}")
            im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if max_size and max(im.size) > max_size:
                s = max_size / max(im.size)
                im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
            t = idx / fps if fps else float(idx)
            dst = folder / f"{safe_stem(path)}_{int(round(t * 1000)):08d}.jpg"
            im.save(dst, "JPEG", quality=quality, exif=exif)
            out.append(dst)
            if progress:
                progress(n / max(1, len(want)), f"{path.name}: saving key frame {n + 1} of {len(want)}")
    finally:
        cap.release()
    return out


def extract_keyframes(path: Path, folder: Path, cfg, progress=None) -> FramesResult:
    """Select and save the key frames of one video into ``folder`` (emptied first).

    ``cfg`` is a :class:`~topolux.core.config.VideoSection`; ``progress(fraction, message)``
    is called while working.
    """
    path = Path(path)
    info = probe(path)
    step = _step(info, cfg.max_fps)
    n_est = info.frames // step if info.frames else 0

    def samples():
        for n, (k, g) in enumerate(grey_frames(path, step, SMALL)):
            if progress and n_est and n % 10 == 0:
                progress(0.6 * min(1.0, n / n_est), f"{path.name}: frame {k} of {info.frames}")
            yield k, g

    keys = select_keyframes(samples(), cfg.advance, cfg.min_sharpness, cfg.max_frames)
    if cfg.focal_35mm:
        focal, src = cfg.focal_35mm, "config"
    elif info.focal_35mm:
        focal, src = info.focal_35mm, "video"
    else:
        focal, src = DEFAULT_FOCAL_35MM, "default"
    folder = Path(folder)
    if folder.exists():
        for old in folder.glob("*.jpg"):
            old.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    w, h = info.width, info.height
    if cfg.max_size and max(w, h) > cfg.max_size:
        s = cfg.max_size / max(w, h)
        w, h = max(1, round(w * s)), max(1, round(h * s))
    exif = _exif(info.make, info.model, focal, w, h, info.location, _video_time(info.tags))

    def prog(f, msg):
        if progress:
            progress(0.6 + 0.4 * f, msg)

    files = save_frames(path, keys, info.fps, folder, exif, cfg.max_size, cfg.jpeg_quality, prog)
    times = [k / info.fps if info.fps else float(k) for k in sorted(set(keys))]
    log.info("%s: %d key frames from %.1f s of video (focal %.0f mm eq., %s)", path.name, len(files),
             info.duration, focal, src)
    return FramesResult(folder, files, times, info, focal, src)


def safe_stem(video: Path | str) -> str:
    """File name of ``video`` without its extension, made safe for key frame names.

    Spaces and other separators become ``_``, because COLMAP's pair lists
    separate image names by spaces (``WhatsApp Video 2026-12-14 at 17.19.17``
    becomes ``WhatsApp_Video_2026-12-14_at_17.19.17``).
    """
    stem = re.sub(r"[^\w.\-]+", "_", Path(video).stem, flags=re.UNICODE).strip("_.")
    return stem or "video"


def frames_folder(cfg, video: Path) -> Path:
    """Folder under ``project.images`` that receives the key frames of ``video``."""
    return cfg.image_dir / f"video_{safe_stem(video)}"


def project_videos(cfg) -> list[Path]:
    """Videos of the project: ``video.files``, plus with ``video.scan`` the videos in the image folder
    and the image group folders. A video beside a photo of the same name (an iPhone Live Photo) is
    skipped."""
    out = [cfg.resolve(v) for v in cfg.video.files]
    if cfg.video.scan:
        root = cfg.image_dir
        folders = [root] + [root / g.folder for g in cfg.project.groups]
        exts = {e.lower() for e in cfg.project.image_extensions}
        for d in folders:
            if not d.is_dir():
                continue
            files = [p for p in d.iterdir() if p.is_file()]
            photos = {p.stem.lower() for p in files if p.suffix.lower() in exts}
            for p in sorted(files):
                if p.suffix.lower() in VIDEO_EXTENSIONS and p.stem.lower() not in photos and p not in out:
                    out.append(p)
    return out
