"""Sample survey for trying Topolux without downloading data.

``topolux sample DIR`` renders a small drone survey of a procedural scene
(rolling ground, roads, a few buildings) seen by nadir cameras with lens
distortion. The images carry EXIF GPS positions and focal length like a
drone's, and ground control points are painted as checkerboard targets
with their image measurements in ``gcp_obs.csv``. The true camera centres
and surface are kept in ``truth/`` so results can be checked.

The scene is rendered by marching rays through a height grid, so it is
fully deterministic for a given seed.

With ``rolling_shutter`` (``topolux sample --rolling-shutter``) the photos are
taken in flight by a rolling shutter camera: each image row is rendered from
where the drone was when that row was read out (33 ms readout of a DJI
FC330), and the photos carry DJI flight speeds and sub-second times, so the
correction of the bundle adjustment can be tried and seen in the report.

With ``rig`` (``topolux sample --rig``) a five-camera oblique head flies over
a small town: a nadir camera and four cameras tilted 45 degrees forward,
backward, left and right, all fixed to each other and released together.
Each camera writes into its own folder with the same file name per moment,
as such heads do, and the rig constants are kept in ``truth/rig.json``.
With ``high_nadir`` (``topolux sample --rig --high-nadir 100``) a second,
single nadir camera also flies over the town at that height, as cadastre
blocks combine a low oblique flight with a high nadir one; its photos are in
``images/high`` and are adjusted in the same block, outside the rig.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from topolux.core.camera import pixel_to_normalized, project

CRS = "EPSG:32635"  # UTM 35N
ORIGIN = (660_000.0, 4_540_000.0)  # near Istanbul
GROUND = 50.0  # ellipsoidal height of the ground (m)
RS_CAMERA = ("DJI", "FC330", 0.033)  # make, model, readout (s) of the rolling shutter sample


@dataclass
class SampleSpec:
    nx: int = 5  # flight lines
    ny: int = 5  # images per line
    width: int = 1200
    height: int = 900
    flight_height: float = 60.0  # above ground (m)
    focal_px: float = 1400.0
    forward_overlap: float = 0.75
    side_overlap: float = 0.65
    seed: int = 0
    k1: float = -0.04  # radial distortion
    buildings: int = 6
    jpeg_quality: int = 92
    # consumer GNSS in the EXIF: a constant offset plus noise (metres)
    gnss_bias: tuple[float, float, float] = (1.2, -0.8, 2.5)
    gnss_noise_h: float = 0.8
    gnss_noise_v: float = 1.5
    # photos taken in flight by a rolling shutter camera (see the module docs)
    rolling_shutter: bool = False
    speed: float = 9.0  # flight speed along the lines (m/s)
    wind: float = 2.5  # drift across the lines (m/s)
    # five-camera oblique head (see the module docs): "" or a rigid preset such as "oblique-5x45"
    rig: str = ""
    high_nadir: float = 0.0  # with ``rig``: height of a second, nadir-only flight (m); 0 = none

    @property
    def gsd(self) -> float:
        return self.flight_height / self.focal_px


@dataclass
class Sample:
    root: Path
    names: list[str]
    centers: np.ndarray  # (N, 3) local coordinates
    gcps: dict[str, np.ndarray] = field(default_factory=dict)
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# procedural scene


def _hash(ix, iy, seed):
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def value_noise(x, y, wavelength: float, seed: int):
    """Smooth lattice noise in [0, 1]."""
    u, v = x / wavelength, y / wavelength
    ix, iy = np.floor(u), np.floor(v)
    fx, fy = u - ix, v - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = _hash(ix, iy, seed), _hash(ix + 1, iy, seed)
    c, d = _hash(ix, iy + 1, seed), _hash(ix + 1, iy + 1, seed)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(x, y, wavelengths, seed: int):
    out, amp, tot = 0.0, 1.0, 0.0
    for k, w in enumerate(wavelengths):
        out = out + amp * value_noise(x, y, w, seed + 17 * k)
        tot += amp
        amp *= 0.55
    return out / tot


class Scene:
    def __init__(self, extent: tuple[float, float, float, float], spec: SampleSpec):
        self.spec = spec
        self.xmin, self.ymin, self.xmax, self.ymax = extent
        rng = np.random.default_rng(spec.seed)
        cx, cy = (self.xmin + self.xmax) / 2, (self.ymin + self.ymax) / 2
        self.road_y = cy + rng.uniform(-5, 5)
        self.road_x = cx + rng.uniform(-10, 10)
        self.boxes = []  # (x0, y0, x1, y1, height, colour)
        tries = 0
        while len(self.boxes) < spec.buildings and tries < 500:
            tries += 1
            w, d = rng.uniform(6, 14, 2)
            x0 = rng.uniform(self.xmin + 8, self.xmax - 8 - w)
            y0 = rng.uniform(self.ymin + 8, self.ymax - 8 - d)
            box = (x0, y0, x0 + w, y0 + d)
            if abs((y0 + d / 2) - self.road_y) < d / 2 + 5 or abs((x0 + w / 2) - self.road_x) < w / 2 + 5:
                continue
            if any(not (box[2] + 3 < b[0] or b[2] + 3 < box[0] or box[3] + 3 < b[1] or b[3] + 3 < box[1])
                   for b in self.boxes):
                continue
            colour = np.array([[170, 70, 55], [150, 150, 155], [190, 120, 80], [110, 110, 120]][len(self.boxes) % 4])
            self.boxes.append((*box, rng.uniform(4, 12), colour))
        self.targets: dict[str, tuple[float, float]] = {}

    def ground(self, x, y):
        return GROUND + 3.0 * fbm(x, y, (60.0, 25.0), self.spec.seed + 1) + 0.01 * x

    def height(self, x, y):
        z = self.ground(x, y)
        for x0, y0, x1, y1, h, _ in self.boxes:
            inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
            # flat roofs at the ground height of the corner
            z = np.where(inside, self.ground(np.array(x0), np.array(y0)) + h, z)
        return z

    def colour(self, x, y, z):
        s = self.spec.seed
        n_low = fbm(x, y, (18.0, 7.0), s + 3)
        n_mid = fbm(x, y, (2.5, 1.1), s + 5)
        n_hi = fbm(x, y, (0.45, 0.2, 0.09), s + 7)
        grass = np.array([70, 120, 45])
        soil = np.array([140, 110, 75])
        t = np.clip((n_low - 0.35) * 3, 0, 1)[..., None]
        rgb = grass * (1 - t) + soil * t
        rgb = rgb * (0.75 + 0.5 * n_mid[..., None]) * (0.8 + 0.4 * n_hi[..., None])
        road = (np.abs(y - self.road_y) < 3.0) | (np.abs(x - self.road_x) < 3.0)
        asphalt = np.array([85, 85, 90]) * (0.85 + 0.3 * n_hi[..., None])
        rgb = np.where(road[..., None], asphalt, rgb)
        line = ((np.abs(y - self.road_y) < 0.08) & ((x // 3) % 2 == 0)) | (
            (np.abs(x - self.road_x) < 0.08) & ((y // 3) % 2 == 0))
        rgb = np.where(line[..., None], 235.0, rgb)
        g = self.ground(x, y)
        # walls: points well above the ground and below the roof; brick-like texture along the wall and up
        along = x + y
        n_wall = fbm(along, z, (0.5, 0.2), s + 11)
        bricks = 0.85 + 0.15 * (((along // 0.5) + (z // 0.25)) % 2)
        win = ((along % 3.0) > 1.6) & ((z % 3.0) > 1.2) & ((z % 3.0) < 2.4)
        for x0, y0, x1, y1, h, col in self.boxes:
            inside = (x >= x0 - 0.05) & (x < x1 + 0.05) & (y >= y0 - 0.05) & (y < y1 + 0.05)
            top = self.ground(np.array(x0), np.array(y0)) + h
            roof = inside & (z > top - 0.15)
            tile = col * (0.8 + 0.35 * n_hi[..., None]) * (0.9 + 0.1 * (((x - x0) // 0.6) % 2))[..., None]
            rgb = np.where(roof[..., None], tile, rgb)
            wall = inside & ~roof & (z > g + 0.2)
            face = col * 0.6 * (bricks * (0.75 + 0.5 * n_wall))[..., None]
            face = np.where(win[..., None], np.array([60.0, 75.0, 95.0]) * (0.8 + 0.4 * n_wall[..., None]), face)
            rgb = np.where(wall[..., None], face, rgb)
        for tx, ty in self.targets.values():  # 1 m checkerboard targets
            dx, dy = x - tx, y - ty
            on = (np.abs(dx) < 0.5) & (np.abs(dy) < 0.5)
            white = (dx >= 0) == (dy >= 0)
            rgb = np.where(on[..., None], np.where(white[..., None], 245.0, 15.0), rgb)
        return np.clip(rgb, 0, 255)


# ---------------------------------------------------------------------------
# rendering


class HeightGrid:
    def __init__(self, scene: Scene, res: float):
        self.res = res
        self.x0, self.y0 = scene.xmin - 20, scene.ymin - 20
        nx = int((scene.xmax + 20 - self.x0) / res) + 1
        ny = int((scene.ymax + 20 - self.y0) / res) + 1
        xs = self.x0 + np.arange(nx) * res
        ys = self.y0 + np.arange(ny) * res
        X, Y = np.meshgrid(xs, ys)
        self.z = scene.height(X, Y).astype(np.float32)
        self.zmax = float(self.z.max())
        self.zmin = float(self.z.min())

    def __call__(self, x, y):
        c = np.clip(((x - self.x0) / self.res + 0.5).astype(np.int64), 0, self.z.shape[1] - 1)
        r = np.clip(((y - self.y0) / self.res + 0.5).astype(np.int64), 0, self.z.shape[0] - 1)
        return self.z[r, c]


def look_down(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    x_cam = np.array([c, s, 0.0])
    z_cam = np.array([0.0, 0.0, -1.0])
    return np.stack([x_cam, np.cross(z_cam, x_cam), z_cam])


def render(scene: Scene, grid: HeightGrid, R, C, brown, w, h, step: float = 0.4, velocity=None,
           readout: float = 0.0):
    """Ray march against the height grid, then refine by bisection.

    With ``velocity`` (world, m/s) and ``readout`` (s), each row is seen from
    the camera centre at its readout time; ``C`` is the centre at mid-readout.
    """
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xn = pixel_to_normalized(np.stack([uu.ravel(), vv.ravel()], 1), brown)
    C = np.broadcast_to(np.asarray(C, float), (len(xn), 3))
    if velocity is not None and readout > 0:
        s = readout * (vv.ravel() / h - 0.5)
        C = C + s[:, None] * np.asarray(velocity, float)
    # world directions (rows of [x, y, 1] times R), d_z < 0. Written out rather than with @: the
    # images render in parallel threads, and OpenBLAS in numpy 2.2 for Python 3.10 on Windows
    # crashes when several threads multiply matrices at once.
    d = xn[:, :1] * R[0] + xn[:, 1:2] * R[1] + R[2]
    d /= -d[:, 2:3]  # unit drop in z per unit t
    t_lo = C[:, 2] - grid.zmax - 0.01
    t_hi = C[:, 2] - grid.zmin + 0.01
    active = np.arange(len(d))
    t = t_lo.copy()
    while len(active):
        ta = t[active]
        p = C[active] + ta[:, None] * d[active]
        below = p[:, 2] <= grid(p[:, 0], p[:, 1])
        hit = active[below]
        t_hi[hit] = ta[below]
        t_lo[hit] = ta[below] - step
        rest = active[~below]
        t[rest] += step
        active = rest[t[rest] < t_hi[rest]]
    for _ in range(8):
        tm = 0.5 * (t_lo + t_hi)
        p = C + tm[:, None] * d
        below = p[:, 2] <= grid(p[:, 0], p[:, 1])
        t_hi = np.where(below, tm, t_hi)
        t_lo = np.where(below, t_lo, tm)
    p = C + t_hi[:, None] * d
    rgb = scene.colour(p[:, 0], p[:, 1], p[:, 2])
    return rgb.reshape(h, w, 3).astype(np.uint8), p


# ---------------------------------------------------------------------------
# metadata


def _rational(v: float, den: int = 10000):
    from PIL.TiffImagePlugin import IFDRational

    f = Fraction(v).limit_denominator(den)
    return IFDRational(f.numerator, f.denominator)


def _dms(deg: float):
    deg = abs(deg)
    d = int(deg)
    m = int((deg - d) * 60)
    s = (deg - d - m / 60) * 3600
    return (_rational(d, 1), _rational(m, 1), _rational(s, 100000))


def exif_bytes(lat: float, lon: float, h: float, focal_px: float, index: int, seconds: float | None = None,
               camera: tuple[str, str] = ("Topolux", "Sample camera")) -> bytes:
    """EXIF of a sample photo; taken ``seconds`` (default ``index``) after 10:00 on the survey day."""
    secs = float(index if seconds is None else seconds)
    whole = int(secs)
    stamp = f"2026:06:01 {10 + whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}"
    exif = Image.Exif()
    exif[271], exif[272] = camera
    exif[306] = stamp
    focal_mm = 8.8
    exif[0x8769] = {
        37386: _rational(focal_mm),  # FocalLength
        41486: _rational(focal_px / focal_mm),  # FocalPlaneXResolution (pixels per mm)
        41487: _rational(focal_px / focal_mm),
        41488: 4,  # unit: mm
        36867: stamp,
        37521: f"{round((secs - whole) * 1000):03d}"[:3],  # SubSecTimeOriginal (ms)
    }
    exif[0x8825] = {
        1: "N" if lat >= 0 else "S", 2: _dms(lat), 3: "E" if lon >= 0 else "W", 4: _dms(lon),
        5: 0, 6: _rational(h, 1000),
    }
    return exif.tobytes()


def xmp_bytes(yaw_deg: float, relative_altitude: float, speed_enu=None, pitch_deg: float = -90.0) -> bytes:
    """DJI-style XMP with the gimbal angles of a photo (nadir by default) and, optionally, the flight speed
    (east, north, up)."""
    speed = ""
    if speed_enu is not None:  # DJI: X north, Y east, Z down
        ve, vn, vu = speed_enu
        speed = (f'drone-dji:FlightXSpeed="{vn:+.2f}" drone-dji:FlightYSpeed="{ve:+.2f}" '
                 f'drone-dji:FlightZSpeed="{-vu:+.2f}" ')
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" '
        f'drone-dji:GimbalYawDegree="{yaw_deg:+.2f}" drone-dji:GimbalPitchDegree="{pitch_deg:+.2f}" '
        f'drone-dji:GimbalRollDegree="+0.00" {speed}drone-dji:RelativeAltitude="{relative_altitude:+.2f}"/>'
        "</rdf:RDF></x:xmpmeta>"
    ).encode()


# ---------------------------------------------------------------------------


def make_sample(root, spec: SampleSpec | None = None, progress=None, threads: int = 0) -> Sample:
    """Write the sample survey into ``root``; see the module docs."""
    import os

    from topolux.georef.crs import transform

    spec = spec or SampleSpec()
    if spec.rig:
        return _make_rig_sample(Path(root), spec, progress, threads or os.cpu_count() or 1)
    threads = threads or os.cpu_count() or 1
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "truth").mkdir(exist_ok=True)
    fw = spec.width * spec.gsd
    fh = spec.height * spec.gsd
    # image x runs along the flight line, so the footprint is fh wide across it
    dx = fh * (1 - spec.side_overlap)
    dy = fw * (1 - spec.forward_overlap)
    xs = np.arange(spec.nx) * dx
    ys = np.arange(spec.ny) * dy
    extent = (xs[0] - fh / 2, ys[0] - fw / 2, xs[-1] + fh / 2, ys[-1] + fw / 2)
    scene = Scene(extent, spec)
    rng = np.random.default_rng(spec.seed + 99)
    # control targets near the corners of the flown block (inside it, so that
    # each one is seen from several strips) and two check points, off the buildings
    cx, cy = (xs[0] + xs[-1]) / 2, (ys[0] + ys[-1]) / 2
    hx, hy = (xs[-1] - xs[0]) / 2 - 0.25 * dx, (ys[-1] - ys[0]) / 2 - 0.25 * dy
    cand = {"G1": (cx - hx, cy - hy), "G2": (cx + hx, cy - hy), "G3": (cx - hx, cy + hy),
            "G4": (cx + hx, cy + hy), "C1": (cx + 0.3 * hx, cy - 0.2 * hy), "C2": (cx - 0.4 * hx, cy + 0.3 * hy)}
    for name, (x, y) in cand.items():
        for _ in range(50):
            if all(not (b[0] - 2 < x < b[2] + 2 and b[1] - 2 < y < b[3] + 2) for b in scene.boxes):
                break
            x, y = x + rng.uniform(-4, 4), y + rng.uniform(-4, 4)
        scene.targets[name] = (x, y)
    grid = HeightGrid(scene, min(0.1, spec.gsd))
    brown = np.array([spec.focal_px, spec.focal_px, spec.width / 2 + 3.2, spec.height / 2 - 2.1, spec.k1,
                      0.008, 0.0004, -0.0003, 0, 0, 0, 0])
    names, centers, poses, yaws, velocities, times = [], [], [], [], [], []
    k = 0
    clock = 0.0
    for i, x in enumerate(xs):
        line = ys if i % 2 == 0 else ys[::-1]  # serpentine flight
        yaw = np.pi / 2 if i % 2 == 0 else -np.pi / 2
        heading = 1.0 if i % 2 == 0 else -1.0
        for j, y in enumerate(line):
            k += 1
            # in flight: along the line plus a drift across it; times from the distance flown
            velocities.append(np.array([spec.wind, heading * spec.speed, 0.0]) + rng.normal(0, 0.3, 3) * [1, 1, 0.3])
            clock += (dy / spec.speed if j else 12.0) if k > 1 else 0.0
            times.append(clock)
            C = np.array([x + rng.normal(0, 0.3), y + rng.normal(0, 0.3),
                          GROUND + spec.flight_height + rng.normal(0, 0.3)])
            R = look_down(yaw + rng.normal(0, 0.02))
            tilt = rng.normal(0, 0.015, 2)  # small pitch and roll
            Rt = np.array([[1, 0, tilt[0]], [0, 1, tilt[1]], [-tilt[0], -tilt[1], 1]])
            u, _, vt = np.linalg.svd(Rt @ R)
            R = u @ vt
            names.append(f"DJI_{k:04d}.JPG")
            yaws.append(-np.degrees(yaw))  # DJI heading of the image top: clockwise from north
            centers.append(C)
            poses.append(R)
    gnss = np.array(spec.gnss_bias) + rng.normal(0, 1, (len(centers), 3)) * [
        spec.gnss_noise_h, spec.gnss_noise_h, spec.gnss_noise_v]
    true_utm = np.array([[ORIGIN[0] + c[0], ORIGIN[1] + c[1], c[2]] for c in centers])
    utm = true_utm + gnss
    llh = transform(utm, CRS, "EPSG:4979")
    obs = []

    rs = spec.rolling_shutter
    readout = RS_CAMERA[2] if rs else 0.0

    def shoot(n):
        img, _ = render(scene, grid, poses[n], centers[n], brown, spec.width, spec.height,
                        velocity=velocities[n] if rs else None, readout=readout)
        lat, lon, h = llh[n]
        exif = (exif_bytes(lat, lon, h, spec.focal_px, n, times[n], RS_CAMERA[:2]) if rs
                else exif_bytes(lat, lon, h, spec.focal_px, n))
        Image.fromarray(img).save(root / "images" / names[n], quality=spec.jpeg_quality, exif=exif,
                                  xmp=xmp_bytes(yaws[n], spec.flight_height, velocities[n] if rs else None))

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, min(threads, 8))) as ex:
        for done, _ in enumerate(ex.map(shoot, range(len(names))), 1):
            if progress:
                progress(done / len(names))
    from topolux.core import rolling_shutter as rsm

    for name, C, R, vel in zip(names, centers, poses, velocities):
        t = -R @ C
        for gname, (gx, gy) in scene.targets.items():
            gz = float(grid(np.array([gx]), np.array([gy]))[0])
            if rs:
                u, v, z = rsm.project(np.array([[gx, gy, gz]]), brown, R, t, np.r_[0, 0, 0, R @ vel], readout,
                                      spec.height, iterations=8)
                uv, depth = np.c_[u, v], z
            else:
                uv, depth = project(np.array([[gx, gy, gz]]), R, t, brown)
            u, v = uv[0]
            if depth[0] > 0 and 20 < u < spec.width - 20 and 20 < v < spec.height - 20:
                obs.append((gname, name, u, v))
    gcps = {}
    with open(root / "gcp.csv", "w") as fh_:
        fh_.write("name,x,y,z,role\n")
        for gname, (gx, gy) in scene.targets.items():
            gz = float(grid(np.array([gx]), np.array([gy]))[0])
            gcps[gname] = np.array([gx, gy, gz])
            role = "gcp" if gname.startswith("G") else "cp"
            fh_.write(f"{gname},{ORIGIN[0] + gx:.4f},{ORIGIN[1] + gy:.4f},{gz:.4f},{role}\n")
    with open(root / "gcp_obs.csv", "w") as fo:
        fo.write("point,image,u,v\n")
        for gname, name, u, v in obs:
            fo.write(f"{gname},{name},{u:.3f},{v:.3f}\n")
    # truth: camera centres and a DSM in the target CRS
    with open(root / "truth" / "cameras.csv", "w") as ft:
        ft.write("image,x,y,z\n")
        for name, (E, N, h) in zip(names, true_utm):
            ft.write(f"{name},{E:.4f},{N:.4f},{h:.4f}\n")
    tres = max(0.1, 2 * spec.gsd)
    tx = np.arange(extent[0], extent[2], tres) + tres / 2
    ty = np.arange(extent[3], extent[1], -tres) - tres / 2
    TX, TY = np.meshgrid(tx, ty)
    from topolux.raster.geotiff import GeoInfo, write_geotiff

    write_geotiff(root / "truth" / "dsm.tif", scene.height(TX, TY).astype(np.float32)[..., None],
                  GeoInfo(ORIGIN[0] + extent[0], ORIGIN[1] + extent[3], tres, CRS, -9999.0))
    _write_buildings(root, scene)
    info = {"images": len(names), "gsd_m": spec.gsd, "extent_local": extent, "crs": CRS,
            "origin": ORIGIN, "buildings": len(scene.boxes), "spec": spec.__dict__}
    (root / "truth" / "info.json").write_text(json.dumps(info, indent=2))
    (root / "topolux.toml").write_text(SAMPLE_TOML + (SAMPLE_TOML_RS if rs else ""))
    return Sample(root, names, np.array(centers), gcps, info)


def _write_buildings(root: Path, scene: Scene) -> None:
    """Roof and base corners of every building (absolute coordinates) for drawing tests."""
    out = []
    for i, (x0, y0, x1, y1, h, _) in enumerate(scene.boxes):
        g = float(scene.ground(np.array(x0), np.array(y0)))
        xy = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        out.append({"id": i + 1, "height_m": float(h),
                    "roof": [[ORIGIN[0] + x, ORIGIN[1] + y, g + h] for x, y in xy],
                    "base": [[ORIGIN[0] + x, ORIGIN[1] + y, float(scene.ground(np.array(x), np.array(y)))]
                             for x, y in xy]})
    (root / "truth" / "buildings.json").write_text(json.dumps(out, indent=1))


def _write_control(root: Path, scene: Scene, grid: HeightGrid, shots, brown, w, h):
    """gcp.csv and gcp_obs.csv from the targets and the photos (name, R, C)."""
    gcps, obs = {}, []
    for name, R, C in shots:
        t = -R @ C
        for gname, (gx, gy) in scene.targets.items():
            gz = float(grid(np.array([gx]), np.array([gy]))[0])
            uv, depth = project(np.array([[gx, gy, gz]]), R, t, brown)
            u, v = uv[0]
            if depth[0] > 0 and 20 < u < w - 20 and 20 < v < h - 20 and _visible(grid, C, np.array([gx, gy, gz])):
                obs.append((gname, name, u, v))
    with open(root / "gcp.csv", "w") as fh_:
        fh_.write("name,x,y,z,role\n")
        for gname, (gx, gy) in scene.targets.items():
            gz = float(grid(np.array([gx]), np.array([gy]))[0])
            gcps[gname] = np.array([gx, gy, gz])
            role = "gcp" if gname.startswith("G") else "cp"
            fh_.write(f"{gname},{ORIGIN[0] + gx:.4f},{ORIGIN[1] + gy:.4f},{gz:.4f},{role}\n")
    with open(root / "gcp_obs.csv", "w") as fo:
        fo.write("point,image,u,v\n")
        for gname, name, u, v in obs:
            fo.write(f"{gname},{name},{u:.3f},{v:.3f}\n")
    return gcps


def _visible(grid: HeightGrid, C: np.ndarray, X: np.ndarray) -> bool:
    """Whether nothing in the height grid stands between the camera centre and a ground point."""
    dist = float(np.linalg.norm(X - C))
    n = max(2, int(dist / (0.5 * grid.res)))
    s = np.linspace(0.0, 1.0, n)[1:-1]
    s = s[s < 1.0 - 1.0 / dist]  # the last metre is the target's own surroundings
    p = C + s[:, None] * (X - C)
    return bool(np.all(p[:, 2] > grid(p[:, 0], p[:, 1]) + 0.05))


def _place_targets(scene: Scene, rng, xs, ys, dx, dy):
    cx, cy = (xs[0] + xs[-1]) / 2, (ys[0] + ys[-1]) / 2
    hx, hy = (xs[-1] - xs[0]) / 2 - 0.25 * dx, (ys[-1] - ys[0]) / 2 - 0.25 * dy
    cand = {"G1": (cx - hx, cy - hy), "G2": (cx + hx, cy - hy), "G3": (cx - hx, cy + hy),
            "G4": (cx + hx, cy + hy), "C1": (cx + 0.3 * hx, cy - 0.2 * hy), "C2": (cx - 0.4 * hx, cy + 0.3 * hy)}
    for name, (x, y) in cand.items():
        for _ in range(50):
            if all(not (b[0] - 2 < x < b[2] + 2 and b[1] - 2 < y < b[3] + 2) for b in scene.boxes):
                break
            x, y = x + rng.uniform(-4, 4), y + rng.uniform(-4, 4)
        scene.targets[name] = (x, y)


def _flight_lines(lo: float, hi: float, step: float) -> np.ndarray:
    """Evenly spaced lines from ``lo`` to ``hi`` at most ``step`` apart (at least two)."""
    n = max(2, int(np.ceil((hi - lo) / step)) + 1)
    return np.linspace(lo, hi, n)


def _make_rig_sample(root: Path, spec: SampleSpec, progress, threads: int) -> Sample:
    """Five-camera oblique head over a small town (see the module docs)."""
    from concurrent.futures import ThreadPoolExecutor

    from topolux.core import rig as corerig
    from topolux.georef.crs import transform

    preset = corerig.PRESETS.get(spec.rig)
    if preset is None or not preset.rigid:
        raise ValueError(f"the rig sample needs a rigid preset, e.g. oblique-5x45; got {spec.rig!r}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "truth").mkdir(exist_ok=True)
    # one camera body per sensor; the nadir camera's footprint sets the flight pattern
    fw, fh = spec.width * spec.gsd, spec.height * spec.gsd
    dx = fh * (1 - spec.side_overlap)
    dy = fw * (1 - spec.forward_overlap)
    xs = np.arange(spec.nx) * dx
    ys = np.arange(spec.ny) * dy
    half_fov = np.arctan(0.5 * max(spec.width, spec.height) / spec.focal_px)
    tilt = max(abs(v) for _, *a in preset.sensors for v in a[:2])
    reach = spec.flight_height * np.tan(min(np.radians(tilt) + half_fov, np.radians(70.0)))
    pad = max(fw, fh) / 2
    extent = (xs[0] - pad, ys[0] - pad, xs[-1] + pad, ys[-1] + pad)
    scene = Scene(extent, replace(spec, buildings=0))
    # a small town around the flown area, where the tilted cameras look
    rng = np.random.default_rng(spec.seed + 7)
    town = (extent[0] - 0.5 * reach, extent[1] - 0.5 * reach, extent[2] + 0.5 * reach, extent[3] + 0.5 * reach)
    tries = 0
    while len(scene.boxes) < spec.buildings and tries < 5000:
        tries += 1
        w, d = rng.uniform(7, 13, 2)
        x0 = rng.uniform(town[0], town[2] - w)
        y0 = rng.uniform(town[1], town[3] - d)
        box = (x0, y0, x0 + w, y0 + d)
        if abs((y0 + d / 2) - scene.road_y) < d / 2 + 5 or abs((x0 + w / 2) - scene.road_x) < w / 2 + 5:
            continue
        if any(not (box[2] + 5 < b[0] or b[2] + 5 < box[0] or box[3] + 5 < b[1] or b[3] + 5 < box[1])
               for b in scene.boxes):
            continue
        colour = np.array([[170, 70, 55], [150, 150, 155], [190, 120, 80], [110, 110, 120]][len(scene.boxes) % 4])
        scene.boxes.append((*box, rng.uniform(6, 15), colour))
    # control targets stay clear of the houses' shadow side: they are placed after the town
    # the oblique cameras see the ground well outside the flown area
    scene.xmin, scene.ymin = extent[0] - reach, extent[1] - reach
    scene.xmax, scene.ymax = extent[2] + reach, extent[3] + reach
    _place_targets(scene, rng, xs, ys, dx, dy)
    grid = HeightGrid(scene, 0.12)
    brown = np.array([spec.focal_px, spec.focal_px, spec.width / 2 + 3.2, spec.height / 2 - 2.1, spec.k1,
                      0.008, 0.0004, -0.0003, 0, 0, 0, 0])
    # rig constants, with a small mounting error on each camera
    sensors = []
    for name, o, p, k in preset.sensors:
        err = rng.normal(0, 0.4, 3) if name != preset.reference else np.zeros(3)
        off = np.zeros(3) if name == preset.reference else rng.normal(0, 0.06, 3)
        Rs, ts = corerig.sensor_constants((o + err[0], p + err[1], k + err[2]), off)
        sensors.append((name, Rs, ts, [o + err[0], p + err[1], k + err[2]], off))
    frames, shots, names, centers = [], [], [], []
    k = 0
    for i, x in enumerate(xs):
        line = ys if i % 2 == 0 else ys[::-1]
        yaw = np.pi / 2 if i % 2 == 0 else -np.pi / 2
        for y in line:
            k += 1
            C = np.array([x + rng.normal(0, 0.3), y + rng.normal(0, 0.3),
                          GROUND + spec.flight_height + rng.normal(0, 0.3)])
            R = look_down(yaw + rng.normal(0, 0.02))
            t = rng.normal(0, 0.015, 2)
            u, _, vt = np.linalg.svd(np.array([[1, 0, t[0]], [0, 1, t[1]], [-t[0], -t[1], 1]]) @ R)
            Rf = u @ vt
            frames.append((k, C, Rf, -np.degrees(yaw)))
            for name, Rs, ts, *_ in sensors:
                Ri = Rs @ Rf
                Ci = -Ri.T @ (Rs @ (-Rf @ C) + ts)
                nm = f"{name}/IMG_{k:04d}.JPG"
                shots.append((nm, Ri, Ci))
                names.append(nm)
                centers.append(Ci)
    n_rig = len(shots)
    if spec.high_nadir > 0:
        # second flight: one nadir camera high above the flown area, 60 % forward and 50 % side overlap
        hfw, hfh = fw * spec.high_nadir / spec.flight_height, fh * spec.high_nadir / spec.flight_height
        hx = _flight_lines(extent[0], extent[2], hfh * 0.5)
        hy = _flight_lines(extent[1], extent[3], hfw * 0.4)
        for i, x in enumerate(hx):
            line = hy if i % 2 == 0 else hy[::-1]
            yaw = np.pi / 2 if i % 2 == 0 else -np.pi / 2
            for y in line:
                k += 1
                C = np.array([x + rng.normal(0, 0.3), y + rng.normal(0, 0.3),
                              GROUND + spec.high_nadir + rng.normal(0, 0.3)])
                R = look_down(yaw + rng.normal(0, 0.02))
                frames.append((k, C, R, -np.degrees(yaw)))
                nm = f"high/IMG_{k:04d}.JPG"
                shots.append((nm, R, C))
                names.append(nm)
                centers.append(C)
        (root / "images" / "high").mkdir(parents=True, exist_ok=True)
    for name, *_ in sensors:
        (root / "images" / name).mkdir(parents=True, exist_ok=True)
    gnss = np.array(spec.gnss_bias) + rng.normal(0, 1, (len(frames), 3)) * [
        spec.gnss_noise_h, spec.gnss_noise_h, spec.gnss_noise_v]
    llh = transform(np.array([[ORIGIN[0] + C[0], ORIGIN[1] + C[1], C[2]] for _, C, _, _ in frames]) + gnss,
                    CRS, "EPSG:4979")
    n_frames_rig = n_rig // len(sensors)

    def shoot(n):
        nm, R, C = shots[n]
        f = n // len(sensors) if n < n_rig else n_frames_rig + (n - n_rig)
        height = spec.flight_height if n < n_rig else spec.high_nadir
        img, _ = render(scene, grid, R, C, brown, spec.width, spec.height, step=0.3)
        lat, lon, h = llh[f]
        exif = exif_bytes(lat, lon, h, spec.focal_px, f, float(f * 2.0), ("Topolux", "Oblique head"))
        view = R[2]  # viewing direction in the world (east, north, up)
        pitch = float(np.degrees(np.arcsin(np.clip(view[2], -1, 1))))
        # gimbal heading: of the view for the tilted cameras, of the image top for the nadir camera
        yaw = float(np.degrees(np.arctan2(view[0], view[1]))) if pitch > -80 else frames[f][3]
        Image.fromarray(img).save(root / "images" / nm, quality=spec.jpeg_quality, exif=exif,
                                  xmp=xmp_bytes(yaw, height, None, pitch))

    with ThreadPoolExecutor(max_workers=max(1, min(threads, 8))) as ex:
        for done, _ in enumerate(ex.map(shoot, range(len(shots))), 1):
            if progress:
                progress(done / len(shots))
    gcps = _write_control(root, scene, grid, shots, brown, spec.width, spec.height)
    with open(root / "truth" / "cameras.csv", "w") as ft:
        ft.write("image,x,y,z\n")
        for nm, _, C in shots:
            ft.write(f"{nm},{ORIGIN[0] + C[0]:.4f},{ORIGIN[1] + C[1]:.4f},{C[2]:.4f}\n")
    rig = {"preset": spec.rig, "reference": preset.reference,
           "sensors": [{"name": n, "rotation_deg": [float(v) for v in opk], "offset_m": [float(v) for v in off]}
                       for n, _, _, opk, off in sensors]}
    (root / "truth" / "rig.json").write_text(json.dumps(rig, indent=2))
    tres = max(0.1, 2 * spec.gsd)
    tx = np.arange(extent[0], extent[2], tres) + tres / 2
    ty = np.arange(extent[3], extent[1], -tres) - tres / 2
    TX, TY = np.meshgrid(tx, ty)
    from topolux.raster.geotiff import GeoInfo, write_geotiff

    write_geotiff(root / "truth" / "dsm.tif", scene.height(TX, TY).astype(np.float32)[..., None],
                  GeoInfo(ORIGIN[0] + extent[0], ORIGIN[1] + extent[3], tres, CRS, -9999.0))
    _write_buildings(root, scene)
    info = {"images": len(names), "frames": n_frames_rig, "cameras": len(sensors), "gsd_m": spec.gsd,
            "high_nadir_images": len(shots) - n_rig,
            "extent_local": extent, "crs": CRS, "origin": ORIGIN, "buildings": len(scene.boxes),
            "spec": spec.__dict__}
    (root / "truth" / "info.json").write_text(json.dumps(info, indent=2))
    (root / "topolux.toml").write_text(SAMPLE_TOML + SAMPLE_TOML_RIG.format(preset=spec.rig))
    return Sample(root, names, np.array(centers), gcps, info)


SAMPLE_TOML = """# Topolux sample survey (made with `topolux sample`)
[project]
name = "sample"
images = "images"
workdir = "topolux_out"

[crs]
target = "EPSG:32635"

[positions]
source = "exif"
sigma_h = 2.0
sigma_v = 3.0

[control]
file = "gcp.csv"
observations = "gcp_obs.csv"
crs = "EPSG:32635"
"""

SAMPLE_TOML_RIG = """
[rig]
# five cameras fixed to each other, one folder per camera, the same file name per moment;
# mode = "off" processes every photo on its own to compare
mode = "on"
preset = "{preset}"

[dense]
backend = "auto"
"""

SAMPLE_TOML_RS = """
[adjust]
# the photos were taken in flight by a DJI FC330 (rolling shutter, 33 ms readout in
# the camera table); "auto" corrects it, false shows the result without the correction
rolling_shutter = "auto"
"""
