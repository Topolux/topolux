"""Synthetic aerial survey used by the tests.

A textured terrain in UTM 35N, a grid of nadir cameras with lens
distortion, rendered images, a positions file and control points. A fake
SfM engine returns the true reconstruction in a random similarity frame, so
the rest of the pipeline can be checked against ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from topolux.core.camera import project
from topolux.core.model import Camera, ImageRecord, ImageSet, Observations, Pose, Reconstruction
from topolux.sfm.base import SfmResult

E0, N0, H0 = 660_000.0, 4_540_000.0, 50.0  # UTM 35N near Istanbul, ground at about 50 m
CRS = "EPSG:32635"
W, H = 320, 240
BROWN = np.array([260.0, 260.0, 160.2, 119.7, -0.05, 0.01, 0.0005, -0.0003, 0, 0, 0, 0])


def terrain(x, y):
    """Ground height (m) at local coordinates."""
    return H0 + 2.0 * np.sin(x / 15.0) + 1.5 * np.cos(y / 11.0) + 0.02 * x


def texture(x, y):
    """RGB colour of the ground at local coordinates."""
    r = 128 + 100 * np.sin(x / 1.7) * np.cos(y / 2.3)
    g = 128 + 100 * np.sin((x + y) / 3.1)
    b = 128 + 90 * np.cos(x / 4.3 - y / 1.9)
    return np.clip(np.stack([r, g, b], -1), 0, 255)


def look_down(yaw: float) -> np.ndarray:
    """World-to-camera rotation of a nadir camera; image x points along ``yaw`` from east."""
    c, s = np.cos(yaw), np.sin(yaw)
    x_cam = np.array([c, s, 0.0])
    z_cam = np.array([0.0, 0.0, -1.0])
    y_cam = np.cross(z_cam, x_cam)
    return np.stack([x_cam, y_cam, z_cam])


def ground_points(R, C, w=W, h=H, brown=BROWN, shift=(0.0, 0.0)):
    """Terrain point seen by each pixel; ``shift`` (dy, dx) moves the image content by that many pixels."""
    from topolux.core.camera import pixel_to_normalized

    uu, vv = np.meshgrid(np.arange(w) + 0.5 - shift[1], np.arange(h) + 0.5 - shift[0])
    xn = pixel_to_normalized(np.stack([uu.ravel(), vv.ravel()], 1), brown)
    rays = np.concatenate([xn, np.ones((len(xn), 1))], 1) @ R
    lam = (H0 - C[2]) / rays[:, 2]
    for _ in range(6):  # intersect with the terrain by fixed-point iteration
        p = C + lam[:, None] * rays
        lam = (terrain(p[:, 0], p[:, 1]) - C[2]) / rays[:, 2]
    return C + lam[:, None] * rays


def render(R, C, w=W, h=H, brown=BROWN):
    p = ground_points(R, C, w, h, brown)
    return texture(p[:, 0], p[:, 1]).reshape(h, w, 3).astype(np.uint8)


MS_BANDS = {"Green": 2, "Red": 3, "NIR": 4, "RedEdge": 5}  # MicaSense-style file suffixes
MS_SHIFT = {"Green": (0.0, 0.0), "Red": (1.0, -2.0), "NIR": (-2.5, 3.0), "RedEdge": (2.0, 1.5)}  # px (dy, dx)


def reflectance(band, x, y):
    """True surface reflectance of a band at local coordinates: vegetation patches and bare soil."""
    veg = 0.5 + 0.5 * np.sin(x / 3.1) * np.cos(y / 2.7)  # 0 = soil, 1 = dense vegetation
    soil = {"Green": 0.12, "Red": 0.16, "RedEdge": 0.22, "NIR": 0.28}[band]
    plant = {"Green": 0.10, "Red": 0.04, "RedEdge": 0.25, "NIR": 0.55}[band]
    shade = 1.0 + 0.3 * _noise(x, y)  # fine, non-periodic texture seen in every band
    return (soil + (plant - soil) * veg) * shade


_NOISE = np.random.default_rng(11).uniform(-1, 1, (400, 400))


def _noise(x, y, cell=0.25, x0=-30.0, y0=-30.0):
    """Smooth random field in [-1, 1] at local coordinates (bilinear value noise)."""
    gx = np.clip((np.asarray(x) - x0) / cell, 0, _NOISE.shape[1] - 1.001)
    gy = np.clip((np.asarray(y) - y0) / cell, 0, _NOISE.shape[0] - 1.001)
    i, j = gy.astype(int), gx.astype(int)
    fy, fx = gy - i, gx - j
    n = _NOISE
    return (n[i, j] * (1 - fy) * (1 - fx) + n[i, j + 1] * (1 - fy) * fx + n[i + 1, j] * fy * (1 - fx)
            + n[i + 1, j + 1] * fy * fx)


def make_ms_scene(root: Path, nx: int = 3, ny: int = 3, spacing: float = 14.0, height: float = 40.0,
                  irradiance: float = 1.25) -> Scene:
    """Multispectral survey: 16-bit band images with XMP band names, offset between bands.

    Digital numbers follow the calibration model with gain 1 and exposure 1 s:
    DN = reflectance * irradiance / pi * 2**16.
    """
    from topolux.georef.crs import transform

    root = Path(root)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    names, poses, rows = [], [], []
    k = 0
    for j in range(ny):
        for i in range(nx):
            k += 1
            C = np.array([i * spacing, j * spacing, H0 + height + 0.3 * k])
            R = look_down(0.05 * k)
            for band, idx in MS_BANDS.items():
                p = ground_points(R, C, shift=MS_SHIFT[band])
                dn = reflectance(band, p[:, 0], p[:, 1]) * irradiance / np.pi * 65536
                xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/'
                       '22-rdf-syntax-ns#"><rdf:Description xmlns:Camera="http://pix4d.com/camera/1.0/" '
                       f'Camera:BandName="{band}" Camera:Irradiance="{irradiance}"/></rdf:RDF></x:xmpmeta>')
                img = np.clip(dn, 0, 65534).reshape(H, W).astype(np.uint16)
                Image.fromarray(img).save(img_dir / f"IMG_{k:04d}_{idx}.tif", tiffinfo={700: xmp.encode()})
            names.append(f"IMG_{k:04d}_2.tif")
            poses.append(Pose(R, -R @ C))
            rows.append((names[-1], C))
    utm = np.array([[E0 + C[0], N0 + C[1], C[2]] for _, C in rows])
    llh = transform(utm, CRS, "EPSG:4979")
    with open(root / "positions.csv", "w") as fh:
        fh.write("image,lat,lon,h,std_e,std_n,std_u\n")
        for (name, _), (lat, lon, h) in zip(rows, llh):
            fh.write(f"{name},{lat:.10f},{lon:.10f},{h:.4f},0.02,0.02,0.03\n")
    return Scene(root, names, poses)


def surface_temperature(x, y):
    """True surface temperature (deg C): warm soil, cooler vegetation and fine texture."""
    veg = 0.5 + 0.5 * np.sin(x / 3.1) * np.cos(y / 2.7)
    return 34.0 - 12.0 * veg + 3.0 * _noise(x, y)


def write_flir_jpeg(path: Path, raw: np.ndarray, params, model: str = "Test R") -> None:
    """Write a FLIR-style radiometric JPEG: a palette image and the FFF record of raw values."""
    import io
    import struct

    h, w = raw.shape
    png = io.BytesIO()
    Image.fromarray(raw.astype(np.uint16).byteswap()).save(png, format="PNG")
    raw_rec = struct.pack("<HHH", 2, w, h) + bytes(26) + png.getvalue()
    cam = bytearray(0x320)
    struct.pack_into("<H", cam, 0, 2)
    for off, val in ((0x20, params.emissivity), (0x24, params.distance), (0x28, params.reflected_c + 273.15),
                     (0x2C, params.atmosphere_c + 273.15), (0x30, params.window_c + 273.15),
                     (0x34, params.window_transmission), (0x3C, params.humidity), (0x58, params.R1),
                     (0x5C, params.B), (0x60, params.F), (0x70, params.alpha1), (0x74, params.alpha2),
                     (0x78, params.beta1), (0x7C, params.beta2), (0x80, params.X), (0x30C, params.R2)):
        struct.pack_into("<f", cam, off, val)
    struct.pack_into("<i", cam, 0x308, int(params.O))
    cam[0xD4:0xD4 + len(model)] = model.encode()
    recs = [(1, bytes(raw_rec)), (0x20, bytes(cam))]
    off = 64 + 32 * len(recs)
    head = b"FFF\x00" + b"topolux test".ljust(16, b"\x00") + struct.pack(">III", 100, 64, len(recs)) + bytes(32)
    dirs, body = b"", b""
    for t, r in recs:
        dirs += struct.pack(">HHIIII", t, 0, 100, 1, off + len(body), len(r)) + bytes(12)
        body += r
    fff = head + dirs + body
    chunks = [fff[i:i + 60000] for i in range(0, len(fff), 60000)]
    app1 = b"".join(b"\xff\xe1" + struct.pack(">H", len(c) + 10) + b"FLIR\x00\x01" + bytes([k, len(chunks) - 1])
                    + c for k, c in enumerate(chunks))
    v = raw.astype(np.float64)
    vis = ((v - v.min()) / max(np.ptp(v), 1) * 255).astype(np.uint8)  # per-image palette stretch, as cameras do
    jpg = io.BytesIO()
    Image.fromarray(vis).save(jpg, format="JPEG", quality=90)
    data = jpg.getvalue()
    Path(path).write_bytes(data[:2] + app1 + data[2:])


THERMAL_PARAMS = dict(emissivity=0.95, distance=40.0, reflected_c=18.0, atmosphere_c=22.0, humidity=0.6)


def make_thermal_scene(root: Path, nx: int = 3, ny: int = 3, spacing: float = 14.0, height: float = 40.0) -> Scene:
    """Thermal survey: FLIR-style radiometric JPEGs of :func:`surface_temperature`."""
    from topolux.georef.crs import transform
    from topolux.thermal.flir import FlirParams, celsius_to_raw

    root = Path(root)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    params = FlirParams(**THERMAL_PARAMS)
    names, poses, rows = [], [], []
    k = 0
    for j in range(ny):
        for i in range(nx):
            k += 1
            C = np.array([i * spacing, j * spacing, H0 + height + 0.3 * k])
            R = look_down(0.05 * k)
            p = ground_points(R, C)
            raw = celsius_to_raw(surface_temperature(p[:, 0], p[:, 1]), params).reshape(H, W)
            name = f"IR_{k:04d}.jpg"
            write_flir_jpeg(img_dir / name, np.round(raw), params)
            names.append(name)
            poses.append(Pose(R, -R @ C))
            rows.append((name, C))
    utm = np.array([[E0 + C[0], N0 + C[1], C[2]] for _, C in rows])
    llh = transform(utm, CRS, "EPSG:4979")
    with open(root / "positions.csv", "w") as fh:
        fh.write("image,lat,lon,h,std_e,std_n,std_u\n")
        for (name, _), (lat, lon, h) in zip(rows, llh):
            fh.write(f"{name},{lat:.10f},{lon:.10f},{h:.4f},0.02,0.02,0.03\n")
    return Scene(root, names, poses)


@dataclass
class Scene:
    root: Path
    names: list[str]
    poses: list[Pose]
    gcp: dict[str, np.ndarray] = field(default_factory=dict)
    cp: dict[str, np.ndarray] = field(default_factory=dict)


def make_scene(root: Path, nx: int = 3, ny: int = 3, spacing: float = 14.0, height: float = 40.0) -> Scene:
    root = Path(root)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    names, poses, rows = [], [], []
    from topolux.georef.crs import transform

    k = 0
    for j in range(ny):
        for i in range(nx):
            k += 1
            C = np.array([i * spacing, j * spacing, H0 + height + 0.3 * k])
            R = look_down(0.05 * k)
            pose = Pose(R, -R @ C)
            name = f"IMG_{k:04d}.JPG"
            Image.fromarray(render(R, C)).save(img_dir / name, quality=95)
            names.append(name)
            poses.append(pose)
            rows.append((name, C))
    utm = np.array([[E0 + C[0], N0 + C[1], C[2]] for _, C in rows])
    llh = transform(utm, CRS, "EPSG:4979")
    with open(root / "positions.csv", "w") as fh:
        fh.write("image,lat,lon,h,std_e,std_n,std_u\n")
        for (name, _), (lat, lon, h) in zip(rows, llh):
            fh.write(f"{name},{lat:.10f},{lon:.10f},{h:.4f},0.02,0.02,0.03\n")
    scene = Scene(root, names, poses)
    ctrl = {"G1": (3.0, 4.0), "G2": (25.0, 3.0), "G3": (4.0, 24.0), "G4": (24.0, 25.0), "C1": (14.0, 14.0),
            "C2": (8.0, 20.0)}
    with open(root / "gcp.csv", "w") as fh, open(root / "gcp_obs.csv", "w") as fo:
        fh.write("name,x,y,z,role\n")
        fo.write("point,image,u,v\n")
        for n, (x, y) in ctrl.items():
            z = float(terrain(np.array(x), np.array(y)))
            role = "gcp" if n.startswith("G") else "cp"
            (scene.gcp if role == "gcp" else scene.cp)[n] = np.array([x, y, z])
            fh.write(f"{n},{E0 + x:.4f},{N0 + y:.4f},{z:.4f},{role}\n")
            for name, pose in zip(names, poses):
                uv, depth = project(np.array([[x, y, z]]), pose.R, pose.t, BROWN)
                if depth[0] > 0 and 5 < uv[0, 0] < W - 5 and 5 < uv[0, 1] < H - 5:
                    fo.write(f"{n},{name},{uv[0, 0]:.4f},{uv[0, 1]:.4f}\n")
    return scene


class FakeSfm:
    """Returns the true scene in an arbitrary frame (scale, rotation, shift)."""

    name = "fake"
    scene: Scene | None = None
    # perturb=True mimics a real SfM result: noisy keypoints, a biased focal
    # length without distortion terms and slightly wrong poses and points
    perturb: bool = False

    def run(self, images: ImageSet, image_dir, workdir, cfg, threads) -> SfmResult:
        sc = self.scene
        rng = np.random.default_rng(1)
        gx, gy = np.meshgrid(np.linspace(-6, 34, 90), np.linspace(-6, 34, 90))
        pts = np.stack([gx.ravel(), gy.ravel(), terrain(gx.ravel(), gy.ravel())], 1)
        pts[:, :2] += rng.normal(0, 0.05, (len(pts), 2))
        pts[:, 2] = terrain(pts[:, 0], pts[:, 1])
        cols = texture(pts[:, 0], pts[:, 1]).astype(np.uint8)
        by_name = images.by_name()
        cam = Camera(1, "OPENCV", W, H, BROWN[:8], "fake camera")
        recon = Reconstruction(cameras={1: cam})
        pids = np.arange(len(pts), dtype=np.int64) + 1
        for name, pose in zip(sc.names, sc.poses):
            rec = by_name.get(name)
            if rec is None:  # a submodel holds part of the images
                continue
            rec.camera_id = 1
            recon.images[rec.id] = rec
            recon.poses[rec.id] = pose
            uv, z = project(pts, pose.R, pose.t, BROWN)
            ok = (z > 0) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
            recon.observations[rec.id] = Observations(uv[ok], pids[ok])
        if len(recon.images) < len(sc.names):  # keep the points that at least two of the images see
            seen = np.bincount(np.concatenate([o.point_ids for o in recon.observations.values()]),
                               minlength=len(pts) + 1)[1:] >= 2
            keep = pids[seen]
            for o in recon.observations.values():
                m = np.isin(o.point_ids, keep)
                o.xy, o.point_ids = o.xy[m], o.point_ids[m]
            pts, cols, pids = pts[seen], cols[seen], keep
        recon.point_ids, recon.points, recon.colors, recon.errors = pids, pts, cols, np.zeros(len(pts))
        if self.perturb:
            prng = np.random.default_rng(7)
            for o in recon.observations.values():
                o.xy = o.xy + prng.normal(0, 0.3, o.xy.shape)
            p = BROWN[:8].copy()
            p[:2] *= 1.015
            p[4:] = 0.0
            recon.cameras[1] = Camera(1, "OPENCV", W, H, p, "fake camera")
            for iid, pose in list(recon.poses.items()):
                w = prng.normal(0, 0.003, 3)
                th = np.linalg.norm(w)
                K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / th
                dR = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
                R = dR @ pose.R
                C = pose.center + prng.normal(0, 0.05, 3)
                recon.poses[iid] = Pose(R, -R @ C)
            recon.points = pts + prng.normal(0, 0.05, pts.shape)
        # move into a random SfM frame
        a = 0.7
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        recon = recon.transform(0.13, Rz, np.array([5.0, -3.0, 2.0]), recon.frame)
        return SfmResult(recon, {"fake": True})


# ---------------------------------------------------------------------------
# rolling shutter block (geometry only, no images)

RS_W, RS_H = 2000, 1500
RS_PARAMS = np.array([2000.0, 2000.0, 1000.0, 750.0, -0.05, 0.01, 0.001, -0.0005])  # OPENCV


def rolling_shutter_block(readout: float = 0.033, speed: float = 10.0, wind: float = 3.0, turn_rate: float = 0.02,
                          seed: int = 0, noise_px: float = 0.3, model: str = "FC330", n_points: int = 1500,
                          hover: bool = False, speed_in_photo: bool = False):
    """Nadir block flown at about ``speed`` m/s by a camera that reads its rows out in ``readout`` s.

    Four lines of eight photos taken 2 s apart, 100 m above the ground, the
    image top towards the flight direction. A tail wind on every second line
    makes the ground speed ``speed`` + or - ``wind``, and the camera turns
    by about ``turn_rate`` rad/s while it reads out. The photos have RTK
    positions (the centre of the readout). Image measurements, also of the
    control points, follow the rolling shutter model. The model starts from
    the truth moved a little, as SfM would deliver it. Returns
    (reconstruction, control set, true points) in UTM 35N.

    ``hover`` stops the drone for each photo (no motion during the readout,
    the flight velocity in the photo metadata 0); ``speed_in_photo`` writes
    the true flight velocity into the metadata like DJI's XMP.
    """
    from topolux.core import rolling_shutter as rs
    from topolux.core.model import ControlObservation, ControlPoint, ControlSet, Frame, PositionPrior
    from topolux.georef.crs import transform

    rng = np.random.default_rng(seed)
    cam = Camera(1, "OPENCV", RS_W, RS_H, RS_PARAMS.copy(), label=model)
    brown = cam.brown
    R, C, motion, times = [], [], [], []
    for j in range(4):
        d = 1.0 if j % 2 == 0 else -1.0
        v = speed + d * wind
        for i in range(8):
            c = np.array([70.0 + d * (i - 3.5) * 2.0 * v, j * 30.0, H0 + 100.0])
            r = look_down(-np.pi / 2 if d > 0 else np.pi / 2)  # image top towards the flight direction
            u, _, vt = np.linalg.svd(np.eye(3) + _skew(rng.normal(0, 0.01, 3)))
            r = (u @ vt) @ r
            R.append(r)
            C.append(c)
            vel = np.zeros(3) if hover else np.array([d * v, 0.0, 0.0])
            motion.append(np.r_[np.zeros(3) if hover else rng.normal(0, turn_rate, 3), r @ vel])
            times.append(1000.0 + 30.0 * j + 2.0 * i)
    R, C, motion = np.array(R), np.array(C), np.array(motion)
    X = np.c_[rng.uniform(-30, 170, n_points), rng.uniform(-30, 120, n_points), np.zeros(n_points)]
    X[:, 2] = terrain(X[:, 0], X[:, 1])
    gcp = {"G1": (5.0, 5.0), "G2": (135.0, 5.0), "G3": (5.0, 85.0), "G4": (135.0, 85.0),
           "C1": (70.0, 45.0), "C2": (40.0, 70.0), "C3": (105.0, 20.0)}
    G = np.array([[x, y, terrain(x, y)] for x, y in gcp.values()])

    def measure(P, n):
        u, v, z = rs.project(P, brown, R[n], -R[n] @ C[n], motion[n], readout, RS_H, iterations=8)
        ok = (z > 0) & (u > 10) & (u < RS_W - 10) & (v > 10) & (v < RS_H - 10)
        return np.c_[u, v] + rng.normal(0, noise_px, (len(P), 2)), ok

    offset = (E0, N0, 0.0)
    frame = Frame(CRS, offset)
    llh = transform(C + np.array(offset), CRS, "EPSG:4979")
    recon = Reconstruction(cameras={1: cam}, frame=frame)
    recon.point_ids = np.arange(n_points, dtype=np.int64)
    recon.points = X + rng.normal(0, 0.2, X.shape)
    recon.colors = np.zeros((n_points, 3), np.uint8)
    recon.errors = np.zeros(n_points)
    obs = []
    for n in range(len(R)):
        iid = n + 1
        name = f"DJI_{iid:04d}.JPG"
        recon.images[iid] = ImageRecord(iid, name, name, 1, RS_W, RS_H, times[n],
                                        PositionPrior(*llh[n], sigma=(0.02, 0.02, 0.03), source="file"),
                                        meta={"make": "DJI", "model": model})
        if hover or speed_in_photo:
            recon.images[iid].meta["speed_enu"] = list(R[n].T @ motion[n][3:])
        dR = np.linalg.svd(np.eye(3) + _skew(rng.normal(0, 0.002, 3)))
        Rp = dR[0] @ dR[2] @ R[n]
        recon.poses[iid] = Pose(Rp, -Rp @ (C[n] + rng.normal(0, 0.1, 3)))
        uv, ok = measure(X, n)
        recon.observations[iid] = Observations(uv[ok], np.flatnonzero(ok).astype(np.int64))
        guv, gok = measure(G, n)
        obs += [ControlObservation(g, name, (float(guv[q, 0]), float(guv[q, 1])))
                for q, g in enumerate(gcp) if gok[q]]
    control = ControlSet(CRS, {g: ControlPoint(g, G[q] + np.array(offset), role="gcp" if g[0] == "G" else "cp")
                               for q, g in enumerate(gcp)}, obs)
    return recon, control, X


def _skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
