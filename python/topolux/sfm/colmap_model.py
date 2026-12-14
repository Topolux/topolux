"""Read and write COLMAP sparse models in text format.

The text format is stable across COLMAP versions, which makes it the safest
exchange format with the engine. Parsing uses NumPy on whole files for
speed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from topolux.core.model import Camera, ImageRecord, Observations, Pose, Reconstruction


def _data_lines(path: Path) -> list[str]:
    with open(path) as fh:
        return [ln for ln in fh.read().splitlines() if ln and not ln.startswith("#")]


def read_cameras_txt(path) -> dict[int, Camera]:
    cams = {}
    for ln in _data_lines(Path(path)):
        p = ln.split()
        cid = int(p[0])
        cams[cid] = Camera(cid, p[1], int(p[2]), int(p[3]), np.array(p[4:], float))
    return cams


def read_images_txt(path):
    """Returns {colmap_id: (name, camera_id, Pose, Observations)}."""
    out = {}
    # Two lines per image. The second line is empty for an image without
    # keypoints, so blank lines are kept here.
    i = 0
    raw = Path(path).read_text().splitlines()
    raw = [ln for ln in raw if not ln.startswith("#")]
    while i < len(raw):
        head = raw[i].split()
        if len(head) < 10:
            i += 1
            continue
        pts_line = raw[i + 1] if i + 1 < len(raw) else ""
        iid = int(head[0])
        q = np.array(head[1:5], float)
        t = np.array(head[5:8], float)
        cid = int(head[8])
        name = raw[i].split(maxsplit=9)[9]  # the name may hold spaces
        vals = np.array(pts_line.split(), float) if pts_line.strip() else np.zeros(0)
        vals = vals.reshape(-1, 3)
        obs = Observations(vals[:, :2].copy(), vals[:, 2].astype(np.int64))
        out[iid] = (name, cid, Pose.from_qvec(q, t), obs)
        i += 2
    return out


def read_points3d_txt(path):
    lines = _data_lines(Path(path))
    n = len(lines)
    ids = np.empty(n, np.int64)
    xyz = np.empty((n, 3))
    rgb = np.empty((n, 3), np.uint8)
    err = np.empty(n)
    for k, ln in enumerate(lines):
        p = ln.split(maxsplit=8)
        ids[k] = int(p[0])
        xyz[k] = (float(p[1]), float(p[2]), float(p[3]))
        rgb[k] = (int(p[4]), int(p[5]), int(p[6]))
        err[k] = float(p[7])
    return ids, xyz, rgb, err


def read_model_txt(directory) -> tuple[Reconstruction, dict[int, str]]:
    """Read cameras.txt, images.txt and points3D.txt.

    Returns the reconstruction (keyed by COLMAP ids) and {colmap id: name}.
    """
    d = Path(directory)
    cams = read_cameras_txt(d / "cameras.txt")
    ims = read_images_txt(d / "images.txt")
    ids, xyz, rgb, err = read_points3d_txt(d / "points3D.txt")
    images, poses, obs, names = {}, {}, {}, {}
    for iid, (name, cid, pose, o) in ims.items():
        images[iid] = ImageRecord(iid, name, name, cid, cams[cid].width, cams[cid].height)
        poses[iid] = pose
        obs[iid] = o
        names[iid] = name
    rec = Reconstruction(cams, images, poses, ids, xyz, rgb, err, obs)
    return rec, names


def write_model_txt(recon: Reconstruction, directory) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "cameras.txt", "w") as fh:
        fh.write("# Camera list with one line of data per camera:\n")
        for c in recon.cameras.values():
            fh.write(f"{c.id} {c.model} {c.width} {c.height} " + " ".join(f"{v:.12g}" for v in c.params) + "\n")
    with open(d / "images.txt", "w") as fh:
        fh.write("# Image list with two lines of data per image:\n")
        for iid in recon.registered_ids:
            p = recon.poses[iid]
            im = recon.images[iid]
            q = p.qvec
            fh.write(f"{iid} " + " ".join(f"{v:.17g}" for v in (*q, *p.t)) + f" {im.camera_id} {im.name}\n")
            o = recon.observations.get(iid)
            if o is not None and len(o.point_ids):
                arr = np.column_stack([o.xy, o.point_ids])
                fh.write(" ".join(f"{a:.6f} {b:.6f} {int(c)}" for a, b, c in arr) + "\n")
            else:
                fh.write("\n")
    tracks: dict[int, list[str]] = {}
    for iid, o in recon.observations.items():
        if iid not in recon.poses:
            continue
        for k, pid in enumerate(o.point_ids):
            if pid >= 0:
                tracks.setdefault(int(pid), []).append(f"{iid} {k}")
    with open(d / "points3D.txt", "w") as fh:
        fh.write("# 3D point list with one line of data per point:\n")
        for pid, X, c, e in zip(recon.point_ids, recon.points, recon.colors, recon.errors):
            fh.write(
                f"{pid} {X[0]:.17g} {X[1]:.17g} {X[2]:.17g} {c[0]} {c[1]} {c[2]} {e:.6g} "
                + " ".join(tracks.get(int(pid), []))
                + "\n"
            )
