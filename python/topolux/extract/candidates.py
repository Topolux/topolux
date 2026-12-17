"""Building candidates waiting for the operator: find, list, accept, reject.

The candidates of a project are kept in ``<workdir>/extract/candidates.json``.
Each has an id, a score (0 to 1), a status (``pending``, ``accepted`` or
``rejected``), the footprint on the walls, the roof type and the LOD2 faces.
Rejected candidates stay in the file so that a new search does not offer
them again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from topolux.core.files import replace_file

STATUSES = ("pending", "accepted", "rejected")


@dataclass
class Candidate:
    id: int
    score: float
    status: str
    ring: np.ndarray  # (n, 3) footprint, counter-clockwise, heights on the DTM
    roof_type: str
    lod: str
    faces: list[tuple[str, np.ndarray]]
    props: dict = field(default_factory=dict)

    @property
    def height(self) -> float:
        return float(self.props.get("ridge", 0.0) - self.props.get("ground", 0.0))

    def to_dict(self) -> dict:
        return {"id": self.id, "score": self.score, "status": self.status, "roof_type": self.roof_type,
                "lod": self.lod, "ring": np.round(self.ring, 4).tolist(),
                "faces": [{"type": k, "ring": np.round(r, 4).tolist()} for k, r in self.faces],
                "props": self.props}

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        return cls(int(d["id"]), float(d["score"]), str(d["status"]), np.asarray(d["ring"], np.float64),
                   str(d.get("roof_type", "")), str(d.get("lod", "")),
                   [(f["type"], np.asarray(f["ring"], np.float64)) for f in d.get("faces", [])],
                   dict(d.get("props", {})))

    def summary(self) -> str:
        p = self.props
        walls = p.get("wall_edges", 0)
        return (f"#{self.id:<4d} {self.status:9s} score {self.score:.2f}  {p.get('area', 0):7.1f} m2  "
                f"h {self.height:5.1f} m  {self.roof_type:7s} LOD{self.lod}  walls {walls}/{len(self.ring)}")


class CandidateStore:
    def __init__(self, path, crs: str | None = None):
        self.path = Path(path)
        self.crs = crs
        self.items: list[Candidate] = []
        if self.path.exists():
            data = json.loads(self.path.read_text())
            self.crs = data.get("crs", crs)
            self.items = [Candidate.from_dict(d) for d in data.get("candidates", [])]

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def get(self, cid: int) -> Candidate:
        for c in self.items:
            if c.id == int(cid):
                return c
        raise KeyError(f"no building candidate #{cid}")

    def by_status(self, status: str | None = None) -> list[Candidate]:
        return [c for c in self.items if status is None or c.status == status]

    def next_id(self) -> int:
        return max((c.id for c in self.items), default=0) + 1

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "crs": self.crs,
                                   "candidates": [c.to_dict() for c in self.items]}))
        replace_file(tmp, self.path)

    def set_status(self, ids, status: str) -> list[Candidate]:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        out = []
        for i in ids:
            c = self.get(i)
            c.status = status
            out.append(c)
        self.save()
        return out

    def merge(self, found: list[Candidate], iou_same: float = 0.5) -> list[Candidate]:
        """Add new candidates; pending ones the new search found again are replaced, and
        accepted or rejected ones that overlap a new candidate keep it out."""
        from topolux.extract.geometry import polygon_iou

        added = []
        for c in found:
            same = [o for o in self.items if _overlap(o.ring, c.ring) and polygon_iou(o.ring, c.ring, 0.1) >= iou_same]
            if any(o.status != "pending" for o in same):
                continue
            for o in same:
                self.items.remove(o)
            c.id = min(o.id for o in same) if same else self.next_id()  # found again: same number
            self.items.append(c)
            added.append(c)
        self.items.sort(key=lambda c: c.id)
        self.save()
        return added


def _overlap(a, b) -> bool:
    a, b = np.asarray(a)[:, :2], np.asarray(b)[:, :2]
    return bool(np.all(a.min(axis=0) <= b.max(axis=0)) and np.all(b.min(axis=0) <= a.max(axis=0)))


def find(dsm, dtm, xyz=None, classes=None, bounds=None, *, walls: bool = True, settings=None,
         **footprint_options) -> list[Candidate]:
    """Footprints, walls and roofs as candidates (ids 0, the store numbers them)."""
    from topolux.extract.building import model
    from topolux.extract.footprints import find_footprints

    fps = find_footprints(dsm, dtm, bounds, points=xyz, classes=classes, **footprint_options)
    out = []
    for fp in fps:
        notes = list(fp.notes)
        if xyz is not None and len(xyz):
            b = model(fp, xyz, dtm, settings, walls=walls)
            ring, faces, roof, lod = b.ring, b.faces, b.roof_type, b.lod
            notes += b.notes
            props = {"ground": round(b.ground, 3), "eave": round(b.eave, 3), "ridge": round(b.ridge, 3),
                     "edge_source": b.edge_source, "overhang": b.overhang,
                     "wall_edges": b.edge_source.count("wall"), "roof_rms": None if b.rms is None else round(b.rms, 3),
                     "roof_planes": b.planes}
            score = fp.score * (0.8 + 0.2 * b.edge_source.count("wall") / len(b.edge_source))
            if lod != "2.2":
                score *= 0.9
        else:
            from topolux.extract.building import _solid  # a block from the DSM alone

            ring = fp.ring
            g = float(np.min(ring[:, 2]))
            m = np.r_[ring[:, :2].mean(axis=0), 0.0]
            faces = _solid(ring[:, :2] - m[:2], [np.array([0.0, 0.0, 1.0, -fp.top])], g, m)
            roof, lod = "block", "1.2"
            notes.append("no point cloud: block at the median roof height (LOD1), footprint is the roof outline")
            props = {"ground": round(g, 3), "eave": round(fp.top, 3), "ridge": round(fp.top, 3),
                     "edge_source": ["roof outline"] * len(ring), "overhang": [None] * len(ring), "wall_edges": 0,
                     "roof_rms": None, "roof_planes": 0}
            score = fp.score * 0.8
        from topolux.extract.geometry import signed_area

        props.update({"area": round(abs(signed_area(ring)), 2), "outline_iou": fp.iou,
                      "class_agreement": fp.agreement, "notes": notes})
        out.append(Candidate(0, round(float(score), 3), "pending", ring, roof, lod, faces, props))
    out.sort(key=lambda c: -c.score)
    return out
