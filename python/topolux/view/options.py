"""How the 3D views draw: renderer, detail, budgets, colours and lighting.

The defaults are the fastest settings that still look right: the graphics card
when it works, the level-of-detail octree with a point budget, depth shading
only where it costs nothing (on the graphics card). Every one can be changed
in the views (and is remembered), or with ``TOPOLUX_RENDERER=cpu`` for the
renderer.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields

RENDERERS = ("auto", "gpu", "cpu")
DETAIL = {"fast": 3.0, "balanced": 1.5, "fine": 0.75}  # smallest point spacing on screen (pixels) to refine
COLORS = ("rgb", "height", "class")
LIGHTING = ("auto", "on", "off")

# points drawn at rest and while moving, and mesh faces, per renderer
POINT_BUDGET = {"gpu": 3_000_000, "cpu": 1_000_000}
MOVING_POINTS = {"gpu": 1_000_000, "cpu": 250_000}
MESH_FACES = {"gpu": 6_000_000, "cpu": 2_000_000}
MOVING_FACES = {"gpu": 2_000_000, "cpu": 300_000}
GPU_MEMORY_MB = 1024


@dataclass
class ViewOptions:
    renderer: str = "auto"  # auto: the graphics card when it works, otherwise the processor
    detail: str = "balanced"  # fast, balanced, fine
    point_budget: int = 0  # 0: by renderer (POINT_BUDGET)
    point_size: int = 2
    round_points: bool = False
    color: str = "rgb"
    lighting: str = "auto"  # depth shading for clouds, shading for untextured meshes; auto = on with the GPU
    texture: bool = True
    mesh_faces: int = 0  # 0: by renderer (MESH_FACES)
    lod: bool = True  # level of detail; off draws every point / face up to the budget
    gpu_memory_mb: int = GPU_MEMORY_MB

    def __post_init__(self):
        self.renderer = self.renderer if self.renderer in RENDERERS else "auto"
        self.detail = self.detail if self.detail in DETAIL else "balanced"
        self.color = self.color if self.color in COLORS else "rgb"
        self.lighting = self.lighting if self.lighting in LIGHTING else "auto"
        self.point_size = int(min(max(int(self.point_size), 1), 10))
        self.point_budget = max(int(self.point_budget), 0)
        self.mesh_faces = max(int(self.mesh_faces), 0)
        self.gpu_memory_mb = int(min(max(int(self.gpu_memory_mb), 128), 65536))

    # -- what applies for a renderer -----------------------------------------------------------
    def wanted_renderer(self) -> str:
        env = os.environ.get("TOPOLUX_RENDERER", "").strip().lower()
        return env if env in ("gpu", "cpu") else self.renderer

    def points(self, renderer: str, moving: bool = False) -> int:
        budget = self.point_budget or POINT_BUDGET[renderer]
        return min(budget, MOVING_POINTS[renderer]) if moving else budget

    def faces(self, renderer: str, moving: bool = False) -> int:
        budget = self.mesh_faces or MESH_FACES[renderer]
        return min(budget, MOVING_FACES[renderer]) if moving else budget

    def min_spacing(self) -> float:
        return DETAIL[self.detail]

    def shading(self, renderer: str) -> bool:
        return self.lighting == "on" or (self.lighting == "auto" and renderer == "gpu")

    # -- storing -------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> ViewOptions:
        names = {f.name: f.type for f in fields(cls)}
        kw = {}
        for k, v in (d or {}).items():
            if k not in names:
                continue
            default = getattr(cls(), k)
            try:
                if isinstance(default, bool):
                    kw[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
                elif isinstance(default, int):
                    kw[k] = int(v)
                else:
                    kw[k] = str(v)
            except (TypeError, ValueError):
                continue
        return cls(**kw)
