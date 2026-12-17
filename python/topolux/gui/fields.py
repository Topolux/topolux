"""Configuration fields for the settings form, without any Qt import.

The form is generated from the pydantic models in :mod:`topolux.core.config`,
so new options show up in the GUI without GUI changes. Help texts come from
the comments next to each field in the config source.
"""

from __future__ import annotations

import inspect
import re
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from topolux.core.config import Config

# fields whose value names a plugin: the form offers the registered names
PLUGIN_FIELDS = {
    ("sfm", "backend"): ("SFM_BACKENDS", ()),
    ("dense", "backend"): ("DENSE_BACKENDS", ("auto",)),
    ("mesh", "backend"): ("MESH_BACKENDS", ("auto",)),
    ("gnss", "solver"): ("GNSS_SOLVERS", ()),
    ("splat", "backend"): ("SPLAT_BACKENDS", ()),
}
# text fields offered as an editable list of known values
NAMED_CHOICES = {("rig", "preset"): "rig_presets"}


def _rig_presets() -> list[str]:
    from topolux.core.rig import PRESETS

    return ["", *PRESETS]


# path fields that name a folder (others name a file)
FOLDER_FIELDS = {("project", "images"), ("project", "workdir")}
# shown first, under "Basic"; everything else goes under its own section
BASIC = [("project", "name"), ("project", "images"), ("project", "workdir"), ("crs", "target"),
         ("positions", "source"), ("positions", "file"), ("control", "file"), ("control", "observations"),
         ("dense", "preset"), ("dsm", "resolution"), ("ortho", "resolution"), ("mesh", "backend"),
         ("compute", "threads"), ("compute", "max_memory_gb")]

BASIC_LABELS = {
    ("positions", "source"): "Camera positions", ("positions", "file"): "Positions file",
    ("control", "file"): "GCP file", ("control", "observations"): "GCP image points",
    ("dsm", "resolution"): "DSM resolution (m)", ("ortho", "resolution"): "Ortho resolution (m)",
    ("mesh", "backend"): "Mesh type", ("dense", "preset"): "Dense speed",
    ("compute", "threads"): "Threads (0 = all)", ("project", "name"): "Project name",
    ("compute", "max_memory_gb"): "Memory limit (GB, 0 = 75 % of the RAM)",
}

SECTION_TITLES = {
    "project": "Project", "crs": "Coordinate system", "positions": "Camera positions", "gnss": "GNSS processing",
    "multispectral": "Multispectral",
    "thermal": "Thermal",
    "classify": "Point classification",
    "splat": "Gaussian splatting",
    "control": "Ground control",
    "sfm": "Structure from motion", "georef": "Georeferencing", "adjust": "Bundle adjustment",
    "dense": "Dense matching", "dsm": "Surface model (DSM)", "dtm": "Terrain model (DTM)",
    "contours": "Contour lines", "check": "Photo check",
    "ortho": "Orthomosaic", "mesh": "Mesh", "report": "Report", "compute": "Compute",
    "rig": "Camera rig (oblique heads)", "cloud": "Point cloud files",
    "tiles3d": "Web 3D files (glTF, 3D Tiles)",
}
ABBREVIATIONS = {"crs": "CRS", "obs": "observations", "gnss": "GNSS",
                 "gcp": "GCP", "gpu": "GPU", "dsm": "DSM", "dtm": "DTM", "m": "(m)", "px": "(px)",
                 "s": "(s)", "sfm": "SfM", "ransac": "RANSAC", "tol": "tolerance"}
LABELS = {("project", "images"): "Images folder", ("project", "workdir"): "Output folder",
          ("project", "boundary"): "Processing area", ("project", "exclude"): "Left-out photos",
          ("project", "extra_images"): "More photo folders", ("project", "recursive"): "Include sub folders",
          ("project", "skip_copies"): "Leave out second copies",
          ("control", "pause"): "Stop after alignment for marking",
          ("check", "max_exposure_ev"): "Max exposure difference (EV)",
          ("check", "flight_height"): "Flight height (m, 0 = from the photos)",
          ("adjust", "rolling_shutter"): "Rolling shutter correction",
          ("adjust", "readout_ms"): "Readout time (ms, empty = camera table)",
          ("rig", "mode"): "Camera rig", ("rig", "preset"): "Rig preset",
          ("rig", "frames_by"): "Photos of one moment by", ("rig", "time_tolerance_s"): "Time tolerance (s)",
          ("rig", "reference"): "Reference camera", ("rig", "constants"): "Rig constants",
          ("rig", "rotation_sigma_deg"): "Rotation sigma (deg)", ("rig", "offset_sigma_m"): "Offset sigma (m)",
          ("rig", "sensors"): "Cameras of the rig",
          ("compute", "max_memory_gb"): "Memory limit (GB, 0 = 75 % of the RAM)",
          ("sfm", "images_per_part"): "Photos aligned at once (0 = from the memory)",
          ("compute", "split"): "Large blocks in parts", ("compute", "images_per_submodel"):
              "Photos per part (0 = from the memory)", ("compute", "submodel_overlap"): "Overlap of the parts (m)",
          ("dense", "sgm_matcher"): "SGM matcher", ("cloud", "formats"): "Cloud formats",
          ("cloud", "max_points_per_node"): "COPC points per node",
          ("cloud", "export"): "Clouds written", ("compute", "keep_work"): "Keep working files of finished steps",
          ("tiles3d", "glb"): "Mesh as one glTF file (GLB)", ("tiles3d", "mesh"): "Mesh as 3D Tiles",
          ("tiles3d", "cloud"): "Point cloud as 3D Tiles", ("tiles3d", "cloud_source"): "Point cloud for the tiles",
          ("tiles3d", "faces_per_tile"): "Faces per tile", ("tiles3d", "page_size"): "Tile texture size (px)",
          ("tiles3d", "jpeg_quality"): "Tile texture JPEG quality",
          ("mesh", "texel_size"): "Texture pixel size (m, 0 = ortho resolution)",
          ("splat", "image_scale"): "Training image scale (0 = automatic)",
          ("splat", "max_gaussians"): "Most Gaussians (0 = from the GPU memory)",
          ("sfm", "colmap"): "COLMAP program", ("crs", "target"): "Target CRS", ("ortho", "true_ortho"): "True ortho"}


@dataclass
class FieldSpec:
    section: str
    name: str
    kind: str  # bool, int, float, str, path, choice, list, plugin, other
    optional: bool = False  # None allowed ("auto")
    choices: tuple[str, ...] = ()
    default: Any = None
    help: str = ""
    folder: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.section}.{self.name}"

    @property
    def label(self) -> str:
        if (self.section, self.name) in LABELS:
            return LABELS[(self.section, self.name)]
        words = self.name.split("_")
        out = [ABBREVIATIONS.get(w, w) for w in words]
        text = " ".join(out)
        return text[:1].upper() + text[1:]


def _strip_optional(tp):
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return tp, False


def _comments(model) -> dict[str, str]:
    """``name: ...  # comment`` and comment lines just above a field."""
    try:
        src = inspect.getsource(model)
    except (OSError, TypeError):
        return {}
    out, above = {}, []
    for ln in src.splitlines()[1:]:
        s = ln.strip()
        if s.startswith("#"):
            above.append(s.lstrip("# ").strip())
            continue
        m = re.match(r"(\w+)\s*:\s*[^#]*?(?:#\s*(.*))?$", s)
        if m and not s.startswith(("def ", "@", "return", "if ", "raise ")):
            text = " ".join([*above, m.group(2) or ""]).strip()
            if text:
                out[m.group(1)] = text
        above = []
    return out


def _bool_or_literal(tp) -> bool:
    args = typing.get_args(tp)
    return (len(args) >= 2 and bool in args
            and all(a is bool or typing.get_origin(a) is Literal for a in args))


def field_specs(cfg_cls=Config) -> dict[str, list[FieldSpec]]:
    """Field specs per section, in the order of the config classes."""
    out: dict[str, list[FieldSpec]] = {}
    for sec, f in cfg_cls.model_fields.items():
        model = f.annotation
        if not (isinstance(model, type) and hasattr(model, "model_fields")):
            continue
        helps = _comments(model)
        specs = []
        for name, ff in model.model_fields.items():
            tp, optional = _strip_optional(ff.annotation)
            default = None if ff.default is not None and repr(ff.default) == "PydanticUndefined" else ff.default
            if ff.default_factory is not None:
                default = ff.default_factory()
            spec = FieldSpec(sec, name, "other", optional, (), default, helps.get(name, ""))
            if (sec, name) in PLUGIN_FIELDS or (sec, name) in NAMED_CHOICES:
                spec.kind = "plugin"
            elif typing.get_origin(tp) is Literal:
                spec.kind, spec.choices = "choice", tuple(str(a) for a in typing.get_args(tp))
            elif _bool_or_literal(tp):  # e.g. bool | Literal["auto"]
                lits = [str(a) for t in typing.get_args(tp) if typing.get_origin(t) is Literal
                        for a in typing.get_args(t)]
                spec.kind, spec.choices = "choice", (*lits, "true", "false")
            elif tp is bool and optional:  # empty means "from the preset": a checkbox cannot show that
                spec.kind, spec.choices = "choice", ("true", "false")
            elif tp is bool:
                spec.kind = "bool"
            elif tp is int:
                spec.kind = "int"
            elif tp is float:
                spec.kind = "float"
            elif tp is str:
                spec.kind = "str"
            elif isinstance(tp, type) and issubclass(tp, Path):
                spec.kind, spec.folder = "path", (sec, name) in FOLDER_FIELDS
            elif typing.get_origin(tp) is list and typing.get_args(tp) in ((str,), (Path,), (float,)):
                spec.kind = "list"
            elif typing.get_origin(tp) is list and typing.get_origin(typing.get_args(tp)[0]) is Literal:
                spec.kind = "list"  # e.g. cloud formats: "copc, laz"; the values are checked on input
                spec.choices = tuple(str(a) for a in typing.get_args(typing.get_args(tp)[0]))
            specs.append(spec)
        out[sec] = specs
    return out


def plugin_choices(spec: FieldSpec) -> list[str]:
    from topolux.core import registry

    if spec.kind != "plugin":
        return list(spec.choices)
    if (spec.section, spec.name) in NAMED_CHOICES:
        return _rig_presets()
    reg_name, extra = PLUGIN_FIELDS[(spec.section, spec.name)]
    if reg_name == "MESH_BACKENDS":
        import topolux.mesh.engines  # noqa: F401  (registers the built-in engines)
    if reg_name == "DENSE_BACKENDS":
        import topolux.dense.engines  # noqa: F401
    if reg_name == "SFM_BACKENDS":
        import topolux.sfm.colmap  # noqa: F401
    if reg_name == "GNSS_SOLVERS":
        import topolux.stages.gnss  # noqa: F401
    if reg_name == "SPLAT_BACKENDS":
        import topolux.splat.engines  # noqa: F401
    names = getattr(registry, reg_name).names()
    return [*extra, *[n for n in names if n not in extra]]


def get_value(cfg: Config, spec: FieldSpec):
    return getattr(getattr(cfg, spec.section), spec.name)


def to_text(spec: FieldSpec, value) -> str:
    """Display text of a value in a line edit."""
    if value is None:
        return ""
    if spec.kind == "list":
        return ", ".join(map(str, value))
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Path):
        return value.as_posix()
    return str(value)


def from_text(spec: FieldSpec, text: str):
    """Parse a line edit's text; empty means None for optional fields."""
    text = text.strip()
    if text == "" and spec.optional:
        return None
    if spec.kind == "list":
        return [t.strip() for t in text.split(",") if t.strip()]
    if spec.kind == "int":
        return int(text)
    if spec.kind == "float":
        return float(text)
    if spec.kind == "path":
        return Path(text)
    return text


def with_value(cfg: Config, key: str, value) -> Config:
    """A validated copy of ``cfg`` with ``section.name`` set; raises ``ValueError`` on a bad value."""
    from pydantic import ValidationError

    sec, name = key.split(".", 1)
    data = cfg.model_dump(exclude={"base_dir"})
    data[sec][name] = value
    try:
        new = Config.model_validate(data)
    except ValidationError as exc:
        msg = "; ".join(e["msg"] for e in exc.errors())
        raise ValueError(f"{key}: {msg}") from None
    new.base_dir = cfg.base_dir
    return new


def config_from_toml(text: str, base_dir: Path) -> Config:
    """Parse and validate the TOML text of a project file."""
    from pydantic import ValidationError

    from topolux.core.config import tomllib

    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"TOML: {exc}") from None
    try:
        cfg = Config.model_validate(data)
    except ValidationError as exc:
        msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise ValueError(msg) from None
    cfg.base_dir = Path(base_dir)
    return cfg


def relative_path(path: Path, base: Path) -> Path:
    """``path`` relative to ``base`` when it lies below it, so project folders stay movable."""
    try:
        return Path(path).resolve().relative_to(Path(base).resolve())
    except ValueError:
        return Path(path)
