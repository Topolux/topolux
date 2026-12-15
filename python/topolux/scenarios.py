"""Scenarios: ready project setups for kinds of work, built in or made by the user.

A scenario says which steps run and with which settings for one kind of
work (a map from a nadir flight, a topographic survey, a building with drone
and ground photos, a thermal roof check...). Choosing one sets up a project in
one go; every setting can still be changed afterwards, and the project
remembers which scenario it came from (``[project] scenario``).

A scenario holds:

- ``mode``: ``aerial`` or ``closerange`` (the defaults of that kind of project),
- ``quality``: one of the quality presets (``fast``, ``balanced``, ``quality``)
  or empty to leave the detail settings as the scenario's own values give them,
- ``values``: settings as ``"section.option": value``; ``"<output>.enabled"``
  switches a step on or off,
- ``hints``: what to bring or do for good results, and ``needs``: a camera
  kind the scenario is for (``multispectral``, ``thermal``).

User scenarios are TOML files in :func:`user_dir` (``TOPOLUX_SCENARIOS``
overrides it)::

    [scenario]
    name = "Quarry, monthly"
    summary = "Stockpiles of the north quarry"
    mode = "aerial"
    quality = "balanced"
    hints = ["Same control points every month"]

    [settings.dsm]
    reducer = "mean"

    [settings.mesh]
    enabled = false

:func:`from_config` makes one from a project's settings, :func:`save` writes it.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from topolux.core.config import Config, _toml_key, _toml_value, tomllib

log = logging.getLogger(__name__)

QUALITIES = ("fast", "balanced", "quality")
NEEDS = ("", "multispectral", "thermal")

# what a scenario may set: processing settings, never files, places or coordinate systems of a project
SECTIONS = ("project", "video", "scale", "positions", "control", "sfm", "georef", "adjust", "rig", "dense", "dsm",
            "dtm", "contours", "check", "classify", "ortho", "mesh", "splat", "report", "cloud", "tiles3d",
            "compute", "multispectral", "thermal")
SKIP = {
    "project": {"name", "mode", "scenario", "images", "extra_images", "workdir", "image_list", "masks", "groups",
                "boundary", "exclude", "image_extensions"},
    "video": {"files", "focal_35mm"},
    "scale": {"observations", "distances", "origin", "x_axis", "plane", "up"},
    "positions": {"source", "file", "format", "crs", "lever_arm", "time_offset_s"},
    "control": {"file", "observations", "format", "crs"},
    "sfm": {"backend", "colmap", "auto_download", "extra_args"},
    "rig": {"sensors", "reference"},
    "dense": {"workers", "reuse"},
    "multispectral": {"panel_images", "panel_reflectance", "bands"},
    "compute": {"threads", "max_memory_gb", "native"},
}
# settings a quality preset sets: a scenario with a quality leaves them to it
QUALITY_KEYS = ("sfm.max_image_size", "sfm.max_num_features", "dense.preset", "dense.max_image_size",
                "dense.geom_consistency", "ortho.image_scale", "mesh.max_faces", "mesh.texture_scale")


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    summary: str
    mode: str = "aerial"
    quality: str = "balanced"
    values: dict = field(default_factory=dict)
    hints: tuple[str, ...] = ()
    needs: str = ""
    path: Path | None = None  # file of a user scenario

    @property
    def builtin(self) -> bool:
        return not self.key.startswith("user:")


def _outputs(on: tuple[str, ...]) -> dict:
    """``<step>.enabled`` for the steps a user switches: those in ``on`` run, the others do not."""
    steps = ("dense", "dsm", "dtm", "contours", "ortho", "mesh", "classify", "report")
    return {f"{s}.enabled": s in on for s in steps}


BUILTIN: dict[str, Scenario] = {s.key: s for s in (
    Scenario(
        "map", "Orthophoto and map",
        "A nadir flight to a true orthophoto and a surface model: the shortest way to an up-to-date map.",
        "aerial", "balanced",
        {**_outputs(("dense", "dsm", "ortho", "report")), "ortho.true_ortho": True, "sfm.pairing": "spatial"},
        ("Fly with at least 70 % forward and 60 % side overlap.",),
    ),
    Scenario(
        "topo", "Topographic survey",
        "Terrain model, contour lines and classified points for mapping, design and earthworks.",
        "aerial", "quality",
        {**_outputs(("dense", "dsm", "dtm", "contours", "ortho", "classify", "report")),
         "dtm.cell": 0.5, "contours.source": "dtm", "contours.interval": 0.0},
        ("Spread control points over the whole area and keep a few as check points for the report.",
         "Processing stops after the alignment so the control points can be marked."),
    ),
    Scenario(
        "oblique", "Nadir and oblique",
        "Nadir and oblique flights, or a multi-camera head, in one block: textured 3D model of buildings "
        "together with the orthophoto.",
        "aerial", "balanced",
        {**_outputs(("dense", "dsm", "dtm", "ortho", "mesh", "report")), "rig.mode": "auto", "sfm.neighbors": 30,
         "mesh.backend": "poisson", "mesh.texture": "views"},
        ("Put the photos of each camera or flight in their own folder; flights at different heights can be mixed.",),
    ),
    Scenario(
        "volume", "Volume calculation",
        "Stockpiles, excavations and fills: surface and terrain models for cut and fill, contour lines and "
        "an orthophoto to draw the base on.",
        "aerial", "balanced",
        {**_outputs(("dense", "dsm", "dtm", "contours", "ortho", "report")), "dsm.reducer": "mean"},
        ("After processing, draw the base polygon on the map and choose how the base surface is made.",
         "For volumes compared over time, use the same control points in every survey."),
    ),
    Scenario(
        "corridor", "Corridor",
        "Roads, railways, rivers, pipelines and power lines: long, narrow flights processed in overlapping "
        "parts when they are large.",
        "aerial", "balanced",
        {**_outputs(("dense", "dsm", "dtm", "contours", "ortho", "report")), "sfm.pairing": "spatial",
         "sfm.neighbors": 15, "compute.submodel_overlap": 100.0},
        ("Place control points along the whole route, in pairs on both sides, not only at its ends.",
         "Two parallel lines of photos hold the shape of a long strip far better than one."),
    ),
    Scenario(
        "heritage", "Buildings and heritage",
        "Drone and ground photos of a building, monument or ruin in one model: detailed textured mesh and "
        "dense point cloud.",
        "closerange", "quality",
        {**_outputs(("dense", "mesh", "report")), "project.recursive": True, "sfm.pairing": "auto",
         "georef.positions": "auto", "mesh.backend": "poisson"},
        ("Keep drone and ground photos in their own folders; interior photos may sit in a third.",
         "Control points on the facades put the ground photos in the same datum as an RTK flight."),
    ),
    Scenario(
        "interior", "Interior",
        "Rooms, corridors, stairs and underground spaces from photos or a phone video: 3D mesh and point "
        "cloud, scaled with targets or a known distance.",
        "closerange", "balanced",
        {**_outputs(("dense", "mesh", "report")), "video.scan": True, "sfm.pairing": "auto",
         "georef.positions": "ignore", "mesh.backend": "poisson"},
        ("Walk slowly and keep doorways in view while moving from one room to the next.",
         "Place printed targets or measure one known distance to give the model its scale."),
    ),
    Scenario(
        "inspection", "Facade and structure inspection",
        "Close views of walls, bridges, towers and other structures for cracks and damage: full-resolution "
        "texture and dense points.",
        "closerange", "quality",
        {**_outputs(("dense", "mesh", "report")), "sfm.pairing": "auto", "mesh.backend": "poisson",
         "mesh.page_size": 8192, "check.min_sharpness": 0.7},
        ("Keep the same distance to the surface and overlap each view by about two thirds.",),
    ),
    Scenario(
        "object", "Close-range object",
        "Small objects and finds on a table or turntable: one camera, photos from all sides, masks to hide "
        "the background.",
        "closerange", "quality",
        {**_outputs(("dense", "mesh", "report")), "sfm.pairing": "exhaustive", "sfm.single_camera": True,
         "georef.positions": "ignore", "mesh.backend": "poisson"},
        ("Photograph in two or three rings at different heights, then turn the object over for its base.",
         "A scale bar or printed targets next to the object give true dimensions."),
    ),
    Scenario(
        "agriculture", "Agriculture",
        "Multispectral cameras: reflectance maps of each band and plant indices such as NDVI over the fields.",
        "aerial", "fast",
        {**_outputs(("dense", "dsm", "ortho", "report")), "multispectral.enabled": True,
         "multispectral.indices": ["ndvi", "ndre", "gndvi"]},
        ("Photograph the calibration panel before and after the flight.",),
        "multispectral",
    ),
    Scenario(
        "thermal", "Thermal",
        "Radiometric thermal cameras: a temperature map for roofs, solar panels, pipelines and fields.",
        "aerial", "fast",
        {**_outputs(("dense", "dsm", "ortho", "report")), "thermal.enabled": True},
        ("Fly with more overlap than for colour photos (80 % forward, 70 % side): thermal images show less "
         "detail.",),
        "thermal",
    ),
)}


# -- user scenarios ----------------------------------------------------------------------
def user_dir() -> Path:
    """Folder of the user's scenarios (``TOPOLUX_SCENARIOS`` overrides it)."""
    env = os.environ.get("TOPOLUX_SCENARIOS")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "Topolux" / "scenarios"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Topolux" / "scenarios"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "topolux" / "scenarios"


def slug(name: str) -> str:
    """File name and key of a scenario: lower case ASCII letters, digits and dashes where possible."""
    s = name.strip().lower().replace("ı", "i").replace("ß", "ss")
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    s = re.sub(r"[^\w-]+", "-", s, flags=re.UNICODE).strip("-")
    return s or "scenario"


def read(path) -> Scenario:
    """A scenario from its TOML file; raises ``ValueError`` when it cannot be used."""
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path.name}: {exc}") from None
    head = data.get("scenario") or {}
    if not isinstance(head, dict) or not str(head.get("name", "")).strip():
        raise ValueError(f"{path.name}: no [scenario] name")
    mode = str(head.get("mode", "aerial"))
    if mode not in ("aerial", "closerange"):
        raise ValueError(f"{path.name}: mode must be aerial or closerange")
    quality = str(head.get("quality", ""))
    if quality not in ("", *QUALITIES):
        raise ValueError(f"{path.name}: quality must be one of {', '.join(QUALITIES)} or empty")
    needs = str(head.get("needs", ""))
    if needs not in NEEDS:
        raise ValueError(f"{path.name}: needs must be multispectral or thermal")
    values = {}
    for sec, opts in (data.get("settings") or {}).items():
        if not isinstance(opts, dict):
            raise ValueError(f"{path.name}: [settings.{sec}] must be a table")
        for k, v in opts.items():
            values[f"{sec}.{k}"] = v
    hints = head.get("hints", [])
    hints = (hints,) if isinstance(hints, str) else tuple(str(h) for h in hints)
    sc = Scenario(f"user:{path.stem}", str(head["name"]).strip(), str(head.get("summary", "")).strip(), mode,
                  quality, values, hints, needs, path)
    unknown = check(sc)
    if unknown:
        log.warning("%s: settings this version does not know are left out: %s", path.name, ", ".join(unknown))
    return sc


def user_scenarios(directory=None) -> list[Scenario]:
    """The user's scenarios, by name; files that cannot be read are skipped with a warning."""
    d = Path(directory) if directory else user_dir()
    out = []
    for f in sorted(d.glob("*.toml")) if d.is_dir() else []:
        try:
            out.append(read(f))
        except ValueError as exc:
            log.warning("scenario skipped: %s", exc)
    return sorted(out, key=lambda s: s.title.lower())


def all_scenarios(directory=None) -> list[Scenario]:
    return list(BUILTIN.values()) + user_scenarios(directory)


def find(key_or_path, directory=None) -> Scenario:
    """A scenario by key (``topo``, ``user:quarry``), by the name of a user scenario, or from a TOML file."""
    s = str(key_or_path)
    if s in BUILTIN:
        return BUILTIN[s]
    p = Path(s)
    if p.suffix.lower() == ".toml" and p.is_file():
        return read(p)
    for sc in user_scenarios(directory):
        if s in (sc.key, sc.key.split(":", 1)[1], sc.title) or s.lower() == sc.title.lower():
            return sc
    known = ", ".join(list(BUILTIN) + [sc.key for sc in user_scenarios(directory)])
    raise KeyError(f"no scenario {s!r}; known: {known}")


def to_toml(sc: Scenario) -> str:
    """TOML text of a scenario, as :func:`read` takes it."""
    out = ["# Topolux scenario", "[scenario]", f"name = {_toml_value(sc.title)}"]
    if sc.summary:
        out.append(f"summary = {_toml_value(sc.summary)}")
    out += [f"mode = {_toml_value(sc.mode)}", f"quality = {_toml_value(sc.quality)}"]
    if sc.needs:
        out.append(f"needs = {_toml_value(sc.needs)}")
    if sc.hints:
        out.append(f"hints = {_toml_value(list(sc.hints))}")
    by_sec: dict[str, dict] = {}
    for k, v in sc.values.items():
        sec, name = k.split(".", 1)
        by_sec.setdefault(sec, {})[name] = v
    for sec, opts in by_sec.items():
        out += ["", f"[settings.{_toml_key(sec)}]"]
        out += [f"{_toml_key(k)} = {_toml_value(v)}" for k, v in opts.items() if v is not None]
    return "\n".join(out) + "\n"


def save(sc: Scenario, directory=None, overwrite: bool = False) -> Path:
    """Write a scenario to the user's folder (file named after it); returns the file."""
    d = Path(directory) if directory else user_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{slug(sc.title)}.toml"
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.write_text(to_toml(sc), encoding="utf-8")
    return path


def import_file(path, directory=None, overwrite: bool = False) -> Scenario:
    """Copy a scenario file into the user's folder after checking it; returns the scenario."""
    sc = read(path)
    d = Path(directory) if directory else user_dir()
    d.mkdir(parents=True, exist_ok=True)
    target = d / f"{slug(sc.title)}.toml"
    if target.exists() and target.resolve() == Path(path).resolve():
        return sc
    if target.exists() and not overwrite:
        raise FileExistsError(target)
    shutil.copyfile(path, target)
    return read(target)


def remove(sc: Scenario) -> None:
    if sc.path is None:
        raise ValueError("built-in scenarios cannot be removed")
    Path(sc.path).unlink(missing_ok=True)


# -- applying ----------------------------------------------------------------------------
def _allowed(key: str) -> bool:
    sec, _, name = key.partition(".")
    return sec in SECTIONS and bool(name) and name not in SKIP.get(sec, set())


def _known(key: str) -> bool:
    sec, _, name = key.partition(".")
    model = Config.model_fields.get(sec)
    return model is not None and name in model.annotation.model_fields


def check(sc: Scenario) -> list[str]:
    """Settings of ``sc`` that cannot be applied (unknown to this version, or a project's own files)."""
    return [k for k in sc.values if not (_known(k) and _allowed(k))]


def apply(cfg: Config, sc: Scenario) -> Config:
    """``cfg`` set up for ``sc``: its kind of project, quality and settings (the rest stays as it is).

    Raises ``ValueError`` when a setting has a value this version does not accept.
    """
    from pydantic import ValidationError

    from topolux.gui.presets import apply_preset, with_mode

    if cfg.project.mode != sc.mode:
        cfg = with_mode(cfg, sc.mode)
    if sc.quality:
        cfg = apply_preset(cfg, sc.quality)
    data = cfg.model_dump(exclude={"base_dir"})
    for k, v in sc.values.items():
        if not (_known(k) and _allowed(k)):
            continue
        sec, name = k.split(".", 1)
        data[sec][name] = v
    data["project"]["scenario"] = sc.key
    try:
        new = Config.model_validate(data)
    except ValidationError as exc:
        msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise ValueError(f"scenario {sc.title}: {msg}") from None
    new.base_dir = cfg.base_dir
    return new


def changes(cfg: Config, sc: Scenario) -> list[str]:
    """Settings of ``cfg`` that are no longer what ``sc`` sets (empty when the project follows it)."""
    want = apply(cfg, sc)
    out = []
    if cfg.project.mode != want.project.mode:
        out.append("project.mode")
    keys = list(sc.values) + (list(QUALITY_KEYS) if sc.quality else [])
    for k in keys:
        if not (_known(k) and _allowed(k)):
            continue
        sec, name = k.split(".", 1)
        a, b = getattr(getattr(cfg, sec), name), getattr(getattr(want, sec), name)
        if a != b:
            out.append(k)
    return out


def from_config(cfg: Config, title: str, summary: str = "", hints=(), quality: str | None = None) -> Scenario:
    """A scenario that sets up projects like ``cfg``: its kind, quality and every processing setting that
    differs from the defaults (files, places and coordinate systems of the project are left out)."""
    from topolux.gui.presets import current_preset, preset_values

    q = current_preset(cfg) if quality is None else quality
    q = q if q in QUALITIES else ""
    base = Config.model_validate({"project": {"mode": cfg.project.mode}})
    if q:
        from topolux.gui.presets import apply_preset

        base = apply_preset(base, q)
    cur = cfg.model_dump(mode="json", exclude={"base_dir"})
    ref = base.model_dump(mode="json", exclude={"base_dir"})
    quality_keys = set(QUALITY_KEYS) | (set(preset_values(q)) if q else set())
    values = {}
    for sec in SECTIONS:
        for name, v in cur[sec].items():
            k = f"{sec}.{name}"
            if not _allowed(k) or v == ref[sec].get(name) or (q and k in quality_keys):
                continue
            values[k] = v
    needs = "multispectral" if cfg.multispectral.enabled else "thermal" if cfg.thermal.enabled else ""
    return Scenario(f"user:{slug(title)}", title.strip(), summary.strip(), cfg.project.mode, q, values,
                    tuple(hints), needs)


def title_of(key: str, directory=None) -> str | None:
    """The title of the scenario a project names, or None when it is not there any more."""
    if not key:
        return None
    try:
        return find(key, directory).title
    except (KeyError, ValueError):
        return None


# -- starter project files ---------------------------------------------------------------
def patch_toml(text: str, values: dict[str, dict]) -> str:
    """Set ``values`` (``{section: {option: value}}``) in the text of a project file, keeping its comments:
    an option already there is replaced, a missing one goes under its section's header, a missing section
    is added at the end."""
    lines = text.rstrip("\n").split("\n")
    header = re.compile(r"^\s*\[([^\[\]]+)\]\s*(#.*)?$")
    for sec, opts in values.items():
        start = next((i for i, ln in enumerate(lines) if (m := header.match(ln)) and m.group(1).strip() == sec),
                     None)
        if start is None:
            lines += ["", f"[{sec}]"] + [f"{_toml_key(k)} = {_toml_value(v)}" for k, v in opts.items()]
            continue
        end = next((i for i in range(start + 1, len(lines)) if header.match(lines[i])), len(lines))
        insert = start + 1
        for k, v in opts.items():
            line = f"{_toml_key(k)} = {_toml_value(v)}"
            pat = re.compile(rf"^\s*{re.escape(_toml_key(k))}\s*=")
            hit = next((i for i in range(start + 1, end) if pat.match(lines[i])), None)
            if hit is not None:
                last = hit  # a value written over several lines (an array) is replaced whole
                depth = lines[hit].split("#", 1)[0].count("[") - lines[hit].split("#", 1)[0].count("]")
                while depth > 0 and last + 1 < end:
                    last += 1
                    depth += lines[last].count("[") - lines[last].count("]")
                lines[hit:last + 1] = [line]
                end -= last - hit
            else:
                lines.insert(insert, line)
                insert += 1
                end += 1
    return "\n".join(lines) + "\n"


def starter_toml(text: str, sc: Scenario, base_dir) -> str:
    """The starter project file ``text`` set up for ``sc``."""
    data = tomllib.loads(text)
    cfg = Config.model_validate(data)
    cfg.base_dir = Path(base_dir)
    new = apply(cfg, sc)
    before = cfg.model_dump(mode="json", exclude={"base_dir"})
    after = new.model_dump(mode="json", exclude={"base_dir"})
    diff: dict[str, dict] = {}
    for sec, opts in after.items():
        for k, v in opts.items():
            if before[sec].get(k) != v:
                diff.setdefault(sec, {})[k] = v
    if "project" in diff and "mode" in diff["project"]:
        diff["project"] = {"mode": diff["project"].pop("mode"), **diff["project"]}
    return patch_toml(text, diff)
