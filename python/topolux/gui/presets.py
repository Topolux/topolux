"""Processing presets and output switches, without any Qt import.

A preset sets a handful of options that trade time for detail. The GUI shows
it as one choice; the advanced settings still show every option, and a
project whose values match no preset reads as "custom".
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from topolux.core.config import Config

PRESET_ORDER = ("fast", "balanced", "quality")


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    summary: str
    values: dict


PRESETS: dict[str, Preset] = {
    "fast": Preset(
        "fast", "Fast", "Quick look in the field: smaller images, no geometric check in dense matching.",
        {"sfm.max_image_size": 2000, "sfm.max_num_features": 4096,
         "dense.max_image_size": 1000, "dense.geom_consistency": False,
         "ortho.image_scale": 0.25, "mesh.max_faces": 300_000, "mesh.texture_scale": 0.25},
    ),
    "balanced": Preset(
        "balanced", "Balanced", "Good maps for most surveys in a fraction of the full-quality time.",
        {"sfm.max_image_size": 3200, "sfm.max_num_features": 8192,
         "dense.max_image_size": 1500, "dense.geom_consistency": False,
         "ortho.image_scale": 0.5, "mesh.max_faces": 1_000_000, "mesh.texture_scale": 0.5},
    ),
    "quality": Preset(
        "quality", "High quality", "Full detail for final deliverables; dense matching takes several times longer.",
        {"sfm.max_image_size": 4800, "sfm.max_num_features": 12000,
         "dense.max_image_size": 2400, "dense.geom_consistency": True,
         "ortho.image_scale": 1.0, "mesh.max_faces": 3_000_000, "mesh.texture_scale": 1.0},
    ),
}

# products the user switches on or off: (section, title)
OUTPUTS = (
    ("dense", "Dense point cloud"),
    ("dsm", "Surface model (DSM)"),
    ("dtm", "Terrain model (DTM)"),
    ("contours", "Contour lines"),
    ("ortho", "Orthomosaic"),
    ("mesh", "Textured 3D mesh"),
    ("classify", "Point classes"),
    ("report", "Quality report"),
)


def _has_field(key: str) -> bool:
    sec, name = key.split(".", 1)
    model = Config.model_fields.get(sec)
    return model is not None and name in model.annotation.model_fields


def _section_preset_choices(section: str) -> tuple[str, ...]:
    """Choices of a ``<section>.preset`` field, when the config has one."""
    model = Config.model_fields.get(section)
    if model is None or "preset" not in model.annotation.model_fields:
        return ()
    ann = model.annotation.model_fields["preset"].annotation
    out = []
    for a in (ann, *typing.get_args(ann)):
        if typing.get_origin(a) is typing.Literal:
            out += [str(x) for x in typing.get_args(a)]
    return tuple(out)


def preset_values(name: str) -> dict:
    """Option values of a preset that this version of the config knows."""
    values = dict(PRESETS[name].values)
    # a section with its own preset field (e.g. [dense] preset) gets that instead of raw values
    for sec in {k.split(".")[0] for k in values}:
        if name in _section_preset_choices(sec):
            values = {k: v for k, v in values.items() if not k.startswith(sec + ".")}
            values[f"{sec}.preset"] = name
    return {k: v for k, v in values.items() if _has_field(k)}


def apply_preset(cfg: Config, name: str) -> Config:
    from topolux.gui.fields import with_value

    for key, value in preset_values(name).items():
        cfg = with_value(cfg, key, value)
    return cfg


def current_preset(cfg: Config) -> str:
    """The preset whose values the config has, or ``"custom"``."""
    for name in PRESET_ORDER:
        vals = preset_values(name)
        if all(getattr(getattr(cfg, k.split(".")[0]), k.split(".", 1)[1]) == v for k, v in vals.items()):
            return name
    return "custom"


def outputs_enabled(cfg: Config) -> dict[str, bool]:
    return {sec: bool(getattr(cfg, sec).enabled) for sec, _ in OUTPUTS}


def set_output(cfg: Config, section: str, on: bool) -> Config:
    from topolux.gui.fields import with_value

    return with_value(cfg, f"{section}.enabled", bool(on))


# kinds of project: (mode, title, summary)
MODES = (
    ("aerial", "Aerial survey",
     "Drone or aircraft photos looking down: surface and terrain models, orthomosaic, point cloud."),
    ("closerange", "Close range",
     "Buildings, rooms and objects with any camera or a phone video, indoors or outdoors: a full 3D model."),
)


def with_mode(cfg: Config, mode: str) -> Config:
    """``cfg`` switched to another kind of project, with the defaults of that mode.

    The options a mode changes (see ``CLOSERANGE_DEFAULTS``) go to the new
    mode's defaults; every other option stays as it is.
    """
    from topolux.core.config import CLOSERANGE_DEFAULTS

    data = cfg.model_dump(exclude={"base_dir"})
    data["project"]["mode"] = mode
    aerial = Config().model_dump()
    for sec, values in CLOSERANGE_DEFAULTS.items():
        for key, value in values.items():
            data[sec][key] = value if mode == "closerange" else aerial[sec][key]
    new = Config.model_validate(data)
    new.base_dir = cfg.base_dir
    return new
