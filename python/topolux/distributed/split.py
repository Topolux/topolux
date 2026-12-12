"""Write one project per submodel."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

from topolux.core.config import Config, dump_config, load_config
from topolux.core.model import ImageSet
from topolux.distributed.partition import partition
from topolux.georef import crs as crsmod
from topolux.stages._util import write_json
from topolux.stages.importer import project_images

log = logging.getLogger(__name__)


def absolute_paths(cfg: Config) -> Config:
    """Copy of ``cfg`` with every path made absolute (submodel projects live in other folders)."""
    data = cfg.model_dump(exclude={"base_dir"})
    for sec_name, sec in type(cfg).model_fields.items():
        model = sec.annotation
        if not (isinstance(model, type) and hasattr(model, "model_fields")):
            continue
        for name in model.model_fields:
            v = data[sec_name][name]
            if isinstance(v, Path):
                data[sec_name][name] = cfg.resolve(v)
            elif isinstance(v, list) and v and all(isinstance(x, Path) for x in v):
                data[sec_name][name] = [cfg.resolve(x) for x in v]
    out = Config.model_validate(data)
    out.base_dir = cfg.base_dir
    return out


def split(config, max_images: int = 300, overlap: float = 50.0, force: bool = False) -> Path:
    """Cut the project into submodels; returns the folder with ``split.json``.

    The parent project's import stage runs first, for the camera positions
    (and the GNSS stage, whose positions the submodels then reuse).
    """
    from topolux.api import Project

    project = config if isinstance(config, Project) else Project(config)
    cfg = project.config
    ctx = project.run(until="import")
    iset = ImageSet.load(ctx.artifact("images"))
    recs = sorted(iset.images.values(), key=lambda r: r.name)
    with_pos = [r for r in recs if r.prior is not None]
    if len(with_pos) < 3:
        raise ValueError("splitting needs camera positions (EXIF GPS, a positions file or [gnss])")
    llh = np.array([[r.prior.lat, r.prior.lon, r.prior.h] for r in with_pos])
    lat0, lon0, h0 = np.median(llh, axis=0)
    target = crsmod.choose_target_crs(cfg.crs.target, lat0, lon0, h0)
    xy = crsmod.transform(llh, "EPSG:4979", target)[:, :2]
    parts = partition(xy, max_images, overlap)
    # images without a position go with the image before them in name order
    pos_of = {r.name: i for i, r in enumerate(with_pos)}
    member_names: list[set[str]] = [{with_pos[i].name for i in idx} for _, idx in parts]
    last = with_pos[0].name
    for r in recs:
        if r.name in pos_of:
            last = r.name
            continue
        for names in member_names:
            if last in names:
                names.add(r.name)
    out = cfg.workdir / "submodels"
    if out.exists():
        if not force:
            raise FileExistsError(f"{out} exists; use force to write the submodels again")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    base = absolute_paths(cfg)
    root = cfg.image_dir
    files = [p.relative_to(root).as_posix() for p in project_images(cfg)]
    gnss_csv = ctx.artifacts.get("gnss_positions") if cfg.positions.source == "gnss" else None
    entries = []
    for k, ((box, _), names) in enumerate(zip(parts, member_names)):
        d = out / f"sm_{k:03d}"
        d.mkdir()
        listed = _with_band_files(sorted(names), files) if cfg.multispectral.enabled else sorted(names)
        (d / "images.txt").write_text("\n".join(listed) + "\n")
        sub = base.model_copy(deep=True)
        sub.project.name = f"{cfg.project.name}-sm{k:03d}"
        sub.project.images = root
        sub.project.workdir = d / "out"
        sub.project.image_list = d / "images.txt"
        sub.crs.target = target
        if gnss_csv is not None:
            sub.positions.source = "file"
            sub.positions.file = Path(gnss_csv)
            sub.positions.format = "csv"
            sub.positions.crs = "EPSG:4979"
        (d / "topolux.toml").write_text(dump_config(sub))
        load_config(d / "topolux.toml")  # fails here, not in a worker, if the file is wrong
        entries.append({"name": d.name, "dir": str(d), "core": box.to_list(), "images": len(names)})
    write_json(out / "split.json", {"parent": str(project.path) if project.path else None, "crs": target,
                                    "max_images": max_images, "overlap_m": overlap, "submodels": entries})
    (out / "jobs.txt").write_text("".join(f"topolux run {e['dir']}/topolux.toml\n" for e in entries))
    log.info("split %d images into %d submodels in %s", len(recs), len(entries), out)
    return out


def _with_band_files(names: list[str], files: list[str]) -> list[str]:
    """All band files of the captures whose reference-band images are ``names``."""
    from topolux.msi.bands import split_name

    def key(f: str):
        return Path(f).parent.as_posix(), split_name(Path(f))[0]

    keys = {key(n) for n in names}
    return sorted({f for f in files if key(f) in keys} | set(names))
