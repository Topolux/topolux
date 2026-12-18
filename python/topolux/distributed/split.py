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
from topolux.stages._util import read_json, write_json
from topolux.stages.importer import image_names, project_images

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


def split(config, max_images: int = 300, overlap: float = 50.0, force: bool = False, reuse: bool = False,
          on_event=None, cancel=None, oriented=None) -> Path:
    """Cut the project into submodels; returns the folder with ``split.json``.

    The parent project's import stage runs first, for the camera positions
    (and the GNSS stage, whose positions the submodels then reuse). With
    ``reuse``, an earlier split into the same submodels keeps the results of
    its submodels: only their project files are written again, so a changed
    setting reruns just the steps it affects.

    ``oriented`` is the adjusted model of the whole block (the ``model`` folder of
    its adjustment step): the submodels then take their photos' orientation from
    it and start at the dense cloud, so every part has the same georeferencing,
    from all control points together.
    """
    from topolux.api import Project

    project = config if isinstance(config, Project) else Project(config)
    cfg = project.config
    ctx = project.run(until="import", on_event=on_event, cancel=cancel)
    # the whole block is aligned already (e.g. to mark the control points): the submodels take their
    # photos' alignment from it instead of aligning again
    aligned = None if oriented is not None else (project.pipeline.current("sfm") or {}).get("sparse")
    if oriented is not None:
        log.info("submodels take the adjusted orientation of the whole block in %s", oriented)
    elif aligned is not None:
        log.info("submodels reuse the alignment of the whole block in %s", aligned)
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
    root = cfg.image_dir
    files = image_names(cfg, project_images(cfg))
    ms = cfg.multispectral.enabled
    lists = [_with_band_files(sorted(names), files) if ms else sorted(names) for names in member_names]
    kept = reuse and _same_parts(out, lists)
    if out.exists() and not kept:
        if not (force or reuse):
            raise FileExistsError(f"{out} exists; use force to write the submodels again")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    base = absolute_paths(cfg)
    gnss_csv = ctx.artifacts.get("gnss_positions") if cfg.positions.source == "gnss" else None
    entries = []
    for k, ((box, _), names, listed) in enumerate(zip(parts, member_names, lists)):
        d = out / f"sm_{k:03d}"
        d.mkdir(exist_ok=True)
        for mark in ("done.json", "failed.json"):  # rerun: the submodel's own cache skips what is unchanged
            (d / mark).unlink(missing_ok=True)
        _write_if_changed(d / "images.txt", "\n".join(listed) + "\n")
        sub = base.model_copy(deep=True)
        sub.project.name = f"{cfg.project.name}-sm{k:03d}"
        sub.project.images = root
        sub.project.workdir = d / "out"
        sub.project.image_list = d / "images.txt"
        sub.crs.target = target
        sub.compute.split = "off"  # a submodel never splits again
        sub.sfm.from_model = Path(aligned).resolve() if aligned is not None else None
        if oriented is not None:
            sub.sfm.from_model = Path(oriented).resolve()
            sub.sfm.oriented = True
            # the whole block was georeferenced and adjusted on every control point already
            sub.control.file = None
            sub.control.observations = None
        sub.control.pause = "never"  # the parent run already stopped for the marking if it had to
        # the merge writes the project's COPC or LAZ file from the parts' LAS clouds, and with the whole
        # block oriented the project report covers every part: the parts write neither
        sub.cloud.formats = []
        _drop(d / "out" / "clouds")
        # the 3D Tiles of the project are written once from the joined mesh and the merged cloud
        sub.tiles3d.enabled = False
        _drop(d / "out" / "tiles3d")
        if oriented is not None:
            sub.report.enabled = False
            _drop(d / "out" / "report")
        if gnss_csv is not None:
            sub.positions.source = "file"
            sub.positions.file = Path(gnss_csv)
            sub.positions.format = "csv"
            sub.positions.crs = "EPSG:4979"
        _write_if_changed(d / "topolux.toml", dump_config(sub))
        load_config(d / "topolux.toml")  # fails here, not in a worker, if the file is wrong
        entries.append({"name": d.name, "dir": str(d), "core": box.to_list(), "images": len(names)})
    write_json(out / "split.json", {"parent": str(project.path) if project.path else None, "crs": target,
                                    "max_images": max_images, "overlap_m": overlap, "submodels": entries})
    (out / "jobs.txt").write_text("".join(f"topolux run {e['dir']}/topolux.toml\n" for e in entries))
    log.info("split %d images into %d submodels in %s", len(recs), len(entries), out)
    return out


def _drop(folder: Path) -> None:
    """Remove files of a part that the merge or the project now writes (left by an earlier release)."""
    if folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)


def _write_if_changed(path: Path, text: str) -> None:
    """Write ``text`` unless the file already holds it (a new time stamp would rerun the submodel)."""
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def _same_parts(out: Path, lists: list[list[str]]) -> bool:
    """True when ``out`` holds an earlier split with exactly these image lists."""
    meta = out / "split.json"
    if not meta.exists():
        return False
    try:
        old = read_json(meta)["submodels"]
        old_lists = [sorted(ln for ln in (Path(e["dir"]) / "images.txt").read_text().splitlines() if ln)
                     for e in old]
    except (OSError, KeyError, ValueError):
        return False
    same_dirs = all(Path(e["dir"]).parent == out for e in old)
    return len(old) == len(lists) and same_dirs and old_lists == [sorted(x) for x in lists]


def _with_band_files(names: list[str], files: list[str]) -> list[str]:
    """All band files of the captures whose reference-band images are ``names``."""
    from topolux.msi.bands import split_name

    def key(f: str):
        return Path(f).parent.as_posix(), split_name(Path(f))[0]

    keys = {key(n) for n in names}
    return sorted({f for f in files if key(f) in keys} | set(names))
