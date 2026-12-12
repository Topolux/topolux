"""Command-line interface: ``topolux <command>``."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from topolux import __version__


def _config_path(arg: str) -> Path:
    p = Path(arg)
    return p / "topolux.toml" if p.is_dir() else p


def cmd_init(a) -> int:
    from topolux.core.config import default_config_toml

    d = Path(a.directory)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "topolux.toml"
    if path.exists() and not a.overwrite:
        print(f"{path} exists; use --overwrite to replace it", file=sys.stderr)
        return 1
    path.write_text(default_config_toml(a.images, a.workdir, a.crs, a.positions, a.control, a.observations,
                                        a.name or d.resolve().name))
    print(f"wrote {path}")
    return 0


def cmd_run(a) -> int:
    from topolux.api import Project

    project = Project(_config_path(a.config))
    cfg = project.config
    if a.threads is not None:
        cfg.compute.threads = a.threads
    if a.no_native:
        cfg.compute.native = False
    force = a.force or ()
    ctx = project.run(a.stages or None, force, a.until)
    for k in ("report", "ortho", "dsm", "dense_las"):
        if k in ctx.artifacts:
            print(f"{k:10s} {ctx.artifacts[k]}")
    return 0


def cmd_status(a) -> int:
    from topolux.api import Project

    rows = Project(_config_path(a.config)).status()
    for r in rows:
        state = "done" if r["done"] else ("off" if not r["enabled"] else "todo")
        secs = f"{r['seconds']:.1f} s" if r["seconds"] is not None else ""
        print(f"{r['stage']:10s} {state:5s} {secs}")
    return 0


def cmd_plugins(a) -> int:
    import topolux.dense.engines  # noqa: F401
    import topolux.io.control  # noqa: F401
    import topolux.io.positions  # noqa: F401
    import topolux.sfm.colmap  # noqa: F401
    import topolux.stages  # noqa: F401
    from topolux.core.registry import ALL_REGISTRIES

    for reg in ALL_REGISTRIES:
        print(f"{reg.group:26s} {', '.join(reg.names()) or '-'}")
    return 0


def cmd_doctor(a) -> int:
    from topolux import accel

    ok = True
    print(f"topolux    {__version__}")
    print(f"python     {sys.version.split()[0]}")
    core = "compiled core" if accel.native_available() else "NumPy only (compiled core not built)"
    if accel.native_available():
        from topolux import _core  # type: ignore[attr-defined]

        core += ", OpenMP" if _core.has_openmp() else ", no OpenMP"
    print(f"kernels    {core}")
    for mod, why in (("pyproj", "CRS transforms (pip install topolux[geo])"),
                     ("pycolmap", "optional"), ("osgeo.gdal", "optional, Cloud Optimized GeoTIFF")):
        try:
            m = __import__(mod, fromlist=["__version__"])
            print(f"{mod:10s} {getattr(m, '__version__', 'found')}")
        except ImportError:
            print(f"{mod:10s} missing ({why})")
    exe = shutil.which(a.colmap)
    if not exe:
        print(f"colmap     not found ({a.colmap}); SfM needs COLMAP 3.9 or newer")
        ok = False
    else:
        from topolux.sfm.colmap import ColmapRunner

        r = ColmapRunner(exe)
        try:
            head = r.help().strip().splitlines()[0] if r.help().strip() else "found"
            if r.gpu_usable():
                cuda = "with CUDA and an NVIDIA GPU"
            elif r.has_cuda():
                cuda = "with CUDA but no NVIDIA GPU found (dense falls back to the sparse cloud)"
            else:
                cuda = "without CUDA (dense falls back to the sparse cloud)"
            print(f"colmap     {exe}: {head}; {cuda}")
        except Exception as exc:  # noqa: BLE001
            print(f"colmap     {exe} does not run: {exc}")
            ok = False
    for exe, what in (("pdp3", "PRIDE PPP-AR, for gnss.solver = \"pride_pppar\""),
                      ("rnx2rtkp", "RTKLIB, for gnss.solver = \"rtklib\"")):
        found = shutil.which(exe)
        print(f"{exe:10s} {found or 'not found'} (optional; {what})")
    from topolux.splat.engines import available

    can, why = available()
    print(f"gsplat     {why if can else 'not usable: ' + why} (optional; Gaussian splatting, [splat])")
    return 0 if ok else 1


def cmd_gui(a) -> int:
    from topolux.gui import main as gui_main

    target = a.project
    if target and Path(target).is_dir():
        target = str(Path(target) / "topolux.toml")
    return gui_main([target] if target else [])


def cmd_sample(a) -> int:
    from topolux.sample import SampleSpec, make_sample

    root = Path(a.directory)
    if (root / "topolux.toml").exists() and not a.overwrite:
        print(f"{root / 'topolux.toml'} exists; use --overwrite")
        return 1
    try:
        w, h = (int(x) for x in a.image_size.lower().split("x"))
    except ValueError:
        print(f"--image-size wants WIDTHxHEIGHT, not {a.image_size!r}")
        return 2
    base = SampleSpec()
    # keep the field of view and the overlaps when the image size changes
    spec = SampleSpec(nx=a.strips, ny=a.images_per_strip, seed=a.seed, width=w, height=h,
                      focal_px=base.focal_px * w / base.width)
    n = spec.nx * spec.ny
    sample = make_sample(root, spec, threads=a.threads or 0,
                         progress=None if a.quiet else (lambda f: print(f"\rrendering {round(f * n)}/{n}", end="")))
    if not a.quiet:
        print()
    print(f"sample survey in {sample.root}: {len(sample.names)} images, {len(sample.gcps)} control points")
    print(f"run it with: topolux run -c {sample.root}")
    return 0


def _split_dir(arg: str) -> Path:
    p = Path(arg)
    if (p / "split.json").exists():
        return p
    from topolux.core.config import load_config

    cfg = load_config(_config_path(arg))
    return cfg.workdir / "submodels"


def _print_status(split_dir: Path) -> int:
    from topolux.distributed import status

    st = status(split_dir)
    for name, s in st.items():
        extra = s.get("host", "") if s["state"] in ("running", "done") else s.get("error", "")
        print(f"{name:8s} {s['state']:8s} {extra}")
    return 0 if all(s["state"] == "done" for s in st.values()) else 2


def cmd_split(a) -> int:
    from topolux.distributed import split

    out = split(_config_path(a.config), a.images_per_model, a.overlap, a.force)
    from topolux.stages._util import read_json

    meta = read_json(out / "split.json")
    print(f"{len(meta['submodels'])} submodels in {out} (CRS {meta['crs']})")
    print(f"process them with: topolux run-split -c {a.config} --workers N, or 'topolux worker {out}' "
          "on each machine")
    return 0


def cmd_worker(a) -> int:
    from topolux.distributed import work

    split_dir = _split_dir(a.target)
    done = work(split_dir, a.threads or 0, a.retry_failed, a.unlock)
    print(f"finished {len(done)} submodels")
    return _print_status(split_dir)


def cmd_run_split(a) -> int:
    from topolux.distributed import merge, run_submodels

    split_dir = _split_dir(a.config)
    run_submodels(split_dir, a.workers, a.threads or 0, a.retry_failed)
    code = _print_status(split_dir)
    if code == 0 and not a.no_merge:
        m = merge(split_dir, threads=a.threads or 4)
        print(f"merged products in {split_dir.parent / 'merged'}")
        for k in ("dsm", "dtm", "orthomosaic", "cloud"):
            if k in m:
                print(f"{k:12s} {m[k]['path']}")
    return code


def cmd_merge(a) -> int:
    from topolux.distributed import merge

    m = merge(_split_dir(a.config), a.out, a.blend, a.threads or 4)
    for k in ("dsm", "dtm", "orthomosaic", "cloud"):
        if k in m:
            print(f"{k:12s} {m[k]['path']}")
    if m["missing"]:
        print(f"not merged (unfinished): {', '.join(m['missing'])}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="topolux", description="Open-source photogrammetry: images to "
                                "georeferenced point clouds, DSM and orthomosaic.")
    p.add_argument("--version", action="version", version=f"topolux {__version__}")
    p.add_argument("-v", "--verbose", action="count", default=0, help="more log output (-vv for debug)")
    p.add_argument("-q", "--quiet", action="store_true", help="only warnings and errors")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("init", help="write a starter topolux.toml")
    s.add_argument("directory", nargs="?", default=".")
    s.add_argument("--images", default="images", help="image folder, relative to the project folder")
    s.add_argument("--workdir", default="topolux_out")
    s.add_argument("--crs", help="target CRS, e.g. EPSG:5254 (default: UTM zone of the area)")
    s.add_argument("--positions", help="camera positions or trajectory file (default: image EXIF)")
    s.add_argument("--control", help="control points file (name, x, y, z[, role])")
    s.add_argument("--observations", help="control point image measurements (point, image, u, v)")
    s.add_argument("--name")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("run", help="run the pipeline (finished stages are skipped)")
    s.add_argument("stages", nargs="*", help="stages to run with their inputs (default: all)")
    s.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
    s.add_argument("--until", help="stop after this stage")
    s.add_argument("--force", nargs="+", metavar="STAGE", help="rerun these stages, or 'all'")
    s.add_argument("--threads", type=int)
    s.add_argument("--no-native", action="store_true", help="use the NumPy kernels")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("status", help="show which stages are done")
    s.add_argument("-c", "--config", default=".")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("split", help="cut a large project into submodels")
    s.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
    s.add_argument("--images-per-model", type=int, default=300)
    s.add_argument("--overlap", type=float, default=50.0, help="metres of shared area around each submodel")
    s.add_argument("--force", action="store_true", help="write the submodels again")
    s.set_defaults(func=cmd_split)

    s = sub.add_parser("worker", help="process submodels of a split (start one per machine)")
    s.add_argument("target", nargs="?", default=".", help="split folder, or the parent project")
    s.add_argument("--threads", type=int)
    s.add_argument("--retry-failed", action="store_true")
    s.add_argument("--unlock", action="store_true", help="clear claims left by a stopped worker")
    s.set_defaults(func=cmd_worker)

    s = sub.add_parser("run-split", help="process every submodel here and merge the products")
    s.add_argument("-c", "--config", default=".")
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--threads", type=int, help="threads per worker")
    s.add_argument("--retry-failed", action="store_true")
    s.add_argument("--no-merge", action="store_true")
    s.set_defaults(func=cmd_run_split)

    s = sub.add_parser("merge", help="merge finished submodels into one DSM, DTM, orthomosaic and cloud")
    s.add_argument("-c", "--config", default=".", help="split folder, or the parent project")
    s.add_argument("--out", help="output folder (default: <workdir>/merged)")
    s.add_argument("--blend", type=float, help="seam blending distance in metres (default: overlap / 2)")
    s.add_argument("--threads", type=int)
    s.set_defaults(func=cmd_merge)

    s = sub.add_parser("plugins", help="list registered plugins")
    s.set_defaults(func=cmd_plugins)

    s = sub.add_parser("gui", help="open the desktop interface (needs PySide6)")
    s.add_argument("project", nargs="?", help="project file or folder to open")
    s.set_defaults(func=cmd_gui)

    s = sub.add_parser("sample", help="render a small synthetic drone survey to try Topolux on")
    s.add_argument("directory", nargs="?", default="topolux_sample")
    s.add_argument("--strips", type=int, default=5, help="flight lines")
    s.add_argument("--images-per-strip", type=int, default=5)
    s.add_argument("--image-size", default="1200x900", help="WIDTHxHEIGHT in pixels")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--threads", type=int)
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=cmd_sample)

    s = sub.add_parser("doctor", help="check the installation and COLMAP")
    s.add_argument("--colmap", default="colmap")
    s.set_defaults(func=cmd_doctor)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    level = logging.WARNING if a.quiet else (logging.DEBUG if a.verbose > 1 else logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    if not getattr(a, "func", None):
        parser.print_help()
        return 0
    try:
        return a.func(a)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001
        if a.verbose:
            raise
        logging.getLogger("topolux").error("%s", exc)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
