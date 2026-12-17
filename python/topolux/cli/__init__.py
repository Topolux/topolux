"""Command-line interface: ``topolux <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

from topolux import __version__


def _config_path(arg: str) -> Path:
    p = Path(arg)
    return p / "topolux.toml" if p.is_dir() else p


def cmd_init(a) -> int:
    from topolux.core.config import closerange_config_toml, default_config_toml

    d = Path(a.directory)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "topolux.toml"
    if path.exists() and not a.overwrite:
        print(f"{path} exists; use --overwrite to replace it", file=sys.stderr)
        return 1
    name = a.name or d.resolve().name
    sc = None
    if a.scenario:
        from topolux import scenarios

        try:
            sc = scenarios.find(a.scenario)
        except (KeyError, ValueError) as exc:
            print(str(exc).strip("'\""), file=sys.stderr)
            return 2
        if a.mode and a.mode != sc.mode:
            print(f"scenario {sc.title!r} is a {sc.mode} project; leave out --mode", file=sys.stderr)
            return 2
    a.mode = a.mode or (sc.mode if sc else "aerial")
    if a.mode == "closerange":
        text = closerange_config_toml(a.images, a.workdir, a.video or (), a.masks, name)
    else:
        if a.video or a.masks:
            print("--video and --masks belong to --mode closerange", file=sys.stderr)
            return 1
        text = default_config_toml(a.images, a.workdir, a.crs, a.positions, a.control, a.observations, name)
    if a.more_images or a.recursive:
        text = _with_photo_folders(text, a.more_images or (), a.recursive)
    if sc is not None:
        from topolux import scenarios

        text = scenarios.starter_toml(text, sc, d)
    path.write_text(text)
    print(f"wrote {path}" + (f" (scenario: {sc.title})" if sc else ""))
    if sc is not None:
        for h in sc.hints:
            print(f"  - {h}")
    return 0


def cmd_scenarios(a) -> int:
    from topolux import scenarios

    if a.action == "list":
        for sc in scenarios.all_scenarios():
            kind = "built-in" if sc.builtin else str(sc.path)
            print(f"{sc.key:14s} {sc.title:34s} {sc.mode:10s} {sc.quality or '-':9s} {kind}")
        return 0
    if a.action == "show":
        if not a.name:
            print("name the scenario: topolux scenarios show <key>", file=sys.stderr)
            return 2
        try:
            sc = scenarios.find(a.name)
        except (KeyError, ValueError) as exc:
            print(str(exc).strip("'\""), file=sys.stderr)
            return 2
        sys.stdout.write(scenarios.to_toml(sc))
        return 0
    if a.action == "import":
        if not a.name:
            print("give the scenario file: topolux scenarios import <file.toml>", file=sys.stderr)
            return 2
        try:
            sc = scenarios.import_file(a.name, overwrite=a.overwrite)
        except FileExistsError as exc:
            print(f"{exc} exists; use --overwrite to replace it", file=sys.stderr)
            return 1
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        print(f"added {sc.title!r} as {sc.key} ({sc.path})")
        return 0
    if a.action == "save":
        from topolux.core.config import load_config

        if not a.name or not a.title:
            print("topolux scenarios save <project> --title \"Name\" [--summary ...]", file=sys.stderr)
            return 2
        cfg = load_config(_config_path(a.name))
        sc = scenarios.from_config(cfg, a.title, a.summary or "")
        try:
            path = scenarios.save(sc, overwrite=a.overwrite)
        except FileExistsError as exc:
            print(f"{exc} exists; use --overwrite to replace it", file=sys.stderr)
            return 1
        print(f"saved {sc.title!r} ({len(sc.values)} settings) to {path}")
        return 0
    if a.action == "folder":
        print(scenarios.user_dir())
        return 0
    return 2


def _with_photo_folders(text: str, folders, recursive: bool) -> str:
    """Add ``extra_images`` and ``recursive`` under the ``images`` line of a starter project file."""
    lines = text.splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith("images = "))
    add = []
    if folders:
        add.append("extra_images = [" + ", ".join(json.dumps(str(f).replace("\\", "/")) for f in folders) + "]")
    if recursive:
        add.append("recursive = true")
    return "\n".join(lines[:k + 1] + add + lines[k + 1:]) + "\n"


def cmd_frames(a) -> int:
    from topolux.closerange.video import VideoError, extract_keyframes, safe_stem
    from topolux.core.config import VideoSection

    try:
        vs = VideoSection(max_fps=a.max_fps, advance=a.advance, max_frames=a.max_frames, focal_35mm=a.focal_35mm,
                          max_size=a.max_size)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    for v in a.videos:
        out = Path(a.output) / f"video_{safe_stem(v)}" if len(a.videos) > 1 else Path(a.output)
        try:
            r = extract_keyframes(Path(v), out, vs)
        except VideoError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"{v}: {len(r.files)} key frames in {out} (focal {r.focal_35mm:g} mm eq., {r.focal_source})")
    return 0


def cmd_run(a) -> int:
    from topolux.api import Project

    project = Project(_config_path(a.config))
    cfg = project.config
    if a.threads is not None:
        cfg.compute.threads = a.threads
    if a.no_native:
        cfg.compute.native = False
    if a.rolling_shutter is not None:
        cfg.adjust.rolling_shutter = {"on": True, "off": False}.get(a.rolling_shutter, "auto")
    if a.readout_ms is not None:
        cfg.adjust.readout_ms = a.readout_ms
    if a.rig is not None:
        cfg.rig.mode = a.rig
    if a.rig_preset is not None:
        cfg.rig.preset = a.rig_preset
    if a.max_memory is not None:
        cfg.compute.max_memory_gb = a.max_memory
    if a.split is not None:
        cfg.compute.split = a.split
    force = a.force or ()
    times: dict[str, float] = {}

    def on_event(ev):
        if ev.kind == "stage_done" and "seconds" in ev.data:
            times[ev.stage] = float(ev.data["seconds"])

    t0 = time.perf_counter()
    ctx = project.run(a.stages or None, force, a.until, on_event=on_event, pause=not a.no_pause)
    wall = time.perf_counter() - t0
    paused = ctx.metrics.get("paused")
    if paused:
        print(f"stopped after {paused['after']}: {paused['reason']}.")
        print("Mark them on the Points page of `topolux gui` (or list them in [control] observations), then "
              "run `topolux run` again; `topolux run --no-pause` goes on without marks.")
    parts = ctx.metrics.get("parts")
    if parts:
        print(f"ran in {parts['submodels']} parts: the block needs about {parts['estimate_gb']} GB, "
              f"{parts['budget_gb']} GB allowed ([compute] max_memory_gb)")
    for k in ("report", "ortho", "dsm", "dense_las", "dense_copc", "dense_laz", "classified_copc", "ground_copc"):
        if k in ctx.artifacts:
            print(f"{k:10s} {ctx.artifacts[k]}")
    print(format_times(times, wall))
    return 0


def cmd_shutter(a) -> int:
    from topolux.core.rolling_shutter import KNOWN, lookup

    rows = list(KNOWN.values())
    if a.camera:
        found = lookup("", a.camera)
        if found is None:
            print(f"{a.camera}: not in the table; set [adjust] readout_ms to correct it")
            return 1
        rows = [found]
    for r in rows:
        kind = "rolling" if r.rolling else "global"
        ms = f"{r.readout_ms:g} ms" if r.readout_ms else "-"
        print(f"{r.model:22s} {kind:8s} {ms:>7s}  {r.note}  [{r.source}]")
    return 0


def cmd_rigs(a) -> int:
    from topolux.core.rig import PRESETS

    for p in PRESETS.values():
        kind = "rig" if p.rigid else "gimbal"
        cams = ", ".join(n for n, *_ in p.sensors) if p.rigid else "one camera"
        print(f"{p.name:22s} {kind:7s} {p.description} ({cams})")
    return 0


def format_times(times: dict[str, float], wall: float) -> str:
    """Time per step that ran, slowest first, and the total; steps may overlap, so they can add up to more."""
    if not times:
        return f"total      {wall:.1f} s (all steps up to date)"
    lines = [f"{n:10s} {s:8.1f} s" for n, s in sorted(times.items(), key=lambda kv: -kv[1])]
    lines.append(f"{'total':10s} {wall:8.1f} s")
    return "\n".join(lines)


def cmd_bench_dense(a) -> int:
    from topolux.api import Project
    from topolux.dense.bench import bench_dense, format_rows

    project = Project(_config_path(a.config))
    presets = [p.strip() for p in a.presets.split(",") if p.strip()]
    bad = [p for p in presets if p not in ("fast", "balanced", "quality")]
    if bad:
        print(f"unknown preset: {', '.join(bad)} (use fast, balanced, quality)", file=sys.stderr)
        return 2
    rows = bench_dense(project, presets, a.views)
    print(format_rows(rows))
    print("est. min: PatchMatch time for the whole block from the time per depth map; "
          "set [dense] preset = \"...\" in topolux.toml to use one")
    return 0


def cmd_status(a) -> int:
    from topolux.api import Project

    rows = Project(_config_path(a.config)).status()
    for r in rows:
        state = "done" if r["done"] else ("off" if not r["enabled"] else "todo")
        secs = f"{r['seconds']:.1f} s" if r["seconds"] is not None else ""
        print(f"{r['stage']:10s} {state:5s} {secs}")
    return 0


def cmd_volume(a) -> int:
    import json

    from topolux.api import Project

    def path_or_name(v):
        return v if v is None or str(v).lower() in ("dsm", "dtm") else Path(v).resolve()

    base = a.base
    if a.base_z is not None and base == "triangulated":
        base = "fixed"
    if a.base_surface is not None and base == "triangulated":
        base = "surface"
    rows = Project(_config_path(a.config)).volume(
        Path(a.polygons).resolve(), path_or_name(a.surface), base, base_z=a.base_z,
        base_surface=path_or_name(a.base_surface), use_polygon_z=a.polygon_z, sigma=a.sigma)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
    for r in rows:
        level = f" at {r['base_height_m']:.3f} m" if r["base_height_m"] is not None else ""
        print(f"{r['polygon']}: base {r['base']}{level}")
        print(f"  area      {r['area_m2']:12.2f} m2")
        print(f"  cut       {r['cut_m3']:12.2f} m3")
        print(f"  fill      {r['fill_m3']:12.2f} m3")
        print(f"  net       {r['net_m3']:12.2f} m3  (+/- {r['uncertainty_m3']:.2f} m3)")
        if r["void_area_m2"] > 0:
            print(f"  no data   {r['void_area_m2']:12.2f} m2 filled from the edges")
    return 0


def cmd_compare(a) -> int:
    from topolux.measure.compare import CompareSettings, compare

    cloud = Path(a.cloud).resolve() if a.cloud else None
    if cloud is None:
        from topolux.api import Project

        outs = Project(_config_path(a.config)).outputs()
        cloud = outs.get("dense_cloud") or outs.get("dense_las")
        if cloud is None:
            raise ValueError("this project has no dense cloud yet; run it or give one with --cloud")
    st = CompareSettings(method=a.method, max_distance=a.max_distance, normal_radius=a.normal_radius,
                         cylinder_radius=a.cylinder_radius, core_spacing=a.core_spacing,
                         registration_error=a.registration_error)
    s = compare(cloud, Path(a.reference).resolve(), a.out, st)
    label = "distance to the nearest reference point" if a.method == "c2c" else "M3C2 distance (signed)"
    print(f"{cloud.name} against {Path(a.reference).name}: {label}")
    if not s.get("count"):
        print("  no point of the cloud is within the maximum distance of the reference")
        return 1
    print(f"  values     {s['count']:12d}   (without a value: {s['without_value']})")
    for k, name in (("mean", "mean"), ("median", "median"), ("std", "std. dev."), ("rms", "RMS"),
                    ("p5", "5 %"), ("p95", "95 %"), ("min", "min"), ("max", "max")):
        print(f"  {name:<10} {s[k]:12.4f} m")
    if a.method == "m3c2":
        print(f"  significant  {100 * s['significant_share']:.1f} % of the core points (95 % level of detection)")
    print(f"  written to {s['output']}")
    return 0


def cmd_tiles(a) -> int:
    from topolux.export import web

    mesh, cloud, crs = a.mesh, a.cloud, a.crs
    out = Path(a.out) if a.out else None
    if not (mesh or cloud):
        from topolux.api import Project
        from topolux.core.model import Reconstruction

        prj = Project(_config_path(a.config))
        outs = prj.outputs()
        mesh = outs.get("mesh")
        cloud = outs.get("classified_las") or outs.get("dense_las")
        if crs is None and outs.get("oriented"):
            crs = Reconstruction.load(outs["oriented"]).frame.crs
        if not (mesh or cloud):
            raise ValueError("this project has no mesh or point cloud yet; run it or give files with --mesh, --cloud")
        out = out or prj.config.workdir / "web3d"
    out = out or Path(mesh or cloud).parent / "web3d"
    say = None if a.quiet else (lambda f, msg="": print(f"\r{msg:60s}", end="", file=sys.stderr, flush=True))
    s = web.export(out, crs, mesh_path=mesh, cloud_path=cloud, glb=not a.no_glb, mesh=not a.no_mesh_tiles,
                   cloud=not a.no_cloud_tiles, faces_per_tile=a.faces_per_tile, page_size=a.page_size,
                   jpeg_quality=a.jpeg_quality, progress=say)
    if say:
        print(file=sys.stderr)
    if "glb" in s:
        print(f"GLB          {out / s['glb']['file']}  ({s['glb']['faces']} faces, {s['glb']['mb']} MB)")
    if "mesh" in s:
        m = s["mesh"]
        print(f"mesh tiles   {out / 'mesh' / 'tileset.json'}  ({m['tiles']} tiles, {m['levels']} levels)")
    if "cloud" in s:
        c = s["cloud"]
        print(f"point tiles  {out / 'cloud' / 'tileset.json'}  ({c['tiles']} tiles, {c['points']} points)")
    if s.get("tilesets"):
        print("no 3D Tiles: give the coordinate system with --crs")
    return 0


def cmd_check(a) -> int:
    from topolux.api import Project

    prj = Project(_config_path(a.config))
    say = None if a.quiet else (lambda f, msg: print(f"\r{msg:60s}", end="", file=sys.stderr, flush=True))
    r = prj.check(progress=say, threads=a.threads or 0)
    if say:
        print(file=sys.stderr)
    out = Path(a.json) if a.json else prj.config.workdir / "check" / "check.json"
    r.save(out)
    s = r.summary
    print(f"photos     {s.get('photos', 0)} ({s.get('excluded', 0)} left out)")
    if s.get("gsd_m"):
        print(f"GSD        {100 * s['gsd_m']:.2f} cm at {s.get('flight_height_m', 0):.1f} m above take-off")
    if s.get("forward_overlap") is not None:
        side = s.get("side_overlap")
        side = f"{100 * side:.0f} %" if side is not None else "-"
        print(f"overlap    forward {100 * s['forward_overlap']:.0f} %, side {side} (median, estimated)")
    for n in r.notes:
        print(f"note       {n.text()}")
    shown = [p for p in r.photos if p.issues and (a.all or p.flagged)]
    print(f"warnings   {sum(p.flagged for p in r.photos)} photo(s)")
    for p in shown:
        mark = " (left out)" if p.excluded else ""
        for k, i in enumerate(p.issues):
            print(f"  {p.name if k == 0 else '':32s} {i.text()}{mark if k == 0 else ''}")
    print(f"details    {out}")
    if a.exclude:
        flagged = [p.name for p in r.photos if p.flagged]
        new = prj.exclude(flagged)
        print(f"left out   {len(new)} photo(s), written to {prj.path}")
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
                     ("pycolmap", "SfM when no COLMAP program is installed"),
                     ("osgeo.gdal", "optional, Cloud Optimized GeoTIFF")):
        try:
            m = __import__(mod, fromlist=["__version__"])
            print(f"{mod:10s} {getattr(m, '__version__', 'found')}")
        except ImportError:
            print(f"{mod:10s} missing ({why})")
    if not _doctor_colmap(a.colmap):
        ok = False
    _doctor_pride()
    found = shutil.which("rnx2rtkp")
    print(f"{'rnx2rtkp':10s} {found or 'not found'} (optional; RTKLIB, for gnss.solver = \"rtklib\")")
    from topolux.splat.engines import available

    can, why = available()
    print(f"gsplat     {why if can else 'not ready: ' + why} (for Gaussian splatting)")
    from topolux.dense.cuda import gpu_status

    print(f"cuda sgm   {gpu_status()} (dense.sgm_matcher)")
    return 0 if ok else 1


def _doctor_colmap(configured: str) -> bool:
    from topolux.sfm import install, locate
    from topolux.sfm.colmap import ColmapRunner

    loc = locate.find_colmap(configured)
    pyc = locate.pycolmap_version()
    pad = " " * 11
    if loc is None:
        if pyc:
            print(f"colmap     no COLMAP program; SfM runs through pycolmap {pyc} on the CPU, "
                  "dense falls back to the sparse cloud")
        else:
            print("colmap     not found, and pycolmap is not installed: SfM cannot run")
        if install.can_download():
            print(f"{pad}for GPU matching and dense matching: topolux setup colmap")
        else:
            print(f"{pad}for dense matching with an NVIDIA GPU, {install.manual_hint()}")
        return pyc is not None
    r = ColmapRunner(loc.path)
    try:
        head = r.help().strip().splitlines()[0] if r.help().strip() else "found"
    except Exception as exc:  # noqa: BLE001
        print(f"colmap     {loc.path} ({loc.describe()}) does not run: {exc}")
        return pyc is not None
    if r.gpu_usable():
        cuda = "with CUDA and an NVIDIA GPU"
    elif r.has_cuda():
        cuda = "with CUDA but no NVIDIA GPU found (dense falls back to the sparse cloud)"
    else:
        cuda = "without CUDA (dense falls back to the sparse cloud)"
    print(f"colmap     {loc.path} ({loc.describe()}): {head}; {cuda}")
    if not r.has_cuda() and install.can_download():
        from topolux.sfm.colmap import nvidia_gpu_count

        if nvidia_gpu_count() > 0:
            print(f"{pad}this computer has an NVIDIA GPU: topolux setup colmap --cuda --force gets the CUDA build")
    return True


def _doctor_pride() -> None:
    from topolux.gnss import install

    cmd = install.find_pride()
    pad = " " * 11
    if cmd is None:
        print("pdp3       not found (PRIDE PPP-AR, for raw GNSS data; installs itself on first use)")
        if not install.can_download():
            print(f"{pad}{install.manual_hint()}")
        return
    where = {"topolux": "downloaded by Topolux", "path": "on the PATH"}.get(cmd.source, cmd.source)
    try:
        head = install.check_runs(cmd)
    except install.InstallError as exc:
        print(f"pdp3       {cmd.prefix[-1]} ({where}) does not run: {exc}")
        return
    rec = install.installed_record() if cmd.source == "topolux" else None
    version = f"PRIDE PPP-AR {rec['version']}, " if rec else ""
    print(f"pdp3       {cmd.prefix[-1]} ({where}): {version}{head}")


def cmd_setup(a) -> int:
    if a.what == "pride":
        return _setup_pride(a)
    if a.what == "splat":
        return _setup_splat(a)
    from topolux.sfm import install, locate

    if a.remove:
        print("removed the COLMAP that Topolux downloaded" if install.remove_colmap() else "nothing to remove")
        return 0
    loc = locate.find_colmap(a.colmap)
    if not install.can_download():
        if loc:
            print(f"COLMAP is ready: {loc.path} ({loc.describe()})")
            return 0
        pyc = locate.pycolmap_version()
        print("No COLMAP program found." + (f" SfM runs through pycolmap {pyc} meanwhile." if pyc else ""))
        print(f"For the full COLMAP, {install.manual_hint()}.")
        return 0 if pyc else 1
    if loc and not a.force:
        print(f"COLMAP is ready: {loc.path} ({loc.describe()}); use --force to download the official build anyway")
        return 0
    cuda = {"yes": True, "no": False}.get(a.cuda)
    rec = install.install_colmap(cuda=cuda, version=a.version, progress=_ProgressBar("COLMAP"), force=a.force)
    print(f"COLMAP {rec['version']} ({'CUDA' if rec['variant'] == 'cuda' else 'no CUDA'}) is ready: {rec['exe']}")
    return 0


def _setup_pride(a) -> int:
    from topolux.gnss import install

    if a.remove:
        print("removed the PRIDE PPP-AR that Topolux downloaded" if install.remove_pride() else "nothing to remove")
        return 0
    cmd = install.find_pride()
    if cmd is not None and not a.force:
        print(f"PRIDE PPP-AR is ready: {cmd.prefix[-1]}; use --force to download Topolux's build anyway")
        return 0
    if not install.can_download():
        print(f"Topolux has no PRIDE PPP-AR build for this computer; {install.manual_hint()}.")
        return 1
    try:
        rec = install.install_pride(progress=_ProgressBar("PRIDE PPP-AR"), force=a.force)
    except install.InstallError as exc:
        print(f"PRIDE PPP-AR could not be installed: {exc}", file=sys.stderr)
        return 1
    print(f"PRIDE PPP-AR {rec['version']} is ready: {rec['folder']}")
    return 0


def _setup_splat(a) -> int:
    from topolux.sfm.install import InstallError
    from topolux.splat import install
    from topolux.splat.engines import in_process

    if a.remove:
        print("removed the splatting Python of Topolux" if install.remove_runtime() else "nothing to remove")
        return 0
    if in_process() and not a.force:
        print("PyTorch and gsplat are installed in this Python; use --force to install Topolux's own copy anyway")
        return 0
    rt = install.find_runtime()
    if rt is not None and install.up_to_date(rt.record) and not a.force:
        print(f"Gaussian splatting is ready: {rt.describe()} in {rt.record['folder']}")
        return 0
    bar = _ProgressBar("download")

    def status(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    try:
        rec = install.install_runtime(progress=bar, status=status, force=a.force)
    except InstallError as exc:
        print(f"Gaussian splatting could not be set up: {exc}", file=sys.stderr)
        return 1
    print(f"Gaussian splatting is ready: {rec['check'] or rec['folder']} ({rec['gpu']})")
    return 0


class _ProgressBar:
    """Download progress on one terminal line."""

    def __init__(self, label: str):
        self.label = label
        self.last = -1

    def __call__(self, done: int, total: int | None) -> None:
        if total:
            pct = int(100 * done / total)
            if pct == self.last:
                return
            self.last = pct
            bar = "#" * (pct // 4)
            line = f"\r{self.label} [{bar:<25s}] {pct:3d} %  {done / 1e6:.0f}/{total / 1e6:.0f} MB"
        else:
            line = f"\r{self.label} {done / 1e6:.0f} MB"
        sys.stderr.write(line)
        if total and done >= total:
            sys.stderr.write("\n")
        sys.stderr.flush()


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
    rig = a.rig or ""
    size = a.image_size or ("800x600" if rig else "1200x900")
    try:
        w, h = (int(x) for x in size.lower().split("x"))
    except ValueError:
        print(f"--image-size wants WIDTHxHEIGHT, not {size!r}")
        return 2
    base = SampleSpec()
    extra = dict(flight_height=40.0, buildings=30, rig=rig, high_nadir=a.high_nadir or 0.0) if rig else {}
    if a.high_nadir and not rig:
        print("--high-nadir adds a second flight to the --rig sample; use it with --rig")
        return 2
    if a.high_nadir and a.high_nadir <= 40.0:
        print("--high-nadir wants a height above the oblique flight (40 m), e.g. 100")
        return 2
    # keep the field of view and the overlaps when the image size changes
    spec = SampleSpec(nx=a.strips or (3 if rig else 5), ny=a.images_per_strip or (4 if rig else 5), seed=a.seed,
                      width=w, height=h, focal_px=base.focal_px * w / base.width,
                      rolling_shutter=a.rolling_shutter, **extra)
    if rig:
        from topolux.core.rig import PRESETS

        if rig not in PRESETS or not PRESETS[rig].rigid:
            print(f"--rig wants a camera rig such as oblique-5x45, not {rig!r} (see topolux rigs)")
            return 2
    sample = make_sample(root, spec, threads=a.threads or 0,
                         progress=None if a.quiet else (lambda f: print(f"\rrendering {round(f * 100)} %", end="")))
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
    s.add_argument("--more-images", action="append", metavar="FOLDER",
                   help="another photo folder, e.g. a second flight (repeatable)")
    s.add_argument("--recursive", action="store_true", help="also take the photos in sub folders")
    s.add_argument("--workdir", default="topolux_out")
    s.add_argument("--crs", help="target CRS, e.g. EPSG:5254 (default: UTM zone of the area)")
    s.add_argument("--positions", help="camera positions or trajectory file (default: image EXIF)")
    s.add_argument("--control", help="control points file (name, x, y, z[, role])")
    s.add_argument("--observations", help="control point image measurements (point, image, u, v)")
    s.add_argument("--name")
    s.add_argument("--mode", choices=["aerial", "closerange"], default=None,
                   help="closerange: any camera, buildings and objects, photos or video, full 3D mesh "
                        "(default: aerial, or that of the scenario)")
    s.add_argument("--scenario", metavar="NAME",
                   help="set the project up for a kind of work: a built-in or saved scenario, or a scenario "
                        "file (topolux scenarios list)")
    s.add_argument("--video", action="append", help="video file for key frames (closerange; repeatable)")
    s.add_argument("--masks", help="mask folder (closerange): <image>.png, black = ignore")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("scenarios", help="ready project setups: list, show, import or save scenarios")
    s.add_argument("action", nargs="?", default="list", choices=["list", "show", "import", "save", "folder"],
                   help="list (default); show NAME prints its TOML; import FILE adds a scenario file; "
                        "save PROJECT --title T makes one from a project; folder prints where they are kept")
    s.add_argument("name", nargs="?", help="scenario key or name (show), file (import), project (save)")
    s.add_argument("--title", help="name of the new scenario (save)")
    s.add_argument("--summary", help="one line on what it is for (save)")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=cmd_scenarios)

    s = sub.add_parser("frames", help="save the key frames of videos as photos")
    s.add_argument("videos", nargs="+")
    s.add_argument("-o", "--output", default="frames", help="output folder")
    s.add_argument("--max-fps", type=float, default=4.0, help="frames per second examined")
    s.add_argument("--advance", type=float, default=0.2, help="motion between key frames, fraction of the width")
    s.add_argument("--max-frames", type=int, default=0, help="per video; 0 = no limit")
    s.add_argument("--focal-35mm", type=float, help="35 mm equivalent focal length when the video has none")
    s.add_argument("--max-size", type=int, default=0, help="longest side of the frames; 0 = full size")
    s.set_defaults(func=cmd_frames)

    s = sub.add_parser("run", help="run the pipeline (finished stages are skipped)")
    s.add_argument("stages", nargs="*", help="stages to run with their inputs (default: all)")
    s.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
    s.add_argument("--until", help="stop after this stage")
    s.add_argument("--force", nargs="+", metavar="STAGE", help="rerun these stages, or 'all'")
    s.add_argument("--threads", type=int)
    s.add_argument("--no-native", action="store_true", help="use the NumPy kernels")
    s.add_argument("--rolling-shutter", choices=("auto", "on", "off"),
                   help="rolling shutter correction (default: [adjust] rolling_shutter, auto)")
    s.add_argument("--readout-ms", type=float, help="sensor readout time in ms (overrides the camera table)")
    s.add_argument("--rig", choices=("auto", "on", "off"),
                   help="multi-camera rig: shared camera constants per frame (default: [rig] mode, auto)")
    s.add_argument("--rig-preset", help="rig or oblique preset (see topolux rigs)")
    s.add_argument("--no-pause", action="store_true",
                   help="do not stop after the alignment when the control points are not marked yet")
    s.add_argument("--max-memory", type=float, metavar="GB",
                   help="memory the run may use (default: [compute] max_memory_gb, 0 = 75 %% of the RAM)")
    s.add_argument("--split", choices=("auto", "off"),
                   help="run a block that needs more memory in parts (default: [compute] split, auto)")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("rigs", help="list the ready-made camera rigs and oblique presets")
    s.set_defaults(func=cmd_rigs)

    s = sub.add_parser("shutter", help="list the cameras with a known shutter type and readout time")
    s.add_argument("camera", nargs="?", help="EXIF model to look up, for example FC330")
    s.set_defaults(func=cmd_shutter)

    s = sub.add_parser("status", help="show which stages are done")
    s.add_argument("-c", "--config", default=".")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("volume", help="cut and fill volume inside polygons (stockpiles, pits)")
    s.add_argument("polygons", help="polygon file: GeoPackage, GeoJSON, KML/KMZ or DXF")
    s.add_argument("-c", "--config", default=".")
    s.add_argument("--surface", default="dsm", help="dsm, dtm or a height GeoTIFF (default dsm)")
    s.add_argument("--base", default="triangulated", choices=["triangulated", "lowest", "mean", "fixed", "surface"],
                   help="base: surface through the polygon vertices (default), lowest or mean boundary height, "
                        "a fixed height, or a second surface")
    s.add_argument("--base-z", type=float, help="height of the base plane (base fixed)")
    s.add_argument("--base-surface", help="second surface for base surface: dsm, dtm or a GeoTIFF of another date")
    s.add_argument("--polygon-z", action="store_true", help="take the base heights from the polygon file")
    s.add_argument("--sigma", type=float, help="height accuracy of the surface in m (default: its cell size)")
    s.add_argument("--out", help="also write the results to this JSON file")
    s.set_defaults(func=cmd_volume)

    from topolux.cli.measure import add_parser as add_measure

    add_measure(sub)

    from topolux.cli.vector import add_parser as add_vector

    add_vector(sub)

    from topolux.cli.draw import add_parser as add_draw

    add_draw(sub)

    from topolux.cli.extract import add_parser as add_extract

    add_extract(sub)

    from topolux.cli.seams import add_parser as add_seams

    add_seams(sub)

    s = sub.add_parser("compare", help="distances from a point cloud to a reference cloud (C2C or M3C2)")
    s.add_argument("reference", help="reference cloud: LAS, LAZ or PLY (for example a laser scan)")
    s.add_argument("--cloud", help="cloud to compare (default: the project's dense cloud)")
    s.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
    s.add_argument("--method", choices=["c2c", "m3c2"], default="c2c",
                   help="c2c: nearest point; m3c2: signed, along local normals, with a level of detection")
    s.add_argument("--max-distance", type=float, default=5.0,
                   help="metres; farther points get no value (M3C2: half length of the cylinder)")
    s.add_argument("--normal-radius", type=float, default=0.0, help="M3C2 normal scale in m (default 4 x spacing)")
    s.add_argument("--cylinder-radius", type=float, default=0.0, help="M3C2 cylinder radius in m (default 2 x spacing)")
    s.add_argument("--core-spacing", type=float, default=0.0, help="M3C2 core point spacing in m (default: radius)")
    s.add_argument("--registration-error", type=float, default=0.0,
                   help="M3C2: registration error in m added to the level of detection")
    s.add_argument("--out", help="output folder (default: next to the cloud)")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("tiles", help="glTF (GLB) and 3D Tiles of a mesh and a point cloud for web and 3D viewers")
    s.add_argument("--mesh", help="OBJ mesh (default: the project's mesh)")
    s.add_argument("--cloud", help="LAS or LAZ point cloud (default: the project's point cloud)")
    s.add_argument("--crs", help="coordinate system of the files, e.g. EPSG:5256 (default: the project's)")
    s.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
    s.add_argument("--out", help="output folder (default: web3d in the project's output folder, or next to the files)")
    s.add_argument("--faces-per-tile", type=int, default=50_000, help="mesh faces per tile (default 50000)")
    s.add_argument("--page-size", type=int, default=2048, help="largest texture of a tile in px (default 2048)")
    s.add_argument("--jpeg-quality", type=int, default=85, help="JPEG quality of the tile textures (default 85)")
    s.add_argument("--no-glb", action="store_true", help="no single GLB file of the mesh")
    s.add_argument("--no-mesh-tiles", action="store_true", help="no 3D Tiles of the mesh")
    s.add_argument("--no-cloud-tiles", action="store_true", help="no 3D Tiles of the point cloud")
    s.add_argument("-q", "--quiet", action="store_true", help="no progress line")
    s.set_defaults(func=cmd_tiles)

    s = sub.add_parser("check", help="check the photos before processing: blur, exposure, copies, GPS, overlap")
    s.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
    s.add_argument("--json", help="write the full results here (default: <workdir>/check/check.json)")
    s.add_argument("--all", action="store_true", help="also list notes that are not warnings (pauses, other cameras)")
    s.add_argument("--exclude", action="store_true",
                   help="leave every photo with a warning out of processing ([project] exclude)")
    s.add_argument("--threads", type=int)
    s.set_defaults(func=cmd_check)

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

    s = sub.add_parser("bench-dense", help="time the dense presets on a few images of a project")
    s.add_argument("-c", "--config", default=".", help="project file or folder (default: .)")
    s.add_argument("--presets", default="fast,balanced,quality", help="comma separated (default: all three)")
    s.add_argument("--views", type=int, default=6, help="depth maps to time per preset (default 6)")
    s.set_defaults(func=cmd_bench_dense)

    s = sub.add_parser("plugins", help="list registered plugins")
    s.set_defaults(func=cmd_plugins)

    s = sub.add_parser("gui", help="open the desktop interface (needs PySide6)")
    s.add_argument("project", nargs="?", help="project file or folder to open")
    s.set_defaults(func=cmd_gui)

    s = sub.add_parser("sample", help="render a small synthetic drone survey to try Topolux on")
    s.add_argument("directory", nargs="?", default="topolux_sample")
    s.add_argument("--strips", type=int, help="flight lines (default 5, with --rig 3)")
    s.add_argument("--images-per-strip", type=int, help="default 5, with --rig 4")
    s.add_argument("--image-size", help="WIDTHxHEIGHT in pixels (default 1200x900, with --rig 800x600)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--rolling-shutter", action="store_true",
                   help="photos taken in flight by a rolling shutter camera (DJI FC330, 33 ms readout)")
    s.add_argument("--rig", nargs="?", const="oblique-5x45", metavar="PRESET",
                   help="five-camera oblique head over a small town (default preset oblique-5x45)")
    s.add_argument("--high-nadir", type=float, metavar="HEIGHT",
                   help="with --rig: a second, nadir-only flight at this height in metres (e.g. 100)")
    s.add_argument("--threads", type=int)
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=cmd_sample)

    s = sub.add_parser("doctor", help="check the installation and COLMAP")
    s.add_argument("--colmap", default="colmap", help="COLMAP program or folder to check (default: search)")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("setup", help="download COLMAP (Windows), PRIDE PPP-AR or PyTorch and gsplat for "
                                     "Gaussian splatting, or show how to get them")
    s.add_argument("what", nargs="?", default="colmap", choices=["colmap", "pride", "splat"])
    s.add_argument("--cuda", choices=["auto", "yes", "no"], default="auto",
                   help="CUDA build: auto picks it when an NVIDIA GPU is present")
    s.add_argument("--version", help="COLMAP release, for example 4.2.1 (default: the newest)")
    s.add_argument("--force", action="store_true", help="download even when one is already found")
    s.add_argument("--remove", action="store_true", help="delete the copy that Topolux downloaded")
    s.add_argument("--colmap", default="colmap", help=argparse.SUPPRESS)
    s.set_defaults(func=cmd_setup)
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
