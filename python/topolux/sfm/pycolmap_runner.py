"""Run COLMAP steps through pycolmap, the Python build of COLMAP.

:class:`PycolmapRunner` answers the same calls as
:class:`~topolux.sfm.colmap.ColmapRunner` (``runner("feature_extractor",
{...}, {...})``), so the COLMAP engine, the dense engine and Poisson
meshing work unchanged with either. pycolmap installs with Topolux from
PyPI, so SfM works right after ``pip install topolux`` with no separate
COLMAP program. The PyPI builds of pycolmap run on the CPU; dense
matching (PatchMatch) needs a CUDA build of COLMAP.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from topolux.core.events import report_progress
from topolux.sfm.colmap import ColmapError, nvidia_gpu_count

log = logging.getLogger(__name__)

# options each step understands, in COLMAP command-line names
_OPTIONS = {
    "feature_extractor": ("ImageReader.camera_model", "ImageReader.single_camera", "ImageReader.camera_params",
                          "ImageReader.mask_path",
                          "FeatureExtraction.max_image_size", "SiftExtraction.max_num_features",
                          "FeatureExtraction.use_gpu", "FeatureExtraction.num_threads"),
    "matches_importer": ("FeatureMatching.use_gpu", "FeatureMatching.num_threads"),
    "mapper": ("Mapper.num_threads",),
    "global_mapper": ("GlobalMapper.num_threads",),
    "model_converter": (),
    "image_undistorter": ("max_image_size",),
    "patch_match_stereo": tuple(f"PatchMatchStereo.{k}" for k in (
        "geom_consistency", "max_image_size", "num_iterations", "window_radius", "window_step", "num_samples",
        "gpu_index", "allow_missing_files", "cache_size", "filter", "filter_min_num_consistent")),
    "stereo_fusion": ("StereoFusion.min_num_pixels", "StereoFusion.num_threads"),
    "poisson_mesher": ("PoissonMeshing.depth", "PoissonMeshing.trim", "PoissonMeshing.num_threads"),
}


def available() -> bool:
    try:
        import pycolmap  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


class PycolmapRunner:
    """Drop-in stand-in for :class:`~topolux.sfm.colmap.ColmapRunner` built on pycolmap."""

    exe = "pycolmap"

    def __init__(self, log_path: Path | None = None, gpus: Callable[[], int] | None = None, module=None):
        if module is None:
            import pycolmap as module
        self.pc = module
        self.log_path = Path(log_path) if log_path else None
        self._gpus = gpus or nvidia_gpu_count

    # -- the ColmapRunner interface ------------------------------------------------
    def help(self, cmd: str = "") -> str:
        if not cmd:
            cuda = "with CUDA" if self.has_cuda() else "without CUDA"
            return f"pycolmap {getattr(self.pc, '__version__', '')} ({cuda})\n"
        return "\n".join(f"  --{o}" for o in _OPTIONS.get(cmd, ())) + "\n"

    def options(self, cmd: str) -> set[str]:
        return set(_OPTIONS.get(cmd, ()))

    def has_command(self, cmd: str) -> bool:
        return cmd in _OPTIONS

    def pick(self, cmd: str, *names: str) -> str | None:
        opts = self.options(cmd)
        for n in names:
            if n in opts:
                return n
        return None

    def has_cuda(self) -> bool:
        return bool(getattr(self.pc, "has_cuda", False))

    def gpu_usable(self) -> bool:
        return self.has_cuda() and self._gpus() > 0

    def __call__(self, cmd: str, required: dict[str, object], optional: dict[tuple[str, ...], object] | None = None,
                 extra: dict[str, object] | None = None, span: tuple[float, float] = (0.0, 1.0),
                 passes: int | None = None) -> None:
        if cmd not in _OPTIONS:
            raise ColmapError(f"pycolmap cannot run the COLMAP step {cmd!r}; install the COLMAP program")
        opts: dict[str, object] = {}
        for names, v in (optional or {}).items():
            name = self.pick(cmd, *names)
            if v is not None and name is not None:
                opts[name] = v
        log.info("pycolmap %s", cmd)
        report_progress(span[0], f"COLMAP {cmd}")
        self._cmd = cmd
        if self.log_path:
            with open(self.log_path, "a") as fh:
                fh.write(f"\n# pycolmap {cmd} {dict(required)} {opts} {dict(extra or {})}\n")
        handler = getattr(self, "_" + cmd)
        started = time.monotonic()
        self._run_cancellable(lambda token: handler(required, opts, dict(extra or {}), token))
        report_progress(span[1], f"COLMAP {cmd} done")
        log.info("pycolmap %s done in %.0f s", cmd, time.monotonic() - started)

    # -- running with cancel support ------------------------------------------------
    def _run_cancellable(self, fn: Callable[[object], object]) -> None:
        token = self.pc.CancellationToken() if hasattr(self.pc, "CancellationToken") else None
        box: dict[str, BaseException] = {}

        def work():
            try:
                fn(token)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
                box["error"] = exc

        t = threading.Thread(target=work, name="pycolmap", daemon=True)
        t.start()
        started = time.monotonic()
        try:
            while t.is_alive():
                t.join(0.5)
                mins = int(time.monotonic() - started) // 60
                # raises Cancelled after a cancel request
                report_progress(None, f"COLMAP {getattr(self, '_cmd', '')} ({mins} min)" if mins else "")
        except BaseException:
            if token is not None:
                token.cancel()
            t.join()
            raise
        if "error" in box:
            err = box["error"]
            raise ColmapError(f"pycolmap failed: {err}") from err

    @staticmethod
    def _with_token(kwargs: dict, token) -> dict:
        if token is not None:
            kwargs["cancellation_token"] = token
        return kwargs

    # -- steps --------------------------------------------------------------------------
    def _device(self, use_gpu) -> object:
        return self.pc.Device.cuda if use_gpu and self.has_cuda() else self.pc.Device.cpu

    def _feature_extractor(self, req, opts, extra, token):
        pc = self.pc
        names = []
        if req.get("image_list_path"):
            names = [ln.strip() for ln in Path(req["image_list_path"]).read_text().splitlines() if ln.strip()]
        reader = pc.ImageReaderOptions()
        if "ImageReader.camera_model" in opts:
            reader.camera_model = str(opts["ImageReader.camera_model"])
        if opts.get("ImageReader.camera_params"):
            reader.camera_params = str(opts["ImageReader.camera_params"])
        if opts.get("ImageReader.mask_path"):
            reader.mask_path = str(opts["ImageReader.mask_path"])
        ext = pc.FeatureExtractionOptions()
        for key, attr in (("FeatureExtraction.max_image_size", "max_image_size"),
                          ("FeatureExtraction.num_threads", "num_threads")):
            if key in opts:
                setattr(ext, attr, int(opts[key]))
        ext.use_gpu = bool(opts.get("FeatureExtraction.use_gpu", False)) and self.has_cuda()
        if "SiftExtraction.max_num_features" in opts:
            ext.sift.max_num_features = int(opts["SiftExtraction.max_num_features"])
        _apply_extra(extra, {"ImageReader": reader, "FeatureExtraction": ext, "SiftExtraction": ext.sift})
        mode = pc.CameraMode.SINGLE if opts.get("ImageReader.single_camera") else pc.CameraMode.AUTO
        pc.extract_features(**self._with_token(dict(
            database_path=str(req["database_path"]), image_path=str(req["image_path"]), image_names=names,
            camera_mode=mode, reader_options=reader, extraction_options=ext,
            device=self._device(ext.use_gpu)), token))

    def _matches_importer(self, req, opts, extra, token):
        pc = self.pc
        if str(req.get("match_type", "pairs")) != "pairs":
            raise ColmapError("pycolmap runs matches_importer only with match_type = pairs")
        match = pc.FeatureMatchingOptions()
        if "FeatureMatching.num_threads" in opts:
            match.num_threads = int(opts["FeatureMatching.num_threads"])
        match.use_gpu = bool(opts.get("FeatureMatching.use_gpu", False)) and self.has_cuda()
        pairing = pc.ImportedPairingOptions()
        pairing.match_list_path = str(req["match_list_path"])
        verify = pc.TwoViewGeometryOptions()
        _apply_extra(extra, {"FeatureMatching": match, "SiftMatching": match.sift, "TwoViewGeometry": verify})
        pc.match_image_pairs(**self._with_token(dict(
            database_path=str(req["database_path"]), matching_options=match, pairing_options=pairing,
            verification_options=verify, device=self._device(match.use_gpu)), token))

    def _mapper(self, req, opts, extra, token):
        pc = self.pc
        o = pc.IncrementalPipelineOptions()
        if "Mapper.num_threads" in opts:
            o.num_threads = int(opts["Mapper.num_threads"])
        _apply_extra(extra, {"Mapper": o})
        out = Path(req["output_path"])
        models = pc.incremental_mapping(**self._with_token(dict(
            database_path=str(req["database_path"]), image_path=str(req["image_path"]), output_path=str(out),
            options=o), token))
        _write_models(models, out)

    def _global_mapper(self, req, opts, extra, token):
        pc = self.pc
        o = pc.GlobalPipelineOptions()
        if "GlobalMapper.num_threads" in opts:
            o.num_threads = int(opts["GlobalMapper.num_threads"])
        _apply_extra(extra, {"GlobalMapper": o})
        out = Path(req["output_path"])
        models = pc.global_mapping(database_path=str(req["database_path"]), image_path=str(req["image_path"]),
                                   output_path=str(out), options=o)
        _write_models(models, out)

    def _model_converter(self, req, opts, extra, token):
        rec = self.pc.Reconstruction(str(req["input_path"]))
        out = Path(req["output_path"])
        kind = str(req.get("output_type", "BIN")).upper()
        if kind == "TXT":
            out.mkdir(parents=True, exist_ok=True)
            rec.write_text(str(out))
        elif kind == "BIN":
            out.mkdir(parents=True, exist_ok=True)
            rec.write_binary(str(out))
        elif kind == "PLY":
            rec.export_PLY(str(out))
        else:
            raise ColmapError(f"pycolmap cannot convert a model to {kind}")

    def _image_undistorter(self, req, opts, extra, token):
        pc = self.pc
        u = pc.UndistortCameraOptions()
        if "max_image_size" in opts:
            u.max_image_size = int(opts["max_image_size"])
        pc.undistort_images(**self._with_token(dict(
            output_path=str(req["output_path"]), input_path=str(req["input_path"]),
            image_path=str(req["image_path"]), output_type=str(req.get("output_type", "COLMAP")),
            undistort_options=u), token))

    def _patch_match_stereo(self, req, opts, extra, token):
        pc = self.pc
        o = pc.PatchMatchOptions()
        for key, value in opts.items():
            attr = key.split(".", 1)[1]
            current = getattr(o, attr, None)
            setattr(o, attr, type(current)(value) if current is not None else value)
        _apply_extra(extra, {"PatchMatchStereo": o})
        pc.patch_match_stereo(**self._with_token(dict(
            workspace_path=str(req["workspace_path"]), workspace_format=str(req.get("workspace_format", "COLMAP")),
            options=o), token))

    def _stereo_fusion(self, req, opts, extra, token):
        pc = self.pc
        o = pc.StereoFusionOptions()
        if "StereoFusion.min_num_pixels" in opts:
            o.min_num_pixels = int(opts["StereoFusion.min_num_pixels"])
        if "StereoFusion.num_threads" in opts:
            o.num_threads = int(opts["StereoFusion.num_threads"])
        _apply_extra(extra, {"StereoFusion": o})
        rec = pc.stereo_fusion(**self._with_token(dict(
            output_path=str(req["output_path"]), workspace_path=str(req["workspace_path"]),
            workspace_format=str(req.get("workspace_format", "COLMAP")),
            input_type=str(req.get("input_type", "geometric")), options=o, output_type="PLY"), token))
        out = Path(req["output_path"])
        if not out.is_file() and rec is not None:
            rec.export_PLY(str(out))

    def _poisson_mesher(self, req, opts, extra, token):
        pc = self.pc
        o = pc.PoissonMeshingOptions()
        for key, attr, cast in (("PoissonMeshing.depth", "depth", int), ("PoissonMeshing.trim", "trim", float),
                                ("PoissonMeshing.num_threads", "num_threads", int)):
            if key in opts:
                setattr(o, attr, cast(opts[key]))
        _apply_extra(extra, {"PoissonMeshing": o})
        if sys.platform == "darwin" and o.num_threads != 1:
            # The macOS builds of pycolmap sometimes stop the whole program with "Failed to close
            # loop" from PoissonRecon when the surface is extracted on several threads (a few runs
            # in a hundred on the same cloud). One thread has not shown it, so macOS meshes on one.
            log.info("pycolmap Poisson meshing runs on one thread on macOS")
            o.num_threads = 1
        pc.poisson_meshing(input_path=str(req["input_path"]), output_path=str(req["output_path"]), options=o)


def _write_models(models: dict, out: Path) -> None:
    """Make sure every model is on disk as ``out/<index>/`` like the COLMAP program writes it."""
    for idx, rec in (models or {}).items():
        d = out / str(idx)
        if not any((d / f).exists() for f in ("images.bin", "images.txt")):
            d.mkdir(parents=True, exist_ok=True)
            rec.write(str(d))


def _apply_extra(extra: dict, targets: dict[str, object]) -> None:
    """Set ``sfm.extra_args`` options such as ``SiftExtraction.peak_threshold`` on pycolmap option objects."""
    for key, value in extra.items():
        prefix, _, attr = key.partition(".")
        obj = targets.get(prefix)
        if obj is not None and attr and not hasattr(obj, attr) and hasattr(obj, "mapper"):
            obj = obj.mapper  # Mapper.init_min_num_inliers lives on the inner mapper options
        if obj is None or not attr or not hasattr(obj, attr):
            log.warning("pycolmap: option %s is not known here and was skipped", key)
            continue
        current = getattr(obj, attr)
        try:
            if isinstance(current, bool):
                value = str(value).strip().lower() in ("1", "true", "yes", "on")
            elif isinstance(current, int):
                value = int(value)
            elif isinstance(current, float):
                value = float(value)
            setattr(obj, attr, value)
        except (TypeError, ValueError) as exc:
            log.warning("pycolmap: could not set %s = %r (%s)", key, value, exc)
