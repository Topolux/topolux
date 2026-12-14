"""Frames stage: key frames of the project videos become images of the project."""

from __future__ import annotations

import logging

from topolux.closerange.video import (
    VideoError,
    extract_keyframes,
    frames_folder,
    project_videos,
    safe_stem,
)
from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import STAGES
from topolux.stages._util import file_signature, write_json

log = logging.getLogger(__name__)


@STAGES.register("frames")
class FramesStage(BaseStage):
    name = "frames"
    version = "2"
    provides = ("frames",)
    config_sections = ("video",)

    def enabled(self, cfg) -> bool:
        return bool(project_videos(cfg))

    def input_signature(self, cfg):
        return [file_signature(*project_videos(cfg)), str(cfg.image_dir)]

    def run(self, ctx):
        cfg = ctx.config
        videos = project_videos(cfg)
        stems = [safe_stem(v).lower() for v in videos]
        if len(set(stems)) != len(stems):
            raise PipelineError("two videos have the same file name; rename one so their frames do not mix")
        rows = []
        for k, v in enumerate(videos):
            if not v.is_file():
                raise PipelineError(f"video {v} does not exist")

            def prog(f, msg, k=k):
                ctx.progress((k + f) / len(videos), msg)

            try:
                r = extract_keyframes(v, frames_folder(cfg, v), cfg.video, prog)
            except VideoError as exc:
                raise PipelineError(str(exc)) from exc
            if len(r.files) < 2:
                raise PipelineError(f"{v.name}: only {len(r.files)} key frame; move the camera more, or lower "
                                    "video.advance")
            rows.append({"video": str(v), "folder": str(r.folder), "frames": len(r.files),
                         "duration_s": round(r.info.duration, 2), "size": [r.info.width, r.info.height],
                         "focal_35mm": r.focal_35mm, "focal_source": r.focal_source,
                         "make": r.info.make, "model": r.info.model})
        out = ctx.stage_dir(self.name)
        path = write_json(out / "frames.json", rows)
        ctx.metrics[self.name] = {"videos": len(rows), "frames": sum(r["frames"] for r in rows),
                                  "focal_source": sorted({r["focal_source"] for r in rows})}
        return {"frames": path}
