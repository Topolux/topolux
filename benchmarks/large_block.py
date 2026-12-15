"""Large synthetic block: processing time and peak memory against the number of images.

    python benchmarks/large_block.py --lines 36 --per-line 32 --out /tmp/big      # 1152 images
    python benchmarks/large_block.py --lines 10 --per-line 10 --split off          # one block

Makes a synthetic survey (``topolux.sample``) with small images, runs it with the given memory
limit and split setting, and writes ``benchmark.json`` with the time of each step, the peak
memory of the process (and its child processes) and the size of the products.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import threading
import time
from pathlib import Path


def _peak_rss() -> int:
    """Peak resident memory of this process and its finished children, in bytes (Linux and macOS)."""
    scale = 1 if sys.platform == "darwin" else 1024
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale
    return max(own, kids)


class _Sampler(threading.Thread):
    """Current resident memory every second (Linux), to see which step peaks."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples: list[tuple[float, int, str]] = []
        self.step = ""
        self._stop = threading.Event()

    def run(self):
        t0 = time.perf_counter()
        while not self._stop.wait(1.0):
            try:
                rss = int(Path("/proc/self/statm").read_text().split()[1]) * resource.getpagesize()
            except OSError:
                return
            self.samples.append((time.perf_counter() - t0, rss, self.step))

    def stop(self):
        self._stop.set()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lines", type=int, default=10)
    ap.add_argument("--per-line", type=int, default=10)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--out", default="large_block")
    ap.add_argument("--split", choices=["auto", "off"], default="auto")
    ap.add_argument("--max-memory", type=float, default=0.0, help="GB, 0 = 75 %% of the memory")
    ap.add_argument("--images-per-submodel", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)

    from topolux.api import Project
    from topolux.sample import SampleSpec, make_sample

    root = Path(a.out)
    spec = SampleSpec(nx=a.lines, ny=a.per_line, width=a.width, height=a.height, focal_px=a.width * 1.17,
                      buildings=max(6, a.lines * a.per_line // 20))
    t0 = time.perf_counter()
    if not (root / "topolux.toml").exists():
        make_sample(root, spec, threads=a.threads)
    t_sample = time.perf_counter() - t0
    project = Project(root / "topolux.toml")
    cfg = project.config
    cfg.compute.split = a.split
    cfg.compute.max_memory_gb = a.max_memory
    cfg.compute.images_per_submodel = a.images_per_submodel
    cfg.compute.threads = a.threads
    cfg.report.enabled = False
    cfg.mesh.enabled = False
    sampler = _Sampler()
    sampler.start()
    times: dict[str, float] = {}

    def on_event(ev):
        if ev.kind == "stage_start":
            sampler.step = ev.stage
        if ev.kind == "stage_done" and "seconds" in ev.data:
            times[ev.stage] = float(ev.data["seconds"])

    t0 = time.perf_counter()
    result = project.run(on_event=on_event)
    wall = time.perf_counter() - t0
    sampler.stop()
    per_step: dict[str, int] = {}
    for _, rss, step in sampler.samples:
        per_step[step] = max(per_step.get(step, 0), rss)
    report = {
        "images": a.lines * a.per_line, "image_size": [a.width, a.height], "split": a.split,
        "max_memory_gb": a.max_memory, "sample_seconds": round(t_sample, 1), "run_seconds": round(wall, 1),
        "peak_rss_gb": round(_peak_rss() / 2**30, 3),
        "peak_rss_by_step_gb": {k or "-": round(v / 2**30, 3) for k, v in per_step.items()},
        "step_seconds": times,
        "result": getattr(result, "summary", lambda: {})() if hasattr(result, "summary") else {},
    }
    (root / "benchmark.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
