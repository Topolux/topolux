"""SfM engine interface.

An engine turns an :class:`~topolux.core.model.ImageSet` into a sparse
:class:`~topolux.core.model.Reconstruction` keyed by the image set's ids.
Engines are plugins in the ``topolux.sfm`` registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from topolux.core.config import SfmSection
from topolux.core.model import ImageSet, Reconstruction


@dataclass
class SfmResult:
    recon: Reconstruction
    info: dict = field(default_factory=dict)  # engine-specific (e.g. "colmap_model": Path)
    # further models of photos the matching did not connect to the main one, largest first
    others: list[Reconstruction] = field(default_factory=list)


@runtime_checkable
class SfmBackend(Protocol):
    name: str

    def run(self, images: ImageSet, image_dir: Path, workdir: Path, cfg: SfmSection, threads: int) -> SfmResult: ...
