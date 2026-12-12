"""Dense matching interface.

A dense engine returns a coloured point cloud in the georeferenced frame
of the reconstruction (stored coordinates, i.e. minus the frame offset).
Engines are plugins in the ``topolux.dense`` registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from topolux.core.config import DenseSection
from topolux.core.model import Reconstruction
from topolux.georef.helmert import Similarity


@dataclass
class DenseInput:
    recon: Reconstruction  # georeferenced sparse model
    transform: Similarity  # SfM frame -> georeferenced frame
    image_dir: Path
    workdir: Path
    engine_model: Path | None = None  # engine-native sparse model in the SfM frame, if any
    threads: int = 1
    extra: dict = field(default_factory=dict)


@dataclass
class DenseResult:
    xyz: np.ndarray
    rgb: np.ndarray | None
    info: dict = field(default_factory=dict)


@runtime_checkable
class DenseBackend(Protocol):
    name: str

    def run(self, inp: DenseInput, cfg: DenseSection) -> DenseResult: ...
