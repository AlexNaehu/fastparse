"""Component interfaces. Each teammate implements one of these.

- Detector  (Hunter: pruned YOLO, Landon: distilled YOLO)
- OCR       (Ayman: box-only / INT8 OCR)
- Captioner (Alex: compressed Florence-2, icon classifier)

A ``Pipeline`` (fastparse/pipeline.py, Regan) composes one of each. Every method
takes a ``StageTimer`` and records its own sub-stages, so the eval script can
report where time goes without knowing anything about the component.

Images are passed as RGB ``np.ndarray`` (H, W, 3) uint8. Boxes are normalized
xyxy in [0, 1].
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from fastparse.timing import StageTimer


@dataclass
class Detections:
    boxes: np.ndarray  # (N, 4) normalized xyxy
    scores: np.ndarray  # (N,)
    labels: list[str]  # class name per box, e.g. "icon"


@dataclass
class TextItem:
    bbox: list[float]  # normalized xyxy
    text: str
    score: float


@runtime_checkable
class Detector(Protocol):
    name: str

    def detect(self, image: np.ndarray, timer: StageTimer, conf: float | None = None) -> Detections:
        """``conf`` overrides the deployed score threshold (the eval uses 0.001 for mAP)."""
        ...

    def model_files(self) -> list[Path]: ...


@runtime_checkable
class OCR(Protocol):
    name: str

    def read(self, image: np.ndarray, timer: StageTimer, boxes: np.ndarray | None = None) -> list[TextItem]:
        """Read text. ``boxes`` (normalized xyxy) lets a box-only OCR skip text finding."""
        ...

    def model_files(self) -> list[Path]: ...


@runtime_checkable
class Captioner(Protocol):
    name: str

    def caption(self, image: np.ndarray, boxes: np.ndarray, timer: StageTimer) -> list[str]: ...

    def model_files(self) -> list[Path]: ...
