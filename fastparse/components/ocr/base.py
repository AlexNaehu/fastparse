"""Interfaces, registry, spec strings, quad helpers and SplitOCR: everything a finder or reader plugs into."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Callable, Protocol, runtime_checkable

import numpy as np

from fastparse.components.base import TextItem
from fastparse.timing import StageTimer

Quad = list  # [[x1, y1], [x2, y2], [x3, y3], [x4, y4]] in pixels


@runtime_checkable
class TextFinder(Protocol):
    name: str

    def find(self, image: np.ndarray) -> list[Quad]: ...

    def model_files(self) -> list[Path]: ...


@runtime_checkable
class TextReader(Protocol):
    name: str

    def read(self, image: np.ndarray, quads: list[Quad]) -> list[TextItem]: ...

    def model_files(self) -> list[Path]: ...


# --------------------------------------------------------------------------- registry

FINDERS: dict[str, Callable[..., TextFinder]] = {}
READERS: dict[str, Callable[..., TextReader]] = {}


def register_finder(name: str):
    def deco(cls):
        FINDERS[name] = cls
        return cls
    return deco


def register_reader(name: str):
    def deco(cls):
        READERS[name] = cls
        return cls
    return deco


def parse_spec(spec: str) -> tuple[str, dict]:
    """``"craft:canvas_size=1280,quantize=False"`` -> ``("craft", {"canvas_size": 1280, "quantize": False})``."""
    name, _, rest = spec.partition(":")
    kwargs = {}
    for part in filter(None, rest.split(",")):
        k, eq, v = part.partition("=")
        if not eq:
            raise ValueError(f"bad option {part!r} in {spec!r}; use key=value")
        try:
            kwargs[k.strip()] = ast.literal_eval(v.strip())
        except (ValueError, SyntaxError):
            kwargs[k.strip()] = v.strip()  # bare strings: path=weights/x.pth
    return name.strip(), kwargs


def _build(registry: dict, kind: str, spec: str, device: str):
    name, kwargs = parse_spec(spec)
    if name not in registry:
        raise KeyError(f"unknown {kind} {name!r}; registered: {sorted(registry)}")
    obj = registry[name](device=device, **kwargs)
    obj.name = spec  # results record the exact configuration
    return obj


def build_finder(spec: str, device: str = "cpu") -> TextFinder:
    return _build(FINDERS, "finder", spec, device)


def build_reader(spec: str, device: str = "cpu") -> TextReader:
    return _build(READERS, "reader", spec, device)


# --------------------------------------------------------------------------- quad helpers

def xyxy_to_quad(x1, y1, x2, y2) -> Quad:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def is_axis_aligned(q: Quad) -> bool:
    return q[0][1] == q[1][1] and q[2][1] == q[3][1] and q[0][0] == q[3][0] and q[1][0] == q[2][0]


def quads_to_norm_xyxy(quads: list[Quad], w: int, h: int) -> np.ndarray:
    """Axis-aligned bounding box of each quad, normalized (for metrics)."""
    if not quads:
        return np.zeros((0, 4))
    q = np.asarray([np.asarray(x, dtype=np.float64) for x in quads])  # (N, 4, 2)
    return np.stack([q[:, :, 0].min(1) / w, q[:, :, 1].min(1) / h, q[:, :, 0].max(1) / w, q[:, :, 1].max(1) / h], 1)


def _quad_to_xyxy(quad) -> tuple[int, int, int, int]:
    # Same as upstream get_xyxy(): top-left and bottom-right corners, truncated to int.
    return int(quad[0][0]), int(quad[0][1]), int(quad[2][0]), int(quad[2][1])


def _easyocr_dir() -> Path:
    import easyocr  # noqa: F401  (the default storage directory is set on import)
    import os

    return Path(os.environ.get("EASYOCR_MODULE_PATH", Path.home() / ".EasyOCR")) / "model"


# --------------------------------------------------------------------------- composite

class SplitOCR:
    """Finder + reader behind the ``OCR`` interface. Records ``ocr.det`` and ``ocr.rec``."""

    def __init__(self, finder: TextFinder, reader: TextReader):
        self.finder, self.reader = finder, reader
        self.name = f"{finder.name}+{reader.name}"

    @property
    def quantized(self):  # fastparse-eval reports this when present
        return getattr(self.reader, "quantized", None)

    def read(self, image: np.ndarray, timer: StageTimer, boxes: np.ndarray | None = None) -> list[TextItem]:
        with timer.stage("ocr"):
            with timer.stage("ocr.det"):
                quads = self.finder.find(image)
            with timer.stage("ocr.rec"):
                return self.reader.read(image, quads)

    def model_files(self) -> list[Path]:
        return self.finder.model_files() + self.reader.model_files()
