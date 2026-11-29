"""Icon captioner that classifies every icon crop of a screen in one batched ONNX run.

The exported model takes ``crops`` float32 (N, 3, S, S) in [0, 255] (normalization is
inside the graph) and returns ``logits`` (N, num_labels); ``labels.json`` maps class id to name.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from fastparse import paths
from fastparse.timing import StageTimer


def crop_icons(image: np.ndarray, boxes: np.ndarray, size: int = 64) -> np.ndarray:
    """Same crops as Florence2Captioner: int-truncated box, resize, zeros for an empty crop."""
    h, w = image.shape[:2]
    out = np.zeros((len(boxes), size, size, 3), np.uint8)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        crop = image[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w), :]
        if crop.size:
            out[i] = cv2.resize(crop, (size, size))
    return out


class IconClassifierCaptioner:
    def __init__(self, weights: str | Path = paths.WEIGHTS / "icon_captioner" / "classifier", device: str = "cpu",
                 precision: str = "int8", name: str | None = None):
        import onnxruntime as ort

        self.weights, self.precision = Path(weights), precision
        self.name = name or f"icon_classifier_{precision}"
        self.labels = json.loads((self.weights / "labels.json").read_text())
        provider = "CUDAExecutionProvider" if device.startswith("cuda") else "CPUExecutionProvider"
        self.session = ort.InferenceSession(str(self.onnx_path), providers=[provider])
        self.size = self.session.get_inputs()[0].shape[2]

    @property
    def onnx_path(self) -> Path:
        return self.weights / f"model_{self.precision}.onnx"

    def caption_crops(self, crops: np.ndarray) -> list[str]:
        x = np.ascontiguousarray(crops.transpose(0, 3, 1, 2), dtype=np.float32)
        (logits,) = self.session.run(["logits"], {"crops": x})
        return [self.labels[i] for i in logits.argmax(axis=1)]

    def caption(self, image: np.ndarray, boxes: np.ndarray, timer: StageTimer) -> list[str]:
        if len(boxes) == 0:
            return []
        with timer.stage("caption"):
            with timer.stage("caption.crop"):
                crops = crop_icons(image, boxes, self.size)
            with timer.stage("caption.inference"):
                return self.caption_crops(crops)

    def model_files(self) -> list[Path]:
        return [self.onnx_path, self.weights / "labels.json"]
