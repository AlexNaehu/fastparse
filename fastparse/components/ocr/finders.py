"""Text finders: ``find(image) -> list[Quad]`` in pixels. Registered by name for ``--finder`` specs."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from fastparse.components.ocr.base import Quad, _easyocr_dir, register_finder, xyxy_to_quad
from fastparse.timing import StageTimer


@register_finder("craft")
class CraftFinder:
    """EasyOCR's CRAFT finder, as the baseline calls it (text_threshold 0.8, other EasyOCR defaults).

    Resolution knobs: CRAFT resizes so the long side is ``mag_ratio`` x the image, capped at
    ``canvas_size`` (2560). Any ``Reader.detect`` keyword works the same way.
    """

    name = "craft"

    def __init__(self, device: str = "cpu", text_threshold: float = 0.8, weights: str | None = None,
                 **detect_kwargs):
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=False if device == "cpu" else device, recognizer=False,
                                     verbose=False)
        if weights:  # e.g. a pruned / fine-tuned CRAFT state dict with the same architecture
            import torch

            state = torch.load(weights, map_location="cpu")
            self.reader.detector.load_state_dict(state.get("state_dict", state) if isinstance(state, dict) else state)
            self.reader.detector.eval()
        self.weights = Path(weights) if weights else None
        self.detect_kwargs = {"text_threshold": text_threshold, **detect_kwargs}

    def find(self, image: np.ndarray) -> list[Quad]:
        from easyocr.utils import reformat_input

        img, _ = reformat_input(image)
        horizontal, free = self.reader.detect(img, reformat=False, **self.detect_kwargs)
        # Horizontal boxes come as [x_min, x_max, y_min, y_max]; free ones are already quads.
        return [xyxy_to_quad(b[0], b[2], b[1], b[3]) for b in horizontal[0]] + list(free[0])

    def model_files(self) -> list[Path]:
        return [self.weights or _easyocr_dir() / "craft_mlt_25k.pth"]


@register_finder("paddle_db")
class PaddleDBFinder:
    """PaddleOCR's DB text finder alone (PP-OCR det). Phase 1: ~0.2 s vs CRAFT's 4-13 s on CPU.

    Returns the axis-aligned bounding box of each DB quad (screen text is horizontal), so any reader
    can take it. Defaults match the ``omniparser_v2_gradio`` configuration; override with
    ``paddle_db:det_db_score_mode='fast',use_dilation=False`` etc.
    """

    name = "paddle_db"

    def __init__(self, device: str = "cpu", **paddle_kwargs):
        from paddleocr import PaddleOCR

        opts = {"use_dilation": True, "det_db_score_mode": "slow", **paddle_kwargs}
        self.engine = PaddleOCR(lang="en", use_angle_cls=False, use_gpu=False, show_log=False, **opts)

    def find(self, image: np.ndarray) -> list[Quad]:
        dt_boxes, _ = self.engine.text_detector(image)
        if dt_boxes is None:
            return []
        out = []
        for q in dt_boxes:
            q = np.asarray(q)
            out.append(xyxy_to_quad(int(q[:, 0].min()), int(q[:, 1].min()), int(np.ceil(q[:, 0].max())),
                                    int(np.ceil(q[:, 1].max()))))
        out.sort(key=lambda b: (b[0][1], b[0][0]))  # top-to-bottom, like PaddleOCR's sorted_boxes
        return out

    def model_files(self) -> list[Path]:
        return [Path(self.engine.args.det_model_dir)]


@register_finder("yolo")
class DetectorBoxFinder:
    """The icon detector's boxes used as text boxes, so no text finder runs at all (Phase 1 option (a)).

    Pair it with ``easyocr:min_score=...`` so icons the reader can't read are dropped. It misses text the
    detector doesn't box (labels, paragraphs), which ``text_recall`` and CER show. In ``fastparse-ocr-bench``
    its ``ocr.det`` time is the detector's; in a full pipeline the detector runs anyway, so that time is shared.
    ``weights`` / ``imgsz`` / ``conf`` are passed to ``YoloDetector`` (default: the OmniParser V2 detector).
    """

    name = "yolo"

    def __init__(self, device: str = "cpu", **detector_kwargs):
        from fastparse.components.omniparser_v2 import YoloDetector

        self.detector = YoloDetector(device=device, **detector_kwargs)

    def find(self, image: np.ndarray) -> list[Quad]:
        h, w = image.shape[:2]
        boxes = np.rint(self.detector.detect(image, StageTimer()).boxes.astype(np.float64) * [w, h, w, h])
        out = [xyxy_to_quad(*map(int, b)) for b in boxes if b[2] > b[0] and b[3] > b[1]]
        out.sort(key=lambda b: (b[0][1], b[0][0]))
        return out

    def model_files(self) -> list[Path]:
        return self.detector.model_files()
