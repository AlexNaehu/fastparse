"""OCR split into its two halves, so each can be replaced and measured on its own.

- **Finder** (text detection): ``find(image) -> list[Quad]``. Baseline: CRAFT, ~70% of CPU time.
- **Reader** (text recognition): ``read(image, quads) -> list[TextItem]``. Baseline: EasyOCR's CRNN.
- ``SplitOCR(finder, reader)`` implements the ``OCR`` interface, so any pair plugs into a ``Pipeline``
  and into ``fastparse-eval --finder ... --reader ...``. ``SplitOCR(craft, easyocr)`` gives the same output
  as ``EasyOCRFullScreen`` (the ``omniparser_v2`` baseline).

Quads are 4 corner points ``[[x, y], ...]`` in *pixels* (clockwise from top-left), not normalized like the
rest of the package. Pixels keep the finder -> reader hand-off exact, so the split matches the baseline
bit for bit.

Add a component with ``@register_finder("name")`` / ``@register_reader("name")``. Constructor keyword
arguments can be set from the command line: ``--finder craft:canvas_size=1280,mag_ratio=0.5``.
"""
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


# --------------------------------------------------------------------------- baseline halves

def _easyocr_dir() -> Path:
    import easyocr  # noqa: F401  (the default storage directory is set on import)
    import os

    return Path(os.environ.get("EASYOCR_MODULE_PATH", Path.home() / ".EasyOCR")) / "model"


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


@register_reader("easyocr")
class EasyOCRReader:
    """EasyOCR's CRNN reader (VGG + BiLSTM + CTC), greedy decoding, as the baseline calls it.

    ``quantize``: EasyOCR's dynamic INT8 on Linear/LSTM layers (its default). On ARM it silently does
    nothing unless ``qnnpack=True``, which sets ``torch.backends.quantized.engine`` for the whole process.
    ``self.quantized`` records whether INT8 actually took effect.
    """

    name = "easyocr"

    def __init__(self, device: str = "cpu", quantize: bool = True, qnnpack: bool = False, min_score: float = 0.0,
                 **recognize_kwargs):
        import easyocr
        import torch

        if qnnpack:
            torch.backends.quantized.engine = "qnnpack"
        self.reader = easyocr.Reader(["en"], gpu=False if device == "cpu" else device, detector=False,
                                     quantize=quantize, verbose=False)
        self.quantized = any("quantized" in type(m).__module__ for m in self.reader.recognizer.modules())
        self.min_score = min_score  # drop readings below this confidence (e.g. icons read as text)
        self.recognize_kwargs = recognize_kwargs

    def read(self, image: np.ndarray, quads: list[Quad]) -> list[TextItem]:
        from easyocr.utils import reformat_input

        if not quads:
            return []
        h, w = image.shape[:2]
        _, grey = reformat_input(image)  # treats RGB as BGR, like the baseline; keeps output identical
        horizontal, free = [], []
        for q in quads:
            if is_axis_aligned(q):
                horizontal.append([int(q[0][0]), int(q[1][0]), int(q[0][1]), int(q[2][1])])
            else:
                free.append(q)
        result = self.reader.recognize(grey, horizontal, free, reformat=False, **self.recognize_kwargs)
        scale = np.array([w, h, w, h], dtype=np.float32)
        return [TextItem(bbox=(np.asarray(_quad_to_xyxy(q), dtype=np.float32) / scale).tolist(), text=t,
                         score=float(s)) for q, t, s in result if s >= self.min_score]

    def model_files(self) -> list[Path]:
        return [_easyocr_dir() / "english_g2.pth"]


@register_reader("easyocr_fast")
class EasyOCRFastReader(EasyOCRReader):
    """The baseline reader's weights and preprocessing, with lines read in batches.

    On CPU, EasyOCR's ``recognize`` reads one line at a time (``batch_size`` is ignored) with a new
    DataLoader per line, and the BiLSTM is ~60% of the reader's time at batch 1
    (``experiments/ocr/profile_reader.py``). Each line is padded to a multiple of 64 px of its own width, so
    lines with the same padded width get exactly the tensor they would get alone: grouping by that width
    and batching keeps the input of every line unchanged. The contrast second pass (lines with confidence
    under ``contrast_ths``) is kept, batched the same way; ``second_pass=False`` skips it.

    ``batch_size``: lines per forward pass. ``threads``: torch CPU threads (None keeps the default).
    """

    name = "easyocr_fast"

    def __init__(self, device: str = "cpu", quantize: bool = False, qnnpack: bool = False, min_score: float = 0.0,
                 batch_size: int = 8, second_pass: bool = True, contrast_ths: float = 0.1,
                 adjust_contrast: float = 0.5, threads: int | None = None):
        super().__init__(device, quantize=quantize, qnnpack=qnnpack, min_score=min_score)
        import torch
        import easyocr.easyocr as eo

        if threads:
            torch.set_num_threads(int(threads))
        r = self.reader
        self.imgH = eo.imgH
        self.batch_size, self.second_pass = int(batch_size), bool(second_pass)
        self.contrast_ths, self.adjust_contrast = contrast_ths, adjust_contrast
        ignore_char = "".join(set(r.character) - set(r.lang_char))  # as Reader.recognize, no allowlist
        self.ignore_idx = [r.character.index(c) + 1 for c in ignore_char]
        self.name = "easyocr_fast"

    def _predict(self, crops: list[np.ndarray], width: int, contrast: float) -> list[tuple[str, float]]:
        from PIL import Image
        from easyocr.recognition import AlignCollate, recognizer_predict

        collate = AlignCollate(imgH=self.imgH, imgW=width, keep_ratio_with_pad=True, adjust_contrast=contrast)
        batches = (collate([Image.fromarray(c, "L") for c in crops[i:i + self.batch_size]])
                   for i in range(0, len(crops), self.batch_size))
        return [(t, float(s)) for t, s in recognizer_predict(
            self._model(), self.reader.converter, batches, int(width / 10), self.ignore_idx, {},
            "greedy", 5, device=self.reader.device)]

    def _model(self):
        """What recognizer_predict calls as model(image, text); subclasses swap in another runtime."""
        return self.reader.recognizer

    def read(self, image: np.ndarray, quads: list[Quad]) -> list[TextItem]:
        from collections import defaultdict
        from easyocr.utils import get_image_list, reformat_input

        if not quads:
            return []
        h, w = image.shape[:2]
        _, grey = reformat_input(image)
        horizontal = [[int(q[0][0]), int(q[1][0]), int(q[0][1]), int(q[2][1])] for q in quads if is_axis_aligned(q)]
        free = [q for q in quads if not is_axis_aligned(q)]
        lines = []  # (box, crop, padded width), in EasyOCR's order: horizontal boxes, then free ones
        for hl, fl in [([b], []) for b in horizontal] + [([], [q]) for q in free]:
            crops, width = get_image_list(hl, fl, grey, model_height=self.imgH)  # exactly as recognize does
            lines += [(box, crop, int(width)) for box, crop in crops]
        groups = defaultdict(list)
        for i, (_, _, width) in enumerate(lines):
            groups[width].append(i)
        out: list[tuple[str, float] | None] = [None] * len(lines)
        for width, idx in groups.items():
            for i, r in zip(idx, self._predict([lines[i][1] for i in idx], width, 0.0)):
                out[i] = r
        if self.second_pass:
            low = defaultdict(list)
            for i, r in enumerate(out):
                if r[1] < self.contrast_ths:
                    low[lines[i][2]].append(i)
            for width, idx in low.items():
                for i, r in zip(idx, self._predict([lines[i][1] for i in idx], width, self.adjust_contrast)):
                    if r[1] >= out[i][1]:  # get_text keeps the first reading only if strictly better
                        out[i] = r
        scale = np.array([w, h, w, h], dtype=np.float32)
        return [TextItem(bbox=(np.asarray(_quad_to_xyxy(box), dtype=np.float32) / scale).tolist(), text=t, score=s)
                for (box, _, _), (t, s) in zip(lines, out) if s >= self.min_score]


@register_reader("easyocr_onnx")
class EasyOCRONNXReader(EasyOCRFastReader):
    """``easyocr_fast`` with the recognizer run by ONNX Runtime (CPU): same crops, batching, second pass and
    greedy decoding, only the network differs.

    ``model``: which export in weights/ocr/reader/ to load, ``english_g2_<model>.onnx``. Make them with
    ``experiments/ocr/export_reader_onnx.py`` (``fp32``) and ``experiments/ocr/quantize_reader_onnx.py``
    (``dyn_int8``: LSTM/MatMul dynamic INT8; ``conv_int8``: Conv static INT8; ``both_int8``: both).
    ``threads``: ONNX Runtime intra-op threads (None: ORT's default).
    """

    name = "easyocr_onnx"

    def __init__(self, device: str = "cpu", model: str = "both_int8", batch_size: int = 8,
                 second_pass: bool = True, threads: int | None = None, min_score: float = 0.0, **kw):
        super().__init__(device, quantize=False, min_score=min_score, batch_size=batch_size,
                         second_pass=second_pass, **kw)
        import onnxruntime as ort
        import torch

        from fastparse import paths

        self.onnx_path = paths.WEIGHTS / "ocr" / "reader" / f"english_g2_{model}.onnx"
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"{self.onnx_path}: fetch the team's readers with "
                                    "`python scripts/fetch_weights.py ocr/reader`, or build them with "
                                    "experiments/ocr/export_reader_onnx.py and quantize_reader_onnx.py")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = int(threads)
        sess = ort.InferenceSession(str(self.onnx_path), so, providers=["CPUExecutionProvider"])

        class _Runner:  # recognizer_predict calls model.eval() and model(image, text)
            def eval(self):
                return self

            def __call__(self, image, _text):
                return torch.from_numpy(sess.run(None, {"image": image.numpy()})[0])

        self._runner = _Runner()
        self.quantized = "int8" in model
        self.name = f"easyocr_onnx_{model}"

    def _model(self):
        return self._runner

    def model_files(self) -> list[Path]:
        return [self.onnx_path]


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
