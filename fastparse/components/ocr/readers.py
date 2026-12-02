"""Text readers: ``read(image, quads) -> list[TextItem]``. Registered by name for ``--reader`` specs.

| spec | what it is |
|---|---|
| ``easyocr`` | the baseline: EasyOCR's own ``Reader.recognize`` (one line at a time on CPU) |
| ``easyocr_fast`` | same weights, lines batched by padded width; identical text |
| ``easyocr_onnx:model=<name>`` | the same batched loop on an ONNX Runtime export in weights/ocr/reader/ |

To add a reader that keeps EasyOCR's crops and decoding but swaps the network, subclass
``BatchedEasyOCRReader`` and return a callable from ``_network()``; for anything else, write a class with
``read`` and ``model_files`` and decorate it with ``@register_reader("name")``.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from fastparse.components.base import TextItem
from fastparse.components.ocr import easyocr_lines as lines_lib
from fastparse.components.ocr.base import Quad, _easyocr_dir, _quad_to_xyxy, is_axis_aligned, register_reader


def _items(lines, results, w: int, h: int, min_score: float) -> list[TextItem]:
    scale = np.array([w, h, w, h], dtype=np.float32)
    return [TextItem(bbox=(np.asarray(_quad_to_xyxy(box), dtype=np.float32) / scale).tolist(), text=t, score=float(s))
            for box, (t, s) in zip(lines, results) if s >= min_score]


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
        return _items([q for q, _, _ in result], [(t, s) for _, t, s in result], w, h, self.min_score)

    def model_files(self) -> list[Path]:
        return [_easyocr_dir() / "english_g2.pth"]


class BatchedEasyOCRReader:
    """EasyOCR's line crops, contrast second pass and greedy CTC decoding, with lines read in batches.

    On CPU, EasyOCR's ``recognize`` reads one line at a time (``batch_size`` is ignored) with a new
    DataLoader per line, and the BiLSTM is ~60% of the reader's time at batch 1
    (``experiments/ocr/profile_reader.py``). Each line is padded to a multiple of 64 px of its own width, so
    lines with the same padded width get exactly the tensor they would get alone: grouping by that width
    and batching keeps the input of every line unchanged. The contrast second pass (lines with confidence
    under ``contrast_ths``) is kept, batched the same way; ``second_pass=False`` skips it.

    Subclasses supply the network: ``_network()`` returns an object with ``eval()`` and
    ``__call__(image_tensor, text) -> logits`` (what EasyOCR's recognizer_predict calls).
    """

    name = "batched"
    n_classes = lines_lib.BASE_CLASSES  # retrained readers with extra characters have more (easyocr_lines.EXTRA_CHARS)

    def __init__(self, min_score: float = 0.0, batch_size: int = 8, second_pass: bool = True,
                 contrast_ths: float = 0.1, adjust_contrast: float = 0.5):
        self.min_score, self.batch_size, self.second_pass = min_score, int(batch_size), bool(second_pass)
        self.contrast_ths, self.adjust_contrast = contrast_ths, adjust_contrast

    def _network(self):
        raise NotImplementedError

    def _predict(self, crops: list[np.ndarray], width: int, contrast: float) -> list[tuple[str, float]]:
        batches = (lines_lib.batch_tensor(crops[i:i + self.batch_size], width, contrast)
                   for i in range(0, len(crops), self.batch_size))
        return lines_lib.predict(self._network(), batches, width, self.n_classes)

    def read(self, image: np.ndarray, quads: list[Quad]) -> list[TextItem]:
        if not quads:
            return []
        h, w = image.shape[:2]
        lines = lines_lib.line_crops(image, quads)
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
        return _items([box for box, _, _ in lines], out, w, h, self.min_score)


@register_reader("easyocr_fast")
class EasyOCRFastReader(BatchedEasyOCRReader):
    """The baseline reader's PyTorch weights and preprocessing, with lines read in batches (identical text).

    ``batch_size``: lines per forward pass. ``threads``: torch CPU threads (None keeps the default).
    ``quantize`` / ``qnnpack``: as ``easyocr``; off by default, which is what the baseline runs on a Mac.
    """

    name = "easyocr_fast"

    def __init__(self, device: str = "cpu", quantize: bool = False, qnnpack: bool = False, min_score: float = 0.0,
                 batch_size: int = 8, second_pass: bool = True, contrast_ths: float = 0.1,
                 adjust_contrast: float = 0.5, threads: int | None = None):
        super().__init__(min_score, batch_size, second_pass, contrast_ths, adjust_contrast)
        import torch

        if threads:
            torch.set_num_threads(int(threads))
        self.base = EasyOCRReader(device, quantize=quantize, qnnpack=qnnpack)
        self.quantized = self.base.quantized

    def _network(self):
        return self.base.reader.recognizer

    def model_files(self) -> list[Path]:
        return self.base.model_files()


@register_reader("easyocr_onnx")
class EasyOCRONNXReader(BatchedEasyOCRReader):
    """``easyocr_fast``'s loop with the network run by ONNX Runtime (CPU). It needs only the .onnx file: the
    character set and decoder come from EasyOCR's config, not from its PyTorch weights; a retrained reader
    with extra output classes also reads the first (classes - 97) of ``easyocr_lines.EXTRA_CHARS``.

    ``model``: which export to load, ``weights/ocr/reader/english_g2_<model>.onnx``. The team's are on
    Hugging Face (``python scripts/fetch_weights.py ocr/reader``): ``both_int8`` (INT8 convs + LSTM),
    ``p50_v2_both_int8`` (v2: retrained on real web text, 111 classes incl. "°", 50% pruned + distilled, INT8;
    recommended), ``p50_v2_fp32``, ``p50_r5_both_int8`` / ``p50_r5_fp32`` (v1). Make others with
    ``experiments/ocr/export_reader_onnx.py`` and ``quantize_reader_onnx.py``.
    ``threads``: ONNX Runtime intra-op threads (None: ORT's default).
    """

    name = "easyocr_onnx"

    def __init__(self, device: str = "cpu", model: str = "both_int8", min_score: float = 0.0, batch_size: int = 8,
                 second_pass: bool = True, contrast_ths: float = 0.1, adjust_contrast: float = 0.5,
                 threads: int | None = None):
        super().__init__(min_score, batch_size, second_pass, contrast_ths, adjust_contrast)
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
        classes = sess.get_outputs()[0].shape[-1]
        self.n_classes = classes if isinstance(classes, int) else lines_lib.BASE_CLASSES

        class _Runner:  # recognizer_predict calls model.eval() and model(image, text)
            def eval(self):
                return self

            def __call__(self, image, _text):
                return torch.from_numpy(sess.run(None, {"image": image.numpy()})[0])

        self._runner = _Runner()
        self.quantized = "int8" in model

    def _network(self):
        return self._runner

    def model_files(self) -> list[Path]:
        return [self.onnx_path]
