"""CRAFT text finder from an ONNX file or a saved (e.g. pruned) PyTorch module.

``CraftFinder(weights=...)`` in ocr_parts.py loads a state dict into EasyOCR's fixed ``CRAFT()`` architecture,
so a pruned CRAFT (fewer channels, different tensor shapes) or an ONNX export can't go through it. This finder
keeps every EasyOCR step the baseline runs (resize, normalize, getDetBoxes, coordinate adjustment, line
grouping, min_size filter) by building the same ``easyocr.Reader`` and swapping only the network call:

    --finder craft_onnx:model=weights/craft_prune/onnx/baseline/fp32.onnx
    --finder craft_onnx:model=weights/craft_prune/wanda_sp_50_ft/model.pt     # whole pickled nn.Module
    --finder craft_prune      # the shipped model: 75%-pruned, distilled, INT8 (python scripts/fetch_weights.py craft_prune)

An ONNX model takes the normalized NCHW image (input ``x``, dynamic height/width) and returns the region/affinity
map in NHWC (output ``map``), i.e. ``CRAFT.forward(x)[0]``. Experiments: experiments/CRAFT-prune/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch.nn as nn

from fastparse import paths
from fastparse.components.ocr_parts import Quad, register_finder, xyxy_to_quad


class CraftMap(nn.Module):
    """EasyOCR's CRAFT returning only the region/affinity map (NHWC); its unused ``feature`` output is dropped so
    the decoder stays prunable. Saved whole (``torch.save``) for pruned models; ``_TorchNet`` loads it."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)[0]


class _OrtNet:
    """Stands in for EasyOCR's CRAFT module inside test_net: ``y, feature = net(x)`` with y an NHWC tensor."""

    def __init__(self, model: Path, threads: int | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        # ORT's idle worker threads busy-wait after each run by default, which slowed the PyTorch reader that runs
        # next in the same process by ~40% (2.7 -> 3.9 s, experiments/CRAFT-prune Phase B). Let them sleep instead.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if threads:
            so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])

    def __call__(self, x):
        import torch

        return torch.from_numpy(self.session.run(None, {"x": x.numpy()})[0]), None

    def eval(self):
        return self


class _TorchNet:
    """A whole saved module whose forward returns the NHWC map, adapted to test_net's (map, feature) call."""

    def __init__(self, model: Path):
        import torch

        self.module = torch.load(model, map_location="cpu", weights_only=False).eval()

    def __call__(self, x):
        out = self.module(x)
        return (out[0], None) if isinstance(out, tuple) else (out, None)

    def eval(self):
        return self


@register_finder("craft_onnx")
class CraftOnnxFinder:
    name = "craft_onnx"

    def __init__(self, device: str = "cpu", model: str = "", text_threshold: float = 0.8, threads: int | None = None,
                 **detect_kwargs):
        import easyocr

        if not model:
            raise ValueError("craft_onnx needs model=<file.onnx | module.pt>")
        p = Path(model)
        self.model = p if p.is_absolute() else paths.ROOT / p
        self.reader = easyocr.Reader(["en"], gpu=False, recognizer=False, verbose=False)
        self.reader.detector = _OrtNet(self.model, threads) if self.model.suffix == ".onnx" else _TorchNet(self.model)
        self.detect_kwargs = {"text_threshold": text_threshold, **detect_kwargs}

    def find(self, image: np.ndarray) -> list[Quad]:
        from easyocr.utils import reformat_input

        img, _ = reformat_input(image)
        horizontal, free = self.reader.detect(img, reformat=False, **self.detect_kwargs)
        return [xyxy_to_quad(b[0], b[2], b[1], b[3]) for b in horizontal[0]] + list(free[0])

    def model_files(self) -> list[Path]:
        return [self.model]


SHIPPED = "weights/craft_prune/final/wanda_sp_75_ft_int8.onnx"


@register_finder("craft_prune")
class CraftPruneFinder(CraftOnnxFinder):
    """The shipped pruned CRAFT (experiments/CRAFT-prune/PLAN.md §12, Phase G): Wanda-sp 75% fewer FLOPs with the
    conv_cls head kept whole, distilled from the unpruned CRAFT for 10 epochs, INT8 (ORT static QDQ). Gold (test,
    hand labels, M5): text recall 0.831 / CER 0.080 vs shipped CRAFT 0.842 / 0.076; finder 582 vs 4,280 ms median."""

    name = "craft_prune"

    def __init__(self, device: str = "cpu", model: str = SHIPPED, **kw):
        super().__init__(device, model=model, **kw)
