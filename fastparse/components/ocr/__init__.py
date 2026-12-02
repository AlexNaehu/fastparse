"""OCR split into its two halves, so each can be replaced and measured on its own.

- **Finder** (text detection): ``find(image) -> list[Quad]``. Baseline: CRAFT, ~70% of CPU time.
  Finders live in ``finders.py`` (craft, paddle_db, yolo).
- **Reader** (text recognition): ``read(image, quads) -> list[TextItem]``. Baseline: EasyOCR's CRNN.
  Readers live in ``readers.py`` (easyocr, easyocr_fast, easyocr_onnx); what EasyOCR-style readers share
  (character set, line crops, tensors, decoding) is in ``easyocr_lines.py``.
- ``SplitOCR(finder, reader)`` implements the ``OCR`` interface, so any pair plugs into a ``Pipeline``
  and into ``fastparse-eval --finder ... --reader ...``. ``SplitOCR(craft, easyocr)`` gives the same output
  as ``EasyOCRFullScreen`` (the ``omniparser_v2`` baseline).

Quads are 4 corner points ``[[x, y], ...]`` in *pixels* (clockwise from top-left), not normalized like the
rest of the package. Pixels keep the finder -> reader hand-off exact, so the split matches the baseline
bit for bit.

Add a component with ``@register_finder("name")`` / ``@register_reader("name")``. Constructor keyword
arguments can be set from the command line: ``--finder craft:canvas_size=1280,mag_ratio=0.5``,
``--reader easyocr_onnx:model=p50_v2_both_int8``.
"""
from fastparse.components.ocr.base import (FINDERS, READERS, Quad, SplitOCR, TextFinder, TextReader,  # noqa: F401
                                           _easyocr_dir, _quad_to_xyxy, build_finder, build_reader,
                                           is_axis_aligned, parse_spec, quads_to_norm_xyxy, register_finder,
                                           register_reader, xyxy_to_quad)
from fastparse.components.ocr.finders import CraftFinder, DetectorBoxFinder, PaddleDBFinder  # noqa: F401
from fastparse.components.ocr.readers import (BatchedEasyOCRReader, EasyOCRFastReader,  # noqa: F401
                                              EasyOCRONNXReader, EasyOCRReader)
# Finders defined in their own files register on import.
from fastparse.components import craft_onnx  # noqa: E402,F401  (craft_onnx / craft_prune: ONNX + pruned CRAFT, experiments/CRAFT-prune)

__all__ = ["FINDERS", "READERS", "Quad", "SplitOCR", "TextFinder", "TextReader", "build_finder", "build_reader",
           "is_axis_aligned", "parse_spec", "quads_to_norm_xyxy", "register_finder", "register_reader", "xyxy_to_quad",
           "CraftFinder", "DetectorBoxFinder", "PaddleDBFinder",
           "BatchedEasyOCRReader", "EasyOCRFastReader", "EasyOCRONNXReader", "EasyOCRReader"]
