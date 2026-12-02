"""Old name of ``fastparse.components.ocr``, kept so existing imports keep working.

New code: ``from fastparse.components.ocr import build_reader, SplitOCR, ...``.
"""
from fastparse.components.ocr import *  # noqa: F401,F403
from fastparse.components.ocr import _easyocr_dir, _quad_to_xyxy  # noqa: F401
