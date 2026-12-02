"""What every EasyOCR-style text reader shares, with no model loaded: the english_g2 character set,
line crops, input tensors and greedy CTC decoding.

The readers in ``readers.py``, ``experiments/ocr/quantize_reader_onnx.py``, ``train_reader.py`` and
``build_line_dataset.py`` all go through these functions, so a line is prepared and decoded the same way
everywhere (and exactly as EasyOCR's ``Reader.recognize`` does it).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from fastparse.components.ocr.base import Quad, is_axis_aligned

IMG_H = 64  # english_g2's line height (easyocr.config imgH)
MODEL = "english_g2"
BASE_CLASSES = 97  # blank + english_g2's 96 characters
# Characters english_g2 cannot output, appended as extra classes by retrained readers (train_reader.py
# --extra-chars). A model with 97 + k outputs reads the first k of these. Never reorder: only append.
EXTRA_CHARS = "°’‘“”–—•…×©®™→"


@lru_cache(maxsize=None)
def characters(n_classes: int = BASE_CLASSES) -> str:
    """The output characters of a model with ``n_classes`` outputs (class i + 1; class 0 is the CTC blank):
    english_g2's 96, then the first ``n_classes - 97`` of EXTRA_CHARS."""
    from easyocr.config import recognition_models

    extra = n_classes - BASE_CLASSES
    if not 0 <= extra <= len(EXTRA_CHARS):
        raise ValueError(f"a reader with {n_classes} classes: expected {BASE_CLASSES}..{BASE_CLASSES + len(EXTRA_CHARS)}")
    return recognition_models["gen2"][MODEL]["characters"] + EXTRA_CHARS[:extra]


def to_charset(text: str, n_classes: int = BASE_CLASSES) -> str | None:
    """A target string a model with ``n_classes`` outputs can produce: accents stripped, typographic
    characters it lacks mapped to ASCII; None when a character still can't be written."""
    import unicodedata

    chars = set(characters(n_classes))
    fallback = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "•": ".", "…": "...", "×": "x",
                "°": "o", "→": "->", "\u00a0": " ", "©": "(c)", "®": "(R)", "™": "TM"}
    out = []
    for c in text:
        if c not in chars:
            c = fallback.get(c, unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode())
            if not c or not set(c) <= chars:
                return None
        out.append(c)
    return "".join(out)


@lru_cache(maxsize=None)
def ignore_idx() -> tuple[int, ...]:
    """Classes Reader(["en"]).recognize zeroes before decoding: characters outside English + the model's symbols."""
    import os

    from easyocr.config import BASE_PATH, recognition_models

    with open(os.path.join(BASE_PATH, "character", "en_char.txt"), encoding="utf-8-sig") as f:
        lang = set(f.read().splitlines()) | set(recognition_models["gen2"][MODEL]["symbols"])
    chars = characters()
    return tuple(chars.index(c) + 1 for c in set(chars) - lang)


@lru_cache(maxsize=None)
def converter(n_classes: int = BASE_CLASSES):
    """EasyOCR's CTC label converter for a reader with ``n_classes`` outputs (greedy decoding needs only the
    character list)."""
    from easyocr.utils import CTCLabelConverter

    return CTCLabelConverter(characters(n_classes))


def line_crops(image: np.ndarray, quads: list[Quad]) -> list[tuple[list, np.ndarray, int]]:
    """``(box, grey crop 64 px high, padded width)`` per readable line, in Reader.recognize's order
    (axis-aligned boxes, then free ones), each cut and resized exactly as recognize does on CPU."""
    from easyocr.utils import get_image_list, reformat_input

    _, grey = reformat_input(image)  # treats RGB as BGR, like the baseline
    horizontal = [[int(q[0][0]), int(q[1][0]), int(q[0][1]), int(q[2][1])] for q in quads if is_axis_aligned(q)]
    free = [q for q in quads if not is_axis_aligned(q)]
    lines = []
    for hl, fl in [([b], []) for b in horizontal] + [([], [q]) for q in free]:
        crops, width = get_image_list(hl, fl, grey, model_height=IMG_H)
        lines += [(box, crop, int(width)) for box, crop in crops]
    return lines


def batch_tensor(crops: list[np.ndarray], width: int, contrast: float = 0.0):
    """EasyOCR's AlignCollate on these crops: (n, 1, 64, width) float tensor in [-1, 1], right-padded."""
    from PIL import Image
    from easyocr.recognition import AlignCollate

    return AlignCollate(imgH=IMG_H, imgW=width, keep_ratio_with_pad=True,
                        adjust_contrast=contrast)([Image.fromarray(c, "L") for c in crops])


def predict(model, batches, width: int, n_classes: int = BASE_CLASSES) -> list[tuple[str, float]]:
    """(text, confidence) per line with EasyOCR's own recognizer_predict (softmax, ignored classes, greedy
    CTC, confidence). ``model(image, text)`` returns logits; ``batches`` yields input tensors of ``width``."""
    from easyocr.recognition import recognizer_predict

    return [(t, float(s)) for t, s in recognizer_predict(model, converter(n_classes), batches, int(width / 10),
                                                         list(ignore_idx()), {}, "greedy", 5, device="cpu")]


def greedy_texts(logits) -> list[str]:
    """Greedy CTC text per item of a (n, steps, classes) logits tensor or array, as ``predict`` decodes it."""
    import torch

    p = torch.as_tensor(logits).float().softmax(-1).numpy()
    p[:, :, list(ignore_idx())] = 0
    idx = p.argmax(-1)
    return converter(p.shape[-1]).decode_greedy(idx.reshape(-1), np.full(idx.shape[0], idx.shape[1]))
