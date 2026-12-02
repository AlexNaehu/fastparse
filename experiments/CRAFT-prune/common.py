"""Shared code for experiments/CRAFT-prune (see PLAN.md). Grows phase by phase.

Data lists are YOLO-prune's (PLAN §4): same train / calibration / held-out images and leakage rules.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from fastparse import paths

EXP = Path(__file__).resolve().parent
RESULTS = paths.RESULTS / "craft_prune"
WEIGHTS = paths.WEIGHTS / "craft_prune"

# Baseline finder settings (upstream passes text_threshold 0.8; the rest are EasyOCR's Reader.detect defaults).
DETECT = dict(text_threshold=0.8, low_text=0.4, link_threshold=0.4, canvas_size=2560, mag_ratio=1.0)

_spec = importlib.util.spec_from_file_location("yolo_prune_common", EXP.parent / "YOLO-prune" / "common.py")
_yolo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_yolo)
load_list, load_rgb, timing_set, env_info = _yolo.load_list, _yolo.load_rgb, _yolo.timing_set, _yolo.env_info


def craft_weights() -> Path:
    from fastparse.components.ocr_parts import _easyocr_dir

    return _easyocr_dir() / "craft_mlt_25k.pth"


def load_craft():
    """The baseline CRAFT network in FP32, eval mode, exactly the weights EasyOCR's Reader loads.

    (On CPU EasyOCR also calls quantize_dynamic on it, which only touches Linear/LSTM layers: CRAFT has none.)
    """
    import torch
    from easyocr.craft import CRAFT
    from easyocr.detection import copyStateDict

    net = CRAFT()
    net.load_state_dict(copyStateDict(torch.load(craft_weights(), map_location="cpu", weights_only=False)))
    return net.eval()


def preprocess(rgb: np.ndarray, canvas_size: int = DETECT["canvas_size"], mag_ratio: float = DETECT["mag_ratio"]):
    """EasyOCR's test_net preprocessing: resize (long side <= canvas_size, padded to a multiple of 32), normalize.
    Returns (NCHW float32 array, ratio) where ratio maps map coordinates back to the image."""
    import cv2
    from easyocr.imgproc import normalizeMeanVariance, resize_aspect_ratio

    img, target_ratio, _ = resize_aspect_ratio(rgb, canvas_size, interpolation=cv2.INTER_LINEAR, mag_ratio=mag_ratio)
    x = np.ascontiguousarray(np.transpose(normalizeMeanVariance(img), (2, 0, 1))[None], dtype=np.float32)
    return x, 1 / target_ratio


def postprocess(score_map: np.ndarray, ratio: float, text_threshold=DETECT["text_threshold"],
                low_text=DETECT["low_text"], link_threshold=DETECT["link_threshold"]):
    """getDetBoxes + coordinate adjustment (test_net), then EasyOCR's get_textbox int cast.
    score_map: (H/2, W/2, 2) region/affinity. Returns a list of int32 polys (8 values each)."""
    from easyocr.craft_utils import adjustResultCoordinates, getDetBoxes

    boxes, polys, _ = getDetBoxes(score_map[:, :, 0], score_map[:, :, 1], text_threshold, link_threshold,
                                  low_text, False, False)
    boxes = adjustResultCoordinates(boxes, ratio, ratio)
    polys = adjustResultCoordinates(polys, ratio, ratio)
    polys = [b if p is None else p for b, p in zip(boxes, polys)]
    return [np.array(p).astype(np.int32).reshape(-1) for p in polys]


def group(polys, min_size: int = 20):
    """Reader.detect's line grouping and min_size filter with its defaults. Returns (horizontal, free)."""
    from easyocr.utils import diff, group_text_box

    horizontal, free = group_text_box(polys, 0.1, 0.5, 0.5, 0.5, 0.1, True)
    horizontal = [i for i in horizontal if max(i[1] - i[0], i[3] - i[2]) > min_size]
    free = [i for i in free if max(diff([c[0] for c in i]), diff([c[1] for c in i])) > min_size]
    return horizontal, free


def write_manifest(name: str, rows: list[dict], split: str) -> Path:
    """A fastparse manifest over training-pool images (experiments/CRAFT-prune/data/<name>.json), so
    `fastparse-ocr-bench --manifest ... --split ... --labels baseline` scores them with Ayman's code."""
    import os

    from fastparse import paths

    d = EXP / "data"
    d.mkdir(exist_ok=True)
    rel = os.path.relpath(paths.DATA, d)
    m = {"images": [{"id": r["id"], "image": f"{rel}/{r['path']}", "label": None, "split": split,
                     "app": r["source"], "complexity": r.get("bucket", "?"), "scale": 1, "source": r["source"]}
                    for r in rows]}
    out = d / f"{name}.json"
    out.write_text(json.dumps(m, indent=1))
    return out


def zs_subset(n: int = 150) -> list[dict]:
    """Fixed held-out subset for the zero-shot curve: n/2 web + n/2 desktop (seed 1)."""
    import random

    held = load_list("heldout")
    rng = random.Random(1)
    web = [r for r in held if r["source"] == "screenparse"]
    desk = [r for r in held if r["source"] != "screenparse"]
    return rng.sample(web, n // 2) + rng.sample(desk, n - n // 2)


def save_result(name: str, obj: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{name}.json"
    out.write_text(json.dumps(obj, indent=1))
    return out
