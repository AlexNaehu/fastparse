"""Shared code for experiments/YOLO-prune (see PLAN.md). Grows phase by phase."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from fastparse import paths
from fastparse.timing import StageTimer, summarize

EXP = Path(__file__).resolve().parent
RESULTS = paths.RESULTS / "yolo_prune"
BASELINE_WEIGHTS = paths.WEIGHTS / "icon_detect" / "model.pt"


def env_info() -> dict:
    import torch

    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return {"host": platform.node(), "cpu": cpu, "logical_cores": os.cpu_count(), "torch": torch.__version__,
            "torch_threads": torch.get_num_threads()}


def load_images(split: str = "dev", limit: int | None = None) -> list[tuple[str, np.ndarray]]:
    from fastparse.eval.data import load_samples

    return [(s.id, np.asarray(s.load_image())) for s in load_samples(split)[:limit]]


def time_detector(det, images, warmup: int = 2, repeats: int = 3) -> dict:
    """Detector-stage latency with the same protocol as fastparse-eval: untimed warm-up on the first image,
    `repeats` timed runs per image, per-image median, then median and p90 across images."""
    for _ in range(warmup):
        det.detect(images[0][1], StageTimer())
    per_image = {}
    for img_id, img in images:
        runs = []
        for _ in range(repeats):
            t = StageTimer()
            det.detect(img, t)
            runs.append(t.as_dict())
        per_image[img_id] = {k: v["median"] for k, v in summarize(runs).items()}
    return {"overall": summarize(list(per_image.values())), "per_image": per_image}


def save_result(name: str, obj: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{name}.json"
    out.write_text(json.dumps(obj, indent=1))
    return out


# --------------------------------------------------------------------------- data lists (build_data.py output)

CACHE = paths.DATA / "screens" / "yolo_prune" / "_cache"
SCALE = {"screenparse": 1, "osatlas_windows": 1, "osatlas_macos": 2}  # measured display scale (PLAN.md §12)
DEPLOYED_CONF = 0.05   # omniparser_v2's box threshold
MAP_CONF = 0.001       # low threshold for mAP, as fastparse-eval uses


def load_list(name: str) -> list[dict]:
    import csv

    with open(EXP / "data" / f"{name}.tsv") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def domain(row: dict) -> str:
    return "web" if row["source"] == "screenparse" else "desktop"


def load_rgb(row: dict) -> np.ndarray:
    return np.asarray(Image.open(paths.DATA / row["path"]).convert("RGB"))


def timing_set(n: int = 50) -> list[dict]:
    """Fixed held-out subset for latency comparisons: n/2 web + n/2 desktop, same every run."""
    import random

    held = load_list("heldout")
    rng = random.Random(0)
    web = [r for r in held if domain(r) == "web"]; desk = [r for r in held if domain(r) == "desktop"]
    return rng.sample(web, n // 2) + rng.sample(desk, n - n // 2)


# --------------------------------------------------------------------------- detectors and predictions

def make_detector(weights=BASELINE_WEIGHTS, device: str = "cpu", imgsz: int | None = None, name: str | None = None):
    from fastparse.components.omniparser_v2 import YoloDetector

    if imgsz is None and str(weights).endswith(".onnx"):
        imgsz = 1280  # an ONNX file carries no Ultralytics overrides; the checkpoints all deploy at 1280
    return YoloDetector(weights, device=device, imgsz=imgsz, name=name or Path(weights).stem)


def predict(det, rows: list[dict], conf: float = MAP_CONF) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Boxes (normalized xyxy) and scores per image at a low threshold. The deployed output is the subset with
    score >= DEPLOYED_CONF: NMS never lets a lower-scored box remove a higher one, so it equals a separate run at
    0.05 (both keep at most Ultralytics' 300 boxes)."""
    out = {}
    for r in rows:
        d = det.detect(load_rgb(r), StageTimer(), conf=conf)
        out[r["id"]] = (d.boxes.astype(np.float32), d.scores.astype(np.float32))
    return out


def load_key(rows: list[dict], key: str = "baseline") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Cached baseline predictions (written by build_data.py count on MPS, or evaluate.py key on another device)."""
    out = {}
    for r in rows:
        z = np.load(CACHE / key / f"{r['id']}.npz")
        out[r["id"]] = (z["boxes"], z["scores"])
    return out


# --------------------------------------------------------------------------- fidelity

def _dets(boxes, scores):
    from fastparse.components.base import Detections

    return Detections(boxes=np.asarray(boxes, np.float64).reshape(-1, 4), scores=np.asarray(scores, np.float64),
                      labels=["icon"] * len(scores))


def _nonzero(boxes, scores, w, h):
    """Drop boxes with zero integer pixel area, as the pipeline's merge step does (fastparse/pipeline.py)."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    keep = (((b[:, 2] * w).astype(int) - (b[:, 0] * w).astype(int)) *
            ((b[:, 3] * h).astype(int) - (b[:, 1] * h).astype(int))) > 0
    return b[keep], np.asarray(scores)[keep]


def coco_map_1000(items) -> float:
    """mAP@0.5:0.95 with up to 1000 detections per image. pycocotools' stats[0] (which
    fastparse.eval.metrics reports) always uses maxDets=100, whatever params.maxDets says, so it is understated on
    screens with more than 100 elements. Same COCO setup as fastparse.eval.metrics.detector_metrics."""
    import contextlib
    import io

    from fastparse.eval.metrics import _px, detector_targets
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, anns, dets = [], [], []
    for img_id, (label, low, _, scale) in enumerate(items):
        w, h = label.width, label.height
        images.append({"id": img_id, "width": w, "height": h})
        for b in _px(detector_targets(label), w, h):
            bw, bh = b[2] - b[0], b[3] - b[1]
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": 1, "iscrowd": 0,
                         "bbox": [b[0], b[1], bw, bh], "area": bw * bh / scale ** 2})
        for b, s in zip(_px(low.boxes, w, h), low.scores):
            dets.append({"image_id": img_id, "category_id": 1, "score": float(s),
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    if not anns or not dets:
        return float("nan")
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "element"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.params.maxDets = [10, 100, 1000]
        ev.evaluate(); ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, 2]  # IoU x recall x class, area "all", maxDets 1000
    return float(p[p > -1].mean())


def fidelity(preds: dict, rows: list[dict], key: dict) -> dict:
    """Score predictions against the baseline's deployed boxes (the answer key) with the repo's detector metrics,
    plus mAP@0.5:0.95 computed with up to 1000 detections per image ("mAP@0.5:0.95_1000").
    Reported overall and per domain (web / desktop)."""
    from fastparse.eval.metrics import detector_metrics
    from fastparse.schema import Element, ParseResult

    def items(subset):
        out = []
        for r in subset:
            h, w = Image.open(paths.DATA / r["path"]).size[::-1]
            kb, ks = _nonzero(*key[r["id"]], w, h)
            gt = [Element(i, "icon", [float(v) for v in b], True) for i, b in enumerate(kb[ks >= DEPLOYED_CONF])]
            pb, ps = _nonzero(*preds[r["id"]], w, h)
            out.append((ParseResult(elements=gt, width=w, height=h), _dets(pb, ps),
                        _dets(pb[ps >= DEPLOYED_CONF], ps[ps >= DEPLOYED_CONF]), SCALE[r["source"]]))
        return out

    res = {}
    for dom, subset in (("all", rows), ("web", [r for r in rows if domain(r) == "web"]),
                        ("desktop", [r for r in rows if domain(r) == "desktop"])):
        it = items(subset)
        res[dom] = {**detector_metrics(it), "mAP@0.5:0.95_1000": coco_map_1000(it)}
    return res


def fmt_fidelity(f: dict) -> str:
    keys = [("mAP@0.5", "mAP50"), ("mAP@0.5:0.95_1000", "mAP50-95"), ("mAP@0.5:0.95", "mAP50-95(repo)"),
            ("recall@0.5", "recall"),
            ("precision@0.5", "precision"), ("recall_small@0.5", "recall_small")]
    lines = []
    for dom in ("all", "web", "desktop"):
        lines.append(f"  {dom:8s} " + "  ".join(f"{short}={f[dom].get(k, float('nan')):.4f}" for k, short in keys))
    return "\n".join(lines)
