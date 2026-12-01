"""Phase C: what are the baseline's low-confidence boxes? (PLAN.md §6)

    .venv/bin/python experiments/YOLO-prune/threshold_study.py

On ~300 train-pool images (150 web, 150 desktop), using the cached baseline boxes (conf >= 0.001):
  1. boxes per image in each confidence band
  2. plausibility per band: share of boxes that line up with an element from the dataset's own labels
     (ScreenParse DOM boxes; OS-Atlas accessibility boxes). Those labels are incomplete, so compare bands
     with each other rather than reading the numbers as precision.
  3. box size per band (share of small boxes, < 32x32 logical px)
  4. overlays colored by band, for judging by eye
Writes results/yolo_prune/threshold_study.json and overlays to ~/Documents/tinyml/dataset_previews/threshold_overlays/.
"""
from __future__ import annotations

import collections
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_data import CACHE, _sp_fs, _sp_path  # noqa: E402
from common import EXP, save_result  # noqa: E402
from fastparse import paths  # noqa: E402
from fastparse.eval.metrics import iou_matrix  # noqa: E402

BANDS = [(0.001, 0.05), (0.05, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, 1.01)]
BAND_NAMES = ["<0.05 (not deployed)", "0.05-0.10", "0.10-0.25", "0.25-0.50", ">=0.50"]
COLORS = [None, (230, 30, 30), (255, 140, 0), (40, 110, 255), (20, 170, 60)]  # red, orange, blue, green
SCALE = {"screenparse": 1, "osatlas_windows": 1, "osatlas_macos": 2}
OVERLAYS = Path.home() / "Documents" / "tinyml" / "dataset_previews" / "threshold_overlays"
N_PER_DOMAIN = 150


def load_train():
    with open(EXP / "data" / "train.tsv") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def reference_boxes(rows):
    """Dataset's own element boxes, normalized xyxy, per image id."""
    import pyarrow.parquet as pq

    ref = {}
    sp = {json.loads(l)["id"]: json.loads(l) for l in open(CACHE / "sp_candidates.jsonl")}
    by_rg = collections.defaultdict(set)
    for r in rows:
        if r["source"] == "screenparse":
            m = sp[r["id"]]
            by_rg[(m["file"], m["rg"])].add(r["id"])
    fs = _sp_fs()
    for (f, g), ids in by_rg.items():
        for x in pq.ParquetFile(fs.open(_sp_path(f))).read_row_group(
                g, columns=["id", "width", "height", "bboxes", "interactable"]).to_pylist():
            if x["id"] in ids:
                w, h = x["width"], x["height"]
                b = np.array(x["bboxes"], dtype=np.float64).reshape(-1, 4)
                ref[x["id"]] = {"all": np.c_[b[:, 0] / w, b[:, 1] / h, (b[:, 0] + b[:, 2]) / w, (b[:, 1] + b[:, 3]) / h],
                                "interactable": np.array(x["interactable"], dtype=bool)}
    for os_ in ("windows", "macos"):
        text = {}
        for rec in json.load(open(CACHE / f"osatlas_{os_}.json")):
            name = Path(rec["img_filename"]).stem
            if "_sub" not in name:
                text.setdefault(name, []).extend(e["bbox"] for e in rec["elements"])
        for r in rows:
            if r["source"] == f"osatlas_{os_}":
                b = np.array(text.get(Path(r["path"]).stem, []), dtype=np.float64).reshape(-1, 4)
                ref[r["id"]] = {"all": b, "interactable": None}
    return ref


def ioa(pred, ref):
    """Share of each predicted box covered by its best-covering reference box."""
    if len(pred) == 0 or len(ref) == 0:
        return np.zeros(len(pred))
    x1 = np.maximum(pred[:, None, 0], ref[None, :, 0]); y1 = np.maximum(pred[:, None, 1], ref[None, :, 1])
    x2 = np.minimum(pred[:, None, 2], ref[None, :, 2]); y2 = np.minimum(pred[:, None, 3], ref[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    return (inter / np.maximum(area[:, None], 1e-12)).max(1)


def overlay(row, boxes, scores, out):
    from PIL import Image, ImageDraw

    img = Image.open(paths.DATA / row["path"]).convert("RGB")
    w, h = img.size
    d = ImageDraw.Draw(img)
    lw = max(2, w // 900)
    for (x1, y1, x2, y2), s in sorted(zip(boxes, scores), key=lambda t: t[1]):
        k = next(i for i, (lo, hi) in enumerate(BANDS) if lo <= s < hi)
        if COLORS[k]:
            d.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=COLORS[k], width=lw)
    img.thumbnail((1800, 1800))
    img.save(out, quality=88)


def main():
    rng = random.Random(0)
    train = load_train()
    sample = {"web": rng.sample([r for r in train if r["source"] == "screenparse"], N_PER_DOMAIN),
              "desktop": rng.sample([r for r in train if r["source"] != "screenparse"], N_PER_DOMAIN)}
    ref = reference_boxes(sample["web"] + sample["desktop"])
    OVERLAYS.mkdir(parents=True, exist_ok=True)
    result = {"bands": BAND_NAMES, "n_images": {k: len(v) for k, v in sample.items()}, "domains": {}}
    for dom, rows in sample.items():
        acc = {b: collections.defaultdict(list) for b in BAND_NAMES}
        for r in rows:
            z = np.load(CACHE / "baseline" / f"{r['id']}.npz")
            boxes, scores, (h, w) = z["boxes"].astype(np.float64), z["scores"], z["size"]
            rb = ref.get(r["id"], {"all": np.zeros((0, 4)), "interactable": None})
            iou = iou_matrix(boxes, rb["all"]).max(1) if len(rb["all"]) else np.zeros(len(boxes))
            cov = ioa(boxes, rb["all"])
            if rb["interactable"] is not None and rb["interactable"].any():
                iou_i = iou_matrix(boxes, rb["all"][rb["interactable"]]).max(1)
            else:
                iou_i = None
            s2 = SCALE[r["source"]] ** 2
            area_logical = (boxes[:, 2] - boxes[:, 0]) * w * (boxes[:, 3] - boxes[:, 1]) * h / s2
            for k, (lo, hi) in enumerate(BANDS):
                m = (scores >= lo) & (scores < hi)
                a = acc[BAND_NAMES[k]]
                a["count"].append(int(m.sum()))
                a["iou50"] += list(iou[m] >= 0.5)
                a["covered70"] += list(cov[m] >= 0.7)
                if iou_i is not None:
                    a["iou50_interactable"] += list(iou_i[m] >= 0.5)
                a["small"] += list(area_logical[m] < 32 * 32)
        out = {}
        for b, a in acc.items():
            n = sum(a["count"])
            out[b] = {"boxes_per_image": round(n / len(rows), 1),
                      "match_iou50": round(float(np.mean(a["iou50"])), 3) if n else None,
                      "covered_70pct": round(float(np.mean(a["covered70"])), 3) if n else None,
                      "match_iou50_interactable": round(float(np.mean(a["iou50_interactable"])), 3)
                      if a["iou50_interactable"] else None,
                      "small_share": round(float(np.mean(a["small"])), 3) if n else None}
        result["domains"][dom] = out
        print(f"\n== {dom} ({len(rows)} images)")
        print(f"{'band':22s} {'boxes/img':>9s} {'IoU>=.5':>8s} {'cov>=70%':>9s} {'IoU int.':>9s} {'small':>6s}")
        for b, o in out.items():
            print(f"{b:22s} {o['boxes_per_image']:9.1f} {o['match_iou50'] or 0:8.2f} {o['covered_70pct'] or 0:9.2f} "
                  f"{(o['match_iou50_interactable'] or 0):9.2f} {o['small_share'] or 0:6.2f}")
        for r in rng.sample(rows, 15):
            z = np.load(CACHE / "baseline" / f"{r['id']}.npz")
            overlay(r, z["boxes"], z["scores"], OVERLAYS / f"{dom}_{r['id'][:48]}.jpg")
    print("\n", save_result("threshold_study", result))
    print(" overlays:", OVERLAYS)


if __name__ == "__main__":
    main()
