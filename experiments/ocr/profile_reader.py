"""Where the EasyOCR text reader spends its time, per screenshot, on cached CRAFT boxes.

    python experiments/ocr/profile_reader.py --split test            # timing only: no labels are read
    python experiments/ocr/profile_reader.py --split dev --limit 3

Runs the baseline reader exactly as fastparse's EasyOCRReader does (same Reader, same recognize call), with
timers wrapped around EasyOCR's own steps:

- crop:      get_image_list (crop each line, resize to 64 px high)
- collate:   AlignCollate (PIL bicubic resize, normalize, pad every line to the widest line on the screen)
- cnn / pool / lstm / linear: the recognizer's four submodules (forward hooks)
- loader+decode: the rest of recognizer_predict (DataLoader overhead, softmax, greedy CTC decode)
Note: on CPU, EasyOCR's recognize reads one line per get_text call (batch_size is ignored), each with its
own DataLoader, and pads each line only to the next multiple of 64 px of its own width.

- 2nd pass:  how many lines get re-read with contrast adjustment (confidence < contrast_ths) and the time
- padding:   share of the CNN's input columns that are padding, not text

Writes results/ocr_bench/profile_reader_<split>_<time>.json and prints a summary.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastparse import paths  # noqa: E402
from fastparse.eval.data import load_samples  # noqa: E402
from fastparse.eval.ocr_bench import cached_boxes  # noqa: E402


class Prof:
    def __init__(self):
        self.ms = defaultdict(float)
        self.n = defaultdict(int)

    def add(self, k, ms, n=1):
        self.ms[k] += ms
        self.n[k] += n

    def reset(self):
        self.ms.clear()
        self.n.clear()


def instrument(reader, prof: Prof):
    """Wrap EasyOCR's steps with timers. Returns nothing; patches modules in place."""
    import easyocr.easyocr as eo
    import easyocr.recognition as rec

    orig_gil = eo.get_image_list

    def get_image_list(*a, **k):
        t = time.perf_counter()
        out = orig_gil(*a, **k)
        prof.add("crop", 1000 * (time.perf_counter() - t))
        return out
    eo.get_image_list = get_image_list

    orig_call = rec.AlignCollate.__call__

    def collate(self, batch):
        batch = list(batch)
        t = time.perf_counter()
        out = orig_call(self, batch)
        prof.add("collate", 1000 * (time.perf_counter() - t))
        for im in batch:  # useful (text) columns vs padded columns, as AlignCollate computes them
            w, h = im.size
            prof.add("cols_text", 0, min(self.imgW, math.ceil(self.imgH * w / float(h))))
            prof.add("cols_total", 0, self.imgW)
        return out
    rec.AlignCollate.__call__ = collate

    orig_pred, orig_get_text = rec.recognizer_predict, eo.get_text
    calls = {"n": 0}  # recognizer_predict calls within the current get_text: the 2nd one is the contrast pass

    def predict(model, converter, loader, *a, **k):
        calls["n"] += 1
        t = time.perf_counter()
        out = orig_pred(model, converter, loader, *a, **k)
        prof.add("pass2" if calls["n"] > 1 else "pass1", 1000 * (time.perf_counter() - t), len(out))
        return out
    rec.recognizer_predict = predict

    def get_text(*a, **k):  # on CPU EasyOCR calls this once per line
        calls["n"] = 0
        t = time.perf_counter()
        out = orig_get_text(*a, **k)
        prof.add("get_text", 1000 * (time.perf_counter() - t))
        return out
    eo.get_text = get_text

    model = reader.recognizer
    for name in ("FeatureExtraction", "AdaptiveAvgPool", "SequenceModeling", "Prediction"):
        mod = getattr(model, name)
        start = {}
        mod.register_forward_pre_hook(lambda m, i, s=start: s.__setitem__("t", time.perf_counter()))
        mod.register_forward_hook(lambda m, i, o, s=start, n=name: prof.add(n, 1000 * (time.perf_counter() - s["t"])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--finder", default="craft", help="cached finder boxes to read")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "ocr_bench")
    args = ap.parse_args()

    from fastparse.components.ocr_parts import EasyOCRReader, is_axis_aligned
    from easyocr.utils import reformat_input

    samples = load_samples(args.split, labeled_only=False)[:args.limit]
    boxes = cached_boxes(args.finder, samples, "cpu")
    reader = EasyOCRReader("cpu")  # the baseline reader (FP32 on ARM)
    prof = Prof()
    instrument(reader.reader, prof)

    def run(s):
        img = np.asarray(s.load_image())
        t = time.perf_counter()
        reader.read(img, boxes[s.id])
        return 1000 * (time.perf_counter() - t)

    run(samples[0])  # warmup
    rows = []
    for i, s in enumerate(samples):
        prof.reset()
        total = run(s)
        m = dict(prof.ms)
        model = sum(m.get(k, 0) for k in ("FeatureExtraction", "AdaptiveAvgPool", "SequenceModeling", "Prediction"))
        passes = m.get("pass1", 0) + m.get("pass2", 0)
        row = {"id": s.id, "lines": prof.n["pass1"], "lines_pass2": prof.n["pass2"], "total": total,
               "crop": m.get("crop", 0), "collate": m.get("collate", 0),
               "cnn": m.get("FeatureExtraction", 0), "pool": m.get("AdaptiveAvgPool", 0),
               "lstm": m.get("SequenceModeling", 0), "linear": m.get("Prediction", 0),
               "loader_decode": passes - model - m.get("collate", 0), "pass2": m.get("pass2", 0),
               "other": total - passes - m.get("crop", 0),
               "pad_share": 1 - prof.n["cols_text"] / max(1, prof.n["cols_total"])}
        rows.append(row)
        print(f"[{i + 1}/{len(samples)}] {s.id:28s} lines={row['lines']:4d} 2nd={row['lines_pass2']:3d} "
              f"total={total:7.0f} cnn={row['cnn']:6.0f} lstm={row['lstm']:5.0f} pad={row['pad_share']:.0%}",
              flush=True)

    keys = ["crop", "collate", "cnn", "pool", "lstm", "linear", "loader_decode", "other"]
    tot = sum(r["total"] for r in rows)
    share = {k: sum(r[k] for r in rows) / tot for k in keys}
    lines = sum(r["lines"] for r in rows)
    summary = {
        "screens": len(rows), "lines": lines, "lines_pass2": sum(r["lines_pass2"] for r in rows),
        "median_total_ms": float(np.median([r["total"] for r in rows])),
        "ms_per_line": tot / max(1, lines), "share": share,
        "pass2_share_of_time": sum(r["pass2"] for r in rows) / tot,
        "pad_share_median": float(np.median([r["pad_share"] for r in rows])),
        "pad_share_overall": None,
    }
    import torch
    out = {"run": f"profile_reader_{args.split}", "split": args.split, "finder": args.finder,
           "time": dt.datetime.now().isoformat(timespec="seconds"), "torch_threads": torch.get_num_threads(),
           "summary": summary, "per_image": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"profile_reader_{args.split}_{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(out, indent=1))

    print(f"\n{len(rows)} screenshots, {lines} lines, median {summary['median_total_ms']:.0f} ms/screen, "
          f"{summary['ms_per_line']:.1f} ms/line")
    for k in keys:
        print(f"  {k:14s} {share[k]:6.1%}")
    print(f"  2nd pass: {summary['lines_pass2']} lines re-read, {summary['pass2_share_of_time']:.1%} of time")
    print(f"  padding: median {summary['pad_share_median']:.0%} of CNN input columns are padding")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
