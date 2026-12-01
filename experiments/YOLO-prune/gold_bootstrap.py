"""Phase J: paired bootstrap over gold test screens (is a model's gold difference vs the baseline real?).

    .venv/bin/python experiments/YOLO-prune/gold_bootstrap.py [--n 300]

Detections are computed once per model (ONNX, CPU, exactly as run_gold), then screens are resampled with
replacement; each resample scores every model on the same screens, so the difference is paired.
Writes results/yolo_prune/gold_bootstrap.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import MAP_CONF, coco_map_1000, make_detector, save_result  # noqa: E402

MODELS = ["baseline_onnx_fp32", "wanda_sp_50_ft_onnx_fp32", "wanda_sp_50_ft_onnx_int8"]  # baseline + finalist


def main():
    from fastparse.eval.data import load_samples
    from fastparse.eval.metrics import detector_metrics
    from fastparse.timing import StageTimer

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    samples = [s for s in load_samples("test") if s.label_path]
    imgs = [np.asarray(s.load_image()) for s in samples]
    items = {}
    for key in MODELS:
        m, p = key.rsplit("_onnx_", 1)
        det = make_detector(f"weights/yolo_prune/onnx/{m}/{p}.onnx", device="cpu")
        items[key] = [(s.load_label(), det.detect(im, StageTimer(), conf=MAP_CONF), det.detect(im, StageTimer()),
                       s.scale) for s, im in zip(samples, imgs)]
        print("detected", key, flush=True)

    def score(it):
        d = detector_metrics(it)
        return {"mAP@0.5": d["mAP@0.5"], "recall@0.5": d["recall@0.5"], "mAP@0.5:0.95_1000": coco_map_1000(it)}

    rng = np.random.default_rng(0)
    n = len(samples)
    draws = {k: [] for k in MODELS}
    for b in range(a.n):
        idx = rng.integers(0, n, n)
        for k in MODELS:
            draws[k].append(score([items[k][i] for i in idx]))
        if (b + 1) % 50 == 0:
            print(f"bootstrap {b + 1}/{a.n}", flush=True)
    out = {}
    for k in MODELS:
        out[k] = {}
        for metric in ("mAP@0.5", "recall@0.5", "mAP@0.5:0.95_1000"):
            diff = np.array([d[metric] for d in draws[k]]) - np.array([d[metric] for d in draws["baseline_onnx_fp32"]])
            out[k][metric] = {"point": score(items[k])[metric],
                              "diff_vs_baseline_fp32_ci95": [float(np.percentile(diff, 2.5)),
                                                             float(np.percentile(diff, 97.5))],
                              "p_diff_le_0": float((diff <= 0).mean())}
        print(k, {m: (round(v["point"], 4), [round(x, 4) for x in v["diff_vs_baseline_fp32_ci95"]])
                  for m, v in out[k].items()}, flush=True)
    save_result("gold_bootstrap", {"n_boot": a.n, "n_screens": n, "models": out})


if __name__ == "__main__":
    main()
