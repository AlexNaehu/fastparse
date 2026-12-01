"""Phase D: evaluation harness (PLAN.md §5).

    .venv/bin/python experiments/YOLO-prune/evaluate.py sanity                       # harness checks on the baseline
    .venv/bin/python experiments/YOLO-prune/evaluate.py fidelity  --weights W --name N [--device mps]
    .venv/bin/python experiments/YOLO-prune/evaluate.py timing    --weights W --name N   # CPU, fixed 50-image set
    .venv/bin/python experiments/YOLO-prune/evaluate.py gold      --weights W --name N   # test split, gold labels

Fidelity: score a detector against the unpruned baseline's deployed boxes on the held-out list.
Gold: the same detector metrics fastparse-eval reports, on Regan's test split (needs the test screenshots:
scripts/fetch_weights.py --screens). Results go to results/yolo_prune/<kind>_<name>.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (BASELINE_WEIGHTS, DEPLOYED_CONF, MAP_CONF, env_info, fidelity, fmt_fidelity,  # noqa: E402
                    load_key, load_list, load_rgb, make_detector, predict, save_result, time_detector, timing_set)


def run_fidelity(weights, name, device="mps", rows=None, key="baseline"):
    rows = rows or load_list("heldout")
    det = make_detector(weights, device=device)
    t = time.time()
    preds = predict(det, rows)
    f = fidelity(preds, rows, load_key(rows, key))
    print(f"[fidelity] {name} on {len(rows)} held-out images ({device}, {time.time() - t:.0f} s)\n{fmt_fidelity(f)}")
    save_result(f"fidelity_{name}", {"weights": str(weights), "device": device, "key": key, "n": len(rows),
                                     "fidelity": f})
    return f


def run_timing(weights, name):
    det = make_detector(weights, device="cpu")
    rows = timing_set()
    res = time_detector(det, [(r["id"], load_rgb(r)) for r in rows])
    o = res["overall"]
    print(f"[timing] {name}: detector median {o['detector']['median']:.1f} ms, p90 {o['detector']['p90']:.1f} ms "
          f"(inference {o['detector.inference']['median']:.1f} ms) on {len(rows)} held-out images, CPU")
    save_result(f"timing_{name}", {"weights": str(weights), "env": env_info(), **res})
    return res


def run_gold(weights, name, device="cpu"):
    """Detector metrics against the gold test labels, computed exactly as fastparse-eval does (one detect call at
    conf 0.001 for mAP, one at the deployed threshold for recall/precision)."""
    from fastparse.eval.data import load_samples
    from fastparse.eval.metrics import detector_metrics
    from fastparse.timing import StageTimer

    samples = [s for s in load_samples("test") if s.label_path]
    missing = [s.id for s in samples if not s.image_path.exists()]
    if missing:
        sys.exit(f"{len(missing)} test screenshots missing; run scripts/fetch_weights.py --screens (needs HF access)")
    det = make_detector(weights, device=device)
    items = []
    for s in samples:
        img = np.asarray(s.load_image())
        items.append((s.load_label(), det.detect(img, StageTimer(), conf=MAP_CONF), det.detect(img, StageTimer()),
                      s.scale))
    from common import coco_map_1000

    res = {}
    for dom, keep in (("all", lambda s: True), ("web", lambda s: s.source == "web"),
                      ("desktop", lambda s: s.source != "web")):
        it = [x for s, x in zip(samples, items) if keep(s)]
        res[dom] = {**detector_metrics(it), "mAP@0.5:0.95_1000": coco_map_1000(it)}
        print(f"[gold] {name} {dom:8s}: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                     for k, v in res[dom].items()))
    save_result(f"gold_{name}", {"weights": str(weights), "device": device, "detector": res})
    return res


def sanity():
    """1) cached key vs itself -> AP 1.0 (harness logic); 2) fresh MPS rerun vs MPS key (determinism);
    3) CPU baseline vs MPS key (device noise floor); 4) baseline CPU timing on the fixed timing set."""
    rows = load_list("heldout")
    key = load_key(rows)
    f1 = fidelity(key, rows, key)
    print(f"[sanity 1] cached baseline vs itself (expect 1.0)\n{fmt_fidelity(f1)}")
    f2 = run_fidelity(BASELINE_WEIGHTS, "baseline_mps_rerun", device="mps", rows=rows)
    f3 = run_fidelity(BASELINE_WEIGHTS, "baseline_cpu_vs_mpskey", device="cpu", rows=rows)
    t = run_timing(BASELINE_WEIGHTS, "baseline")
    save_result("phaseD_sanity", {"self": f1, "mps_rerun": f2, "cpu_vs_mps_key": f3,
                                  "baseline_timing_median_ms": t["overall"]["detector"]["median"]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["sanity", "fidelity", "timing", "gold"])
    ap.add_argument("--weights", default=str(BASELINE_WEIGHTS))
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.kind == "sanity":
        sanity()
    elif a.kind == "fidelity":
        run_fidelity(a.weights, a.name, device=a.device or "mps")
    elif a.kind == "timing":
        run_timing(a.weights, a.name)
    else:
        run_gold(a.weights, a.name, device=a.device or "cpu")
