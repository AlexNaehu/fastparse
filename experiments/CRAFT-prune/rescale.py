"""Phase C follow-up: threshold-free map fidelity and re-scaled thresholds for the zero-shot models.

    .venv/bin/python experiments/CRAFT-prune/rescale.py [--models a,b] [--calib 32] [--corr 30]

Why: pruned CRAFT maps keep their shape but lose height (wanda_sp_25: region pixels > 0.8 fell from 2,216 to 150 on
one screen, affinity never reached the 0.4 link threshold), so with the baseline's fixed thresholds every zero-shot
model scores ~0 and methods can't be compared.
1. Map correlation: Pearson r between the model's and the baseline's region and affinity maps, per image, on the
   first --corr images of the zs150 subset (median over images). No thresholds involved.
2. Re-scaled thresholds: on --corr calibration images (calib_prune, never held-out), pick text_threshold, low_text
   and link_threshold so the same fraction of pixels passes each as passes the baseline's 0.8 / 0.4 / 0.4 (quantile
   matching: the output-side counterpart of BatchNorm recalibration). Then fastparse-ocr-bench on zs150 with them.
Writes results/craft_prune/phaseC_rescaled.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DETECT, RESULTS, WEIGHTS, load_list, load_rgb, preprocess, zs_subset  # noqa: E402

OUT = RESULTS / "phaseC_rescaled.json"
MIN_CORR = 0.6  # below this region-map correlation, OCR with re-scaled thresholds is not run


def session(name):
    import onnxruntime as ort

    return ort.InferenceSession(str(WEIGHTS / "onnx" / name / "fp32.onnx"), providers=["CPUExecutionProvider"])


def maps(sess, xs):
    return [sess.run(None, {"x": x})[0][0] for x in xs]


def main():
    import subprocess

    from sweep import BENCH_OUT, PY, bench  # noqa: F401
    from common import write_manifest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="")
    ap.add_argument("--calib", type=int, default=32)
    ap.add_argument("--corr", type=int, default=30)
    a = ap.parse_args()
    sweep = json.loads((RESULTS / "phaseC_sweep.json").read_text())
    models = a.models.split(",") if a.models else [k for k in sweep if k != "baseline"]
    done = json.loads(OUT.read_text()) if OUT.exists() else {}

    calib_x = [preprocess(load_rgb(r))[0] for r in load_list("calib_prune")[: a.calib]]
    held_x = [preprocess(load_rgb(r))[0] for r in zs_subset(150)[: a.corr]]
    base = session("baseline")
    base_calib, base_held = maps(base, calib_x), maps(base, held_x)
    pooled = lambda ms, c: np.concatenate([m[..., c].ravel() for m in ms])  # noqa: E731
    br, ba = pooled(base_calib, 0), pooled(base_calib, 1)
    frac = {"text_threshold": float((br > DETECT["text_threshold"]).mean()),
            "low_text": float((br > DETECT["low_text"]).mean()),
            "link_threshold": float((ba > DETECT["link_threshold"]).mean())}
    print("baseline pixel fractions above threshold (calib):", frac, flush=True)
    manifest = write_manifest("zs150", zs_subset(150), "zs150")

    for name in models:
        if name in done:
            continue
        s = session(name)
        held = maps(s, held_x)
        corr = {c: float(np.median([np.corrcoef(h[..., i].ravel(), b[..., i].ravel())[0, 1]
                                    for h, b in zip(held, base_held)])) for i, c in enumerate(("region", "affinity"))}
        cal = maps(s, calib_x)
        r, af = pooled(cal, 0), pooled(cal, 1)
        thr = {"text_threshold": float(np.quantile(r, 1 - frac["text_threshold"])),
               "low_text": float(np.quantile(r, 1 - frac["low_text"])),
               "link_threshold": float(np.quantile(af, 1 - frac["link_threshold"]))}
        spec = (f"craft_onnx:model={WEIGHTS / 'onnx' / name / 'fp32.onnx'},"
                + ",".join(f"{k}={v:.4f}" for k, v in thr.items()))
        print(f"[{name}] map r region {corr['region']:.3f} affinity {corr['affinity']:.3f}; thresholds "
              + ", ".join(f"{k} {v:.3f}" for k, v in thr.items()), flush=True)
        if corr["region"] < MIN_CORR:
            # the map is mostly destroyed, not just rescaled: thresholds land near 0.05 and give junk boxes (some
            # empty, which crash EasyOCR's reader: wanda_sp_50, region r 0.32). OCR on it measures nothing.
            done[name] = {"map_corr": corr, "thresholds": thr, "bench": None,
                          "skipped": f"region map r {corr['region']:.2f} < {MIN_CORR}"}
            OUT.write_text(json.dumps(done, indent=1))
            print(f"== {name}: OCR skipped (region r < {MIN_CORR})", flush=True)
            continue
        try:
            b = bench(spec, manifest, name + "_rescaled")
        except subprocess.CalledProcessError as e:
            done[name] = {"map_corr": corr, "thresholds": thr, "bench": None, "skipped": f"ocr-bench failed: {e}"}
            OUT.write_text(json.dumps(done, indent=1))
            print(f"== {name}: ocr-bench failed", flush=True)
            continue
        done[name] = {"map_corr": corr, "thresholds": thr, "bench": b}
        OUT.write_text(json.dumps(done, indent=1))
        rm, fm = b["reader_metrics"], b["finder_metrics"]
        print(f"== {name} rescaled: text recall {rm['text_recall']:.3f}, CER {rm['CER']:.3f}, box recall "
              f"{fm.get('ref_recall@0.5', float('nan')):.3f}", flush=True)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
