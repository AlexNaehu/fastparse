"""Phase G: zero-shot sweep (PLAN.md §7.5, decisions in FINDINGS.md).

    .venv/bin/python experiments/YOLO-prune/sweep.py            # everything below, resumable

Main grid: {magnitude, wanda_sp, flap (+compensation), random} x {10, 25, 50}% fewer FLOPs, every model
BatchNorm-recalibrated, each scored for fidelity (held-out, MPS) and CPU detector time (50-image timing set).
Curiosity check at 50%: FLAP with none / compensation only / recalibration only / both.
Writes results/yolo_prune/phaseG_sweep.json; models in weights/yolo_prune/<name>/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import prune as P  # noqa: E402
from common import RESULTS, save_result  # noqa: E402
from evaluate import run_fidelity, run_timing  # noqa: E402

CUTS = (0.10, 0.25, 0.50)
MAIN = (("magnitude", False), ("wanda_sp", False), ("flap", True), ("random", False))
OUT = RESULTS / "phaseG_sweep.json"


def name_of(method, cut, comp):
    return f"{method}_{int(round(cut * 100))}" + ("_comp" if comp else "")


def main():
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    yolo, base = P.load_baseline()
    stats = P.activation_stats(base)

    def build(method, cut, comp):
        """Prune (+compensation), save raw, recalibrate, save. Returns (raw path, recalibrated path, meta)."""
        name = name_of(method, cut, comp)
        rec = P.OUT_DIR / name / "model.pt"
        raw = P.OUT_DIR / (name + "_raw") / "model.pt"
        if rec.exists() and raw.exists():
            return raw, rec, json.loads((rec.parent / "pruning.json").read_text())
        t = time.time()
        m, meta = P.prune_to_flops(base, method, cut, stats, compensate=comp)
        meta["kept_by_layer"] = P.kept_fraction_by_layer(m, base)
        P.save_checkpoint(m, name + "_raw", meta, yolo)
        meta = {**meta, "bn_recalibrated": True, "build_s": round(time.time() - t)}
        P.save_checkpoint(P.recalibrate_bn(m), name, meta, yolo)
        return raw, rec, meta

    def record(key, entry):
        done[key] = entry
        OUT.write_text(json.dumps(done, indent=1))

    for cut in CUTS:
        for method, comp in MAIN:
            key = name_of(method, cut, comp)
            if key in done:
                continue
            raw, rec, meta = build(method, cut, comp)
            f = run_fidelity(rec, key, device="mps")
            t = run_timing(rec, key)["overall"]["detector"]
            record(key, {"method": method, "flops_cut_target": cut, "compensated": comp, "pruning": meta,
                         "fidelity": f, "cpu_ms_median": t["median"], "cpu_ms_p90": t["p90"]})
            print(f"== {key}: GFLOPs {meta['gflops']}, mAP50 {f['all']['mAP@0.5']:.4f}, "
                  f"recall {f['all']['recall@0.5']:.4f}, CPU {t['median']:.1f} ms", flush=True)

    # curiosity: FLAP at 50% with every combination of compensation and recalibration
    for comp in (False, True):
        raw, rec, _ = build("flap", 0.50, comp)
        for path, recal in ((raw, False), (rec, True)):
            key = f"ablation_flap_50_comp{int(comp)}_recal{int(recal)}"
            if key in done:
                continue
            f = run_fidelity(path, key, device="mps")
            record(key, {"compensated": comp, "bn_recalibrated": recal, "fidelity": f})
            print(f"== {key}: mAP50 {f['all'].get('mAP@0.5', 0.0):.4f}, recall {f['all']['recall@0.5']:.4f}", flush=True)
    save_result("phaseG_sweep", done)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
