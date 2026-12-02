"""Phase C: zero-shot curve (PLAN.md §7.2), resumable.

    .venv/bin/python experiments/CRAFT-prune/sweep.py

Models (all with FLAP bias compensation + BatchNorm recalibration, ONNX FP32):
  wanda_sp and magnitude, latency-weighted, at 25 / 50 / 75% fewer FLOPs; wanda_sp 50% unweighted (does latency
  weighting help?); random 50% (sanity floor).
Each: ORT FP32 timing on the 50-image held-out timing set (own process, export.py timing) and
fastparse-ocr-bench --labels baseline on the fixed 150-image held-out subset (own process, repeats 1).
Writes results/craft_prune/phaseC_sweep.json.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, WEIGHTS, save_result, write_manifest, zs_subset  # noqa: E402

PY = sys.executable
EXP = Path(__file__).parent
OUT = RESULTS / "phaseC_sweep.json"
BENCH_OUT = RESULTS / "ocr_bench"
GRID = [(m, c, True) for c in (0.25, 0.50, 0.75) for m in ("wanda_sp", "magnitude")] + \
       [("wanda_sp", 0.50, False), ("random", 0.50, False), ("wanda_sp", 0.75, False)]
GRID = [(*g, False) for g in GRID] + [("wanda_sp", 0.50, False, True), ("wanda_sp", 0.75, False, True)]  # + head kept


def name_of(method, cut, weighted, head=False):
    return (f"{method}_{int(round(cut * 100))}" + ("" if weighted or method == "random" else "_unw")
            + ("_ph" if head else ""))


def bench(finder: str, manifest: Path, tag: str) -> dict:
    before = set(glob.glob(str(BENCH_OUT / "*.json")))
    cmd = [PY, "-c", "import sys; from fastparse.eval.ocr_bench import main; main(sys.argv[1:])",
           "--split", "zs150", "--manifest", str(manifest), "--labels", "baseline", "--finder", finder,
           "--reader", "easyocr", "--warmup", "0", "--repeats", "1", "--out", str(BENCH_OUT)]
    subprocess.run(cmd, check=True)
    new = sorted(set(glob.glob(str(BENCH_OUT / "*.json"))) - before, key=os.path.getmtime)
    d = json.loads(Path(new[-1]).read_text())
    return {"file": new[-1], "finder_metrics": d["finder_metrics"], "reader_metrics": d["reader_metrics"]}


def main():
    import prune as P

    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    manifest = write_manifest("zs150", zs_subset(150), "zs150")

    def record(k, v):
        done[k] = v
        OUT.write_text(json.dumps(done, indent=1))

    if "baseline" not in done:  # also builds the cached baseline labels for the subset
        record("baseline", {"bench": bench(f"craft_onnx:model={WEIGHTS / 'onnx/baseline/fp32.onnx'}", manifest,
                                           "baseline")})
    stats = P.activation_stats(P.load_base())
    for method, cut, weighted, head in GRID:
        key = name_of(method, cut, weighted, head)
        if key in done:
            continue
        t = time.time()
        path, meta = P.build(key, method, cut, stats, weighted=weighted and method != "random", protect_head=head)
        subprocess.run([PY, str(EXP / "export.py"), "export", "--model", key], check=True)
        subprocess.run([PY, "-u", str(EXP / "export.py"), "timing", "--model", key, "--variant", "onnx_fp32"],
                       check=True)
        timing = json.loads((RESULTS / f"phaseB_{key}.json").read_text())["timing_isolated"]["onnx_fp32"]
        b = bench(f"craft_onnx:model={WEIGHTS / 'onnx' / key / 'fp32.onnx'}", manifest, key)
        rec = {"pruning": meta, "timing_onnx_fp32": timing, "bench": b, "build_s": round(time.time() - t)}
        record(key, rec)
        rm, fm = b["reader_metrics"], b["finder_metrics"]
        print(f"== {key}: GMACs {meta['gmacs_1088x1920']} (cut {meta['flops_cut']:.0%}), ORT FP32 forward "
              f"{timing['forward_ms_median']:.0f} ms, find {timing['find_ms_median']:.0f} ms | text recall "
              f"{rm['text_recall']:.3f}, CER {rm['CER']:.3f}, box recall {fm.get('ref_recall@0.5', float('nan')):.3f}",
              flush=True)
    save_result("phaseC_sweep", done)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
