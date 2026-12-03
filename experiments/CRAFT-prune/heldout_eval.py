"""Phase G step 1: finder + reader agreement on the 150-screen held-out subset (zs150) for every candidate.

    .venv/bin/python experiments/CRAFT-prune/heldout_eval.py [--only a,b]

fastparse-ocr-bench --labels baseline on zs150 (75 web + 75 desktop held-out screens, never train/calib/dev/test):
text recall, CER and box agreement against unpruned CRAFT + EasyOCR, plus finder time per screen (M5, 1 repeat,
spinning off in craft_onnx). Used to pick the finalist before the gold split is touched.
Writes results/craft_prune/phaseG_heldout.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, WEIGHTS, write_manifest, zs_subset  # noqa: E402
from sweep import bench  # noqa: E402

OUT = RESULTS / "phaseG_heldout.json"
O = WEIGHTS / "onnx"
CANDIDATES = {
    "craft_onnx_fp32": f"craft_onnx:model={O / 'baseline/fp32.onnx'}",
    "craft_onnx_int8": f"craft_onnx:model={O / 'baseline/int8.onnx'}",
    "p50_ft_fp32": f"craft_onnx:model={O / 'wanda_sp_50_unw_ph_ft/fp32.onnx'}",
    "p50_ft_int8": f"craft_onnx:model={O / 'wanda_sp_50_unw_ph_ft/int8.onnx'}",
    "p75_ft_fp32": f"craft_onnx:model={O / 'wanda_sp_75_unw_ph_ft/fp32.onnx'}",
    "p75_ft_int8": f"craft_onnx:model={O / 'wanda_sp_75_unw_ph_ft/int8.onnx'}",
    "paddle_db": "paddle_db",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    manifest = write_manifest("zs150", zs_subset(150), "zs150")
    for name, spec in CANDIDATES.items():
        if (a.only and name not in a.only.split(",")) or name in done:
            continue
        try:
            b = bench(spec, manifest, name)
        except subprocess.CalledProcessError as e:
            print(f"== {name} FAILED: {e}", flush=True)
            continue
        d = json.loads(Path(b["file"]).read_text())
        b["speed"], b["model_size_mb"] = (d.get("speed") or {}).get("overall"), d.get("model_size_mb")
        done[name] = {"finder": spec, **b}
        OUT.write_text(json.dumps(done, indent=1))
        rm, fm = b["reader_metrics"], b["finder_metrics"]
        print(f"== {name}: text recall {rm['text_recall']:.3f}, CER {rm['CER']:.3f}, box recall "
              f"{fm.get('ref_recall@0.5', float('nan')):.3f}", flush=True)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
