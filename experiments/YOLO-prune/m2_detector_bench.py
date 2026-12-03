"""Icon-detector benchmark for the poster: latency and gold accuracy of every detector, on ONE machine.

Meant to be run once on the team's CPU reference (Ayman's M2 Pro), plugged in, with nothing else running:

    git pull && .venv/bin/pip install onnxruntime==1.32.0          # ONNX Runtime, if not installed yet
    .venv/bin/python experiments/YOLO-prune/m2_detector_bench.py --fetch     # downloads anything missing, then runs

About 20-30 minutes. Each detector runs in its own fresh process, one after another, on the 150 labeled test
screenshots:
  latency  detector stage only (preprocess + inference + postprocess, as fastparse-eval times it), CPU,
           2 untimed warm-up runs, then 3 timed runs per screenshot (PyTorch at the 8 threads
           Ultralytics sets, ONNX Runtime at its default); per-screenshot median, then median and p90
           across the 150 screenshots
  gold     the detector metrics fastparse-eval reports against the hand labels (mAP@0.5 etc.)

Detectors (all at 1280 px):
  baseline_torch_fp32     OmniParser V2's YOLO11-m, PyTorch FP32 (what omniparser_v2 ships)
  baseline_onnx_fp32      the same model in ONNX Runtime FP32 (separates the runtime switch from the model change)
  pruned_onnx_int8        YOLO-prune finalist: Wanda-sp 50% FLOPs, distilled from the baseline, ONNX Runtime INT8
  distilled_onnx_int8     Landon's distilled YOLO11-s student, ONNX Runtime INT8 (same quantization recipe as
                          pruned_onnx_int8: experiments/YOLO-prune/quantize.py, --models distill_yolo11s)

Results: results/detector_bench/<host>_<time>/ with one JSON per detector (full timing and metrics, environment)
and summary.md (the poster table). Commit and push that folder.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fastparse import paths  # noqa: E402

DETECTORS = {
    "baseline_torch_fp32": paths.WEIGHTS / "icon_detect" / "model.pt",
    "baseline_onnx_fp32": paths.WEIGHTS / "yolo_prune" / "final" / "baseline_fp32.onnx",
    "pruned_onnx_int8": paths.WEIGHTS / "yolo_prune" / "final" / "wanda_sp_50_ft_int8.onnx",
    "distilled_onnx_int8": paths.WEIGHTS / "distill" / "yolo11s_1280_omniparser_kd" / "best_int8_openvino_model",
}
LABELS = {
    "baseline_torch_fp32": "YOLO11-m, PyTorch FP32 (baseline)",
    "baseline_onnx_fp32": "YOLO11-m, ONNX FP32",
    "pruned_onnx_int8": "Pruned YOLO11-m, ONNX INT8",
    "distilled_onnx_int8": "Distilled YOLO11-s, ONNX INT8",
}
OUT_ROOT = paths.ROOT / "results" / "detector_bench"


def environment() -> dict:
    import onnxruntime
    import torch
    import ultralytics

    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=paths.ROOT).stdout.strip()
    return {"host": platform.node(), "cpu": cpu, "os": platform.platform(), "logical_cores": os.cpu_count(),
            "python": platform.python_version(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "onnxruntime": onnxruntime.__version__, "ultralytics": ultralytics.__version__, "git_commit": git,
            "weights_rev": paths.TEAM_WEIGHTS_REV, "power": power_source()}


def power_source() -> str:
    if sys.platform != "darwin":
        return "unknown"
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC" if "AC Power" in out else "battery" if "Battery Power" in out else "unknown"


# --------------------------------------------------------------------------- preflight

def missing_inputs() -> list[str]:
    from fastparse.eval.data import load_samples

    miss = [f"weights: {w.relative_to(paths.ROOT)}" for w in DETECTORS.values() if not w.exists()]
    samples = [s for s in load_samples("test") if s.label_path]
    if len(samples) != 150 or any(not s.image_path.exists() for s in samples):
        miss.append("test screenshots: data/screens/test/ (150 labeled)")
    return miss


def fetch():
    py = sys.executable
    if not DETECTORS["baseline_torch_fp32"].exists():
        subprocess.run([py, "scripts/setup_third_party.py"], cwd=paths.ROOT, check=True)
    subprocess.run([py, "scripts/fetch_weights.py", "yolo_prune", "distill"], cwd=paths.ROOT, check=True)
    subprocess.run([py, "scripts/fetch_weights.py", "--screens"], cwd=paths.ROOT, check=True)


# --------------------------------------------------------------------------- one detector (child process)

def run_one(name: str, out_dir: Path, limit: int | None = None):
    import numpy as np
    from common import MAP_CONF, make_detector, time_detector
    from fastparse.eval.data import load_samples
    from fastparse.eval.metrics import detector_metrics
    from fastparse.timing import StageTimer

    # weights = DETECTORS[name]
    # samples = [s for s in load_samples("test") if s.label_path][:limit]
    # images = [(s.id, np.asarray(s.load_image())) for s in samples]
    # det = make_detector(weights, device="cpu")
    from fastparse.components.omniparser_v2 import YoloDetector

    weights = DETECTORS[name]
    samples = [s for s in load_samples("test") if s.label_path][:limit]
    images = [(s.id, np.asarray(s.load_image())) for s in samples]
    det = YoloDetector(weights, device="cpu", imgsz=1280)

    t0 = time.time()
    timing = time_detector(det, images, warmup=2, repeats=3)
    t_time = time.time() - t0
    med = timing["overall"]["detector"]["median"]
    print(f"[{name}] latency: median {med:.1f} ms, p90 {timing['overall']['detector']['p90']:.1f} ms "
          f"({t_time:.0f} s)", flush=True)

    # gold: one call at the low mAP threshold, one at the deployed threshold (as fastparse-eval does)
    items = [(s.load_label(), det.detect(img, StageTimer(), conf=MAP_CONF), det.detect(img, StageTimer()), s.scale)
             for s, (_, img) in zip(samples, images)]
    gold = {}
    for dom, keep in (("all", lambda s: True), ("web", lambda s: s.source == "web"),
                      ("desktop", lambda s: s.source != "web")):
        gold[dom] = detector_metrics([x for s, x in zip(samples, items) if keep(s)])
    print(f"[{name}] gold: mAP@0.5 {gold['all']['mAP@0.5']:.4f}, mAP@0.5:0.95 {gold['all']['mAP@0.5:0.95']:.4f}, "
          f"recall@0.5 {gold['all']['recall@0.5']:.4f}", flush=True)

    # size_mb = round(weights.stat().st_size / 1e6, 1)
    total_bytes = sum(f.stat().st_size for f in weights.rglob("*") if f.is_file()) if weights.is_dir() else weights.stat().st_size
    size_mb = round(total_bytes / 1e6, 1)
    (out_dir / f"{name}.json").write_text(json.dumps(
        {"detector": name, "label": LABELS[name], "weights": str(weights.relative_to(paths.ROOT)), "size_mb": size_mb,
         "imgsz": 1280, "n_screens": len(samples), "protocol": {"warmup": 2, "repeats": 3, "map_conf": MAP_CONF},
         "env": environment(), "timing": timing, "gold": gold}, indent=1))  # env after inference: real thread count


# --------------------------------------------------------------------------- driver

def summarize(out_dir: Path, names: list[str]):
    rows, threads, n_screens = [], set(), set()
    for n in names:
        f = out_dir / f"{n}.json"
        if not f.exists():
            rows.append(f"| {LABELS[n]} | failed | | | | |")
            continue
        r = json.loads(f.read_text())
        threads.add(r["env"]["torch_threads"]); n_screens.add(r["n_screens"])
        t, g = r["timing"]["overall"]["detector"], r["gold"]["all"]
        rows.append(f"| {r['label']} | {r['size_mb']} MB | {t['median']:.1f} | {t['p90']:.1f} | "
                    f"{g['mAP@0.5']:.3f} | {g['mAP@0.5:0.95']:.3f} |")
    env = json.loads((out_dir / "env.json").read_text())
    md = "\n".join([
        f"# Icon detector benchmark ({env['cpu']}, {env['host']})", "",
        f"{datetime.now():%Y-%m-%d %H:%M}, power: {env['power']}, git {env['git_commit'][:7]}, weights "
        f"{env['weights_rev'][:7]}, torch {env['torch']} ({'/'.join(map(str, sorted(threads)))} threads at inference), onnxruntime "
        f"{env['onnxruntime']}.", "",
        f"Detector stage only, CPU, {'/'.join(map(str, sorted(n_screens)))} labeled test screenshots at 1280 px; "
        "gold = hand labels.", "",
        "| Detector | Size | CPU ms (median) | CPU ms (p90) | Gold mAP@0.5 | Gold mAP@0.5:0.95 |",
        "|---|---|---|---|---|---|", *rows, ""])
    (out_dir / "summary.md").write_text(md)
    print("\n" + md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download missing weights and test screenshots first")
    ap.add_argument("--detectors", default=",".join(DETECTORS), help="comma-separated subset")
    ap.add_argument("--limit", type=int, help="only the first N screenshots (smoke test; results not comparable)")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        return run_one(a.one, Path(a.out), a.limit)

    names = a.detectors.split(",")
    if a.fetch:
        fetch()
    miss = missing_inputs()
    if miss:
        sys.exit("missing:\n  " + "\n  ".join(miss) + "\nrerun with --fetch (needs Hugging Face access)")
    env = environment()
    if env["power"] != "AC":
        print(f"WARNING: power source is {env['power']}; plug in for comparable timings", flush=True)
    out_dir = OUT_ROOT / f"{env['host'].split('.')[0]}_{datetime.now():%Y%m%d-%H%M%S}{'_smoke' if a.limit else ''}"
    out_dir.mkdir(parents=True)
    env.pop("torch_threads")  # set by Ultralytics when a model loads; recorded per detector instead
    (out_dir / "env.json").write_text(json.dumps(env, indent=1))
    print(f"{env['cpu']}: {len(names)} detectors -> {out_dir.relative_to(paths.ROOT)}", flush=True)
    for n in names:  # a fresh process per detector: no shared caches, threads or memory between runs
        cmd = [sys.executable, __file__, "--one", n, "--out", str(out_dir)] + (["--limit", str(a.limit)] if a.limit else [])
        rc = subprocess.run(cmd, cwd=paths.ROOT).returncode
        if rc:
            print(f"[{n}] FAILED (exit {rc}); continuing", flush=True)
    summarize(out_dir, names)


if __name__ == "__main__":
    main()
