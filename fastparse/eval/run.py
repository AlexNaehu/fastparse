"""Shared evaluation script. Everyone reports numbers from this, on the same data and hardware.

    fastparse-eval --pipeline omniparser_v2 --device cpu --split test
    fastparse-eval --pipeline omniparser_v2 --device cuda --split test --tasks speed
    fastparse-eval --pipeline omniparser_v2 --split dev --tasks speed --limit 3   # quick check

Tasks: speed (ms per stage), detector (mAP, small-element recall), ocr (CER),
icons (label accuracy). Accuracy tasks use only labeled screenshots. Model size
is always reported. Writes results/<pipeline>_<device>_<time>.json (one file per
run) which scripts/make_tables.py turns into the report's LaTeX tables.

Timing protocol: models loaded first (not timed), ``--warmup`` untimed parses,
then ``--repeats`` timed parses per screenshot; we keep each screenshot's median
and report the median and 90th percentile across screenshots. CUDA is
synchronized at every stage boundary.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from fastparse import paths
from fastparse.eval import metrics
from fastparse.eval.data import load_samples
from fastparse.timing import StageTimer, summarize

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # we fork for sysctl/git after Florence-2 tokenizes

STAGE_ORDER = ["preprocess", "ocr", "ocr.det", "ocr.rec", "detector", "detector.preprocess",
               "detector.inference", "detector.postprocess", "merge", "caption", "caption.crop",
               "caption.preprocess", "caption.generate", "postprocess", "total", "annotate"]


def env_info(device: str) -> dict:
    import torch

    cpu = platform.processor()
    try:
        if sys.platform == "darwin":
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        elif Path("/proc/cpuinfo").exists():
            cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    info = {"host": platform.node(), "os": platform.platform(), "python": platform.python_version(), "cpu": cpu,
            "logical_cores": os.cpu_count(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "device": device, "omniparser_commit": paths.OMNIPARSER_COMMIT}
    if device.startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    for pkg in ("ultralytics", "transformers", "easyocr", "onnxruntime"):
        try:
            info[pkg] = __import__(pkg).__version__
        except Exception:
            pass
    try:
        info["git_commit"] = subprocess.check_output(["git", "-C", str(paths.ROOT), "rev-parse", "HEAD"],
                                                     text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        info["git_commit"] = None
    return info


def print_speed(summary: dict) -> None:
    from tabulate import tabulate

    overall = summary["overall"]
    groups = sorted(summary["by_complexity"])
    rows = []
    for s in [s for s in STAGE_ORDER if s in overall] + sorted(set(overall) - set(STAGE_ORDER)):
        name = ("  " + s) if "." in s else s
        rows.append([name, f"{overall[s]['median']:.0f}", f"{overall[s]['p90']:.0f}"] +
                    [f"{summary['by_complexity'][g].get(s, {}).get('median', 0):.0f}" for g in groups])
    print(tabulate(rows, headers=["stage (ms)", "median", "p90"] + [f"{g} (med)" for g in groups]))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--device", default="cpu", help="cpu | cuda | mps")
    ap.add_argument("--split", default="test")
    ap.add_argument("--manifest", type=Path, default=paths.DATA / "manifest.json")
    ap.add_argument("--tasks", default="speed,detector,ocr,icons")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N screenshots")
    ap.add_argument("--ids", default=None, help="comma-separated screenshot ids to run")
    ap.add_argument("--det-conf", type=float, default=0.001, help="score threshold for mAP (deployed one is used for recall)")
    ap.add_argument("--label-map", type=Path, default=None, help="JSON caption->label map for icon accuracy")
    ap.add_argument("--annotate", action="store_true", help="also time OmniParser's set-of-marks overlay")
    ap.add_argument("--out", type=Path, default=paths.RESULTS)
    ap.add_argument("--save-parses", action="store_true", help="write every parse to <run>/parses/")
    ap.add_argument("--finder", default=None, help="swap the pipeline's OCR for SplitOCR with this text finder "
                    "(fastparse/components/ocr_parts.py), e.g. craft:canvas_size=1280")
    ap.add_argument("--reader", default=None, help="text reader for SplitOCR, e.g. easyocr:qnnpack=True")
    args = ap.parse_args(argv)

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    from fastparse.pipeline import build_pipeline

    tasks = set(args.tasks.split(","))
    samples = load_samples(args.split, args.manifest)
    if args.ids:
        samples = [s for s in samples if s.id in set(args.ids.split(","))]
    samples = samples[: args.limit]
    if not samples:
        sys.exit(f"no screenshots in split {args.split!r} of {args.manifest}")
    print(f"[eval] {args.pipeline} on {args.device}: {len(samples)} screenshots ({args.split}), tasks={sorted(tasks)}")
    pipe = build_pipeline(args.pipeline, device=args.device, annotate=args.annotate)
    if args.finder or args.reader:  # unset half defaults to the baseline's
        from fastparse.components.ocr_parts import SplitOCR, build_finder, build_reader

        pipe.ocr = SplitOCR(build_finder(args.finder or "craft", args.device),
                            build_reader(args.reader or "easyocr", args.device))
        print(f"[eval] OCR replaced with {pipe.ocr.name}")

    repeats = args.repeats if "speed" in tasks else 1
    first = samples[0].load_image()
    for _ in range(args.warmup if "speed" in tasks else 0):
        pipe.parse(first)

    tag = args.pipeline + (f"+ocr={re.sub(r'[^A-Za-z0-9_.=+-]+', '_', pipe.ocr.name)}"
                           if args.finder or args.reader else "")
    run_name = f"{tag}_{args.device}_{dt.datetime.now():%Y%m%d-%H%M%S}"
    per_image, parses = [], {}
    for i, s in enumerate(samples):
        img = s.load_image()
        runs = []
        for _ in range(repeats):
            res = pipe.parse(img)
            runs.append(res.timings_ms)
        res.image = str(s.image_path.relative_to(args.manifest.parent))
        parses[s.id] = res
        med = {k: v["median"] for k, v in summarize(runs).items()}
        per_image.append({"id": s.id, "app": s.app, "complexity": s.complexity, "size": [res.width, res.height],
                          "n_elements": len(res.elements), "ms": med})
        print(f"[{i + 1}/{len(samples)}] {s.id:28s} {res.width}x{res.height} elements={len(res.elements):4d} "
              f"total={med['total']:8.0f} ms", flush=True)
        if args.save_parses:
            res.save(args.out / run_name / "parses" / f"{s.id}.json")

    result = {"run": run_name, "pipeline": args.pipeline, "device": args.device, "split": args.split,
              "time": dt.datetime.now().isoformat(timespec="seconds"), "env": env_info(args.device),
              "protocol": {"warmup": args.warmup, "repeats": repeats, "det_conf_map": args.det_conf},
              "components": {k: getattr(c, "name", type(c).__name__) for k, c in pipe.components().items() if c},
              "model_size_mb": metrics.model_size_mb(pipe.model_files())}
    if getattr(pipe.ocr, "quantized", None) is not None:
        result["ocr_dynamic_int8"] = pipe.ocr.quantized

    if "speed" in tasks:
        groups = defaultdict(list)
        for r in per_image:
            groups[r["complexity"]].append(r["ms"])
        result["speed"] = {"overall": summarize([r["ms"] for r in per_image]),
                           "by_complexity": {g: summarize(v) for g, v in groups.items()},
                           "per_image": per_image}
        print_speed(result["speed"])

    labeled = [s for s in samples if s.label_path]
    if labeled and tasks & {"detector", "ocr", "icons"}:
        pairs = [(s.load_label(), parses[s.id]) for s in labeled]
        if "detector" in tasks:
            items = []
            for s, (label, _) in zip(labeled, pairs):
                img = np.asarray(s.load_image())
                items.append((label, pipe.detector.detect(img, StageTimer(), conf=args.det_conf),
                              pipe.detector.detect(img, StageTimer()), s.scale))
            result["detector"] = metrics.detector_metrics(items)
        if "ocr" in tasks:
            result["ocr"] = metrics.ocr_metrics(pairs)
        if "icons" in tasks:
            lm = json.loads(args.label_map.read_text()) if args.label_map else None
            result["icons"] = metrics.icon_metrics(pairs, lm)
        for k in ("detector", "ocr", "icons"):
            if k in result:
                print(f"[{k}] " + ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}"
                                            for a, b in result[k].items()))
    elif tasks & {"detector", "ocr", "icons"}:
        print("[eval] no labeled screenshots in this split: skipped accuracy tasks")

    print(f"[size] {result['model_size_mb']}")
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{run_name}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
