"""OCR-only benchmark: time and score the text finder and text reader separately.

Much faster than ``fastparse-eval`` for OCR work (no detector or captioner), and it separates the two
halves, so finder work and reader work can each be judged on their own:

    # finder work (e.g. a pruned CRAFT): time it, check it against labels and the baseline's boxes,
    # and read its boxes with the baseline reader for end-to-end CER
    fastparse-ocr-bench --finder craft
    fastparse-ocr-bench --finder craft:canvas_size=1280

    # reader work: skip the finder and read cached baseline CRAFT boxes (computed once, then reused) ...
    fastparse-ocr-bench --boxes cache --reader easyocr:qnnpack=True
    # ... or read the labels' own text boxes, which isolates the reader from finder mistakes entirely
    fastparse-ocr-bench --boxes gt --reader easyocr:qnnpack=True

    # an unlabeled split: score agreement with the baseline's own output instead of hand labels
    fastparse-ocr-bench --split dev --labels baseline --finder craft:canvas_size=1280

``--boxes`` sets where the reader's boxes come from: ``run`` (run ``--finder`` live, timed), ``cache``
(``--finder``'s boxes from ``results/ocr_cache/``, untimed), or ``gt`` (labeled text elements).
``--reader none`` skips reading.

Timing protocol matches fastparse-eval: models loaded first, ``--warmup`` untimed runs, ``--repeats``
timed runs per screenshot, per-screenshot median, then median and p90 across screenshots. Final numbers
for the report still come from ``fastparse-eval --finder ... --reader ...``, which runs the full pipeline.

Metrics: finder: ``text_recall`` (labeled text elements with a found box center inside),
``on_text_precision``, and ``ref_recall/precision@0.5`` against ``--reference`` (the baseline CRAFT boxes).
Reader: ``CER`` as in fastparse-eval (missed text counts as all deletions), ``CER_case_insensitive``.
With ``--boxes gt`` each labeled box is scored only against its own reading (``metrics.cer_aligned``),
because labels contain overlapping and duplicated text elements that the center rule would merge.
``--labels baseline`` replaces the hand labels with the baseline's OCR output (CRAFT boxes read by
``easyocr``), computed once per screenshot and cached. Every metric then measures agreement with the
baseline rather than accuracy: the baseline itself scores CER 0 and text_recall 1.
Writes ``results/ocr_bench/<finder or gt>__<reader>_<device>_<time>.json``.

The cache is keyed by the finder spec string. If you change a finder's weights without changing its
spec, pass ``--refresh-cache``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from fastparse import paths
from fastparse.components.base import TextItem
from fastparse.eval import metrics
from fastparse.eval.data import Sample, load_samples
from fastparse.schema import Element, ParseResult
from fastparse.timing import StageTimer, summarize

CACHE = paths.RESULTS / "ocr_cache"


def _safe(spec: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", spec)


def _jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else int(o)


class BoxCache:
    """Finder output per screenshot, so reader runs don't pay for the finder."""

    def __init__(self, spec: str, root: Path | None = None):
        self.dir = (root or CACHE) / _safe(spec)

    def get(self, sid: str):
        p = self.dir / f"{sid}.json"
        return json.loads(p.read_text())["quads"] if p.exists() else None

    def put(self, sid: str, quads) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"{sid}.json").write_text(json.dumps({"quads": quads}, default=_jsonable))


def cached_boxes(spec: str, samples: list[Sample], device: str, refresh: bool = False) -> dict[str, list]:
    """Quads for every sample from the cache, running the finder once for any that are missing."""
    from fastparse.components.ocr_parts import build_finder

    cache, out, finder = BoxCache(spec), {}, None
    todo = [s.id for s in samples if refresh or cache.get(s.id) is None]
    if todo:
        print(f"[cache] running finder {spec!r} on {len(todo)} screenshots -> {cache.dir}", flush=True)
    for s in samples:
        if s.id in todo:
            finder = finder or build_finder(spec, device)
            cache.put(s.id, finder.find(np.asarray(s.load_image())))
            print(f"  [{todo.index(s.id) + 1}/{len(todo)}] {s.id}", flush=True)
        out[s.id] = cache.get(s.id)  # always via JSON, so a fresh run and a cache hit give identical input
    return out


BASELINE_FINDER, BASELINE_READER = "craft", "easyocr"


def baseline_labels(samples: list[Sample], device: str) -> dict[str, ParseResult]:
    """The baseline's OCR output per screenshot as a text-only ParseResult, cached.

    Call before building any other reader: ``qnnpack=True`` switches the quantized engine for the whole
    process, which would turn this FP32 baseline reader into INT8 on ARM.
    """
    from fastparse.components.ocr_parts import build_reader

    cache = CACHE / _safe(f"baseline_labels__{BASELINE_FINDER}__{BASELINE_READER}")
    todo = [s for s in samples if not (cache / f"{s.id}.json").exists()]
    if todo:
        boxes = cached_boxes(BASELINE_FINDER, todo, device)
        reader = build_reader(BASELINE_READER, device)
        cache.mkdir(parents=True, exist_ok=True)
        print(f"[baseline labels] reading {len(todo)} screenshots -> {cache}", flush=True)
        for s in todo:
            img = np.asarray(s.load_image())
            as_parse(reader.read(img, boxes[s.id]), img.shape[1], img.shape[0]).save(cache / f"{s.id}.json")
    return {s.id: ParseResult.load(cache / f"{s.id}.json") for s in samples}


def gt_text(label: ParseResult) -> list[Element]:
    return [e for e in label.elements if e.text and metrics._norm(e.text)]


def gt_quads(label: ParseResult) -> list:
    """Labeled text elements as pixel quads (rounded outward)."""
    from fastparse.components.ocr_parts import xyxy_to_quad

    w, h = label.width, label.height
    return [xyxy_to_quad(math.floor(e.bbox[0] * w), math.floor(e.bbox[1] * h), math.ceil(e.bbox[2] * w),
                         math.ceil(e.bbox[3] * h)) for e in gt_text(label)]


def aligned_pairs(label: ParseResult, quads: list, items: list[TextItem]) -> list[tuple[str, str | None]]:
    """(label text, reading of that label's own box). Readings are matched to boxes by position,
    so a reader that drops or reorders boxes is still scored correctly."""
    w, h = label.width, label.height
    key = lambda x1, y1, x2, y2: (round(x1 * w), round(y1 * h), round(x2 * w), round(y2 * h))
    readings = defaultdict(list)
    for t in items:
        readings[key(*t.bbox)].append(t.text)
    out = []
    for e, q in zip(gt_text(label), quads):
        got = readings.get((q[0][0], q[0][1], q[2][0], q[2][1]))
        out.append((e.text, got.pop(0) if got else None))
    return out


def as_parse(items: list[TextItem], w: int, h: int) -> ParseResult:
    return ParseResult(elements=[Element(i, "text", t.bbox, False, text=t.text, score=t.score, source="ocr")
                                 for i, t in enumerate(items)], width=w, height=h)


def _timed(fn, repeats: int, stage: str):
    runs, out = [], None
    for _ in range(repeats):
        t = StageTimer()
        with t.stage(stage):
            out = fn()
        runs.append(t.ms[stage])
    return out, float(np.median(runs))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finder", default="craft", help="finder spec, e.g. craft or craft:canvas_size=1280")
    ap.add_argument("--reader", default="easyocr", help="reader spec, or 'none'")
    ap.add_argument("--boxes", choices=["run", "cache", "gt"], default="run", help="where the reader's boxes come from")
    ap.add_argument("--reference", default="craft", help="finder whose cached boxes the finder is compared to ('none' to skip)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split", default="test")
    ap.add_argument("--labels", choices=["gt", "baseline"], default="gt",
                    help="score against hand labels, or against the baseline's own output (any split)")
    ap.add_argument("--manifest", type=Path, default=paths.DATA / "manifest.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None, help="comma-separated screenshot ids")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--refresh-cache", action="store_true", help="recompute cached finder boxes")
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "ocr_bench")
    args = ap.parse_args(argv)

    import torch

    from fastparse.components.ocr_parts import build_finder, build_reader, quads_to_norm_xyxy
    from fastparse.eval.run import env_info

    if args.threads:
        torch.set_num_threads(args.threads)
    samples = load_samples(args.split, args.manifest, labeled_only=args.labels == "gt")
    if args.ids:
        samples = [s for s in samples if s.id in set(args.ids.split(","))]
    samples = samples[: args.limit]
    if not samples:
        sys.exit(f"no {'labeled ' if args.labels == 'gt' else ''}screenshots in split {args.split!r} of {args.manifest}")
    use_reader = args.reader.lower() != "none"
    use_ref = args.boxes != "gt" and args.reference.lower() != "none"
    source = {"run": args.finder, "cache": f"{args.finder} (cached)", "gt": "gt"}[args.boxes]
    print(f"[ocr-bench] boxes from {source}, reader {args.reader if use_reader else 'none'}: "
          f"{len(samples)} screenshots ({args.split}), scored against {args.labels} labels")
    labels = baseline_labels(samples, args.device) if args.labels == "baseline" else None

    # Models and cached inputs first, untimed.
    # Benchmarking the reference finder itself: its live output fills the reference cache, no extra pass.
    self_ref = use_ref and args.boxes == "run" and args.reference == args.finder
    ref = cached_boxes(args.reference, samples, args.device) if use_ref and not self_ref else {}
    cached = cached_boxes(args.finder, samples, args.device, args.refresh_cache) if args.boxes == "cache" else {}
    finder = build_finder(args.finder, args.device) if args.boxes == "run" else None
    reader = build_reader(args.reader, args.device) if use_reader else None
    labels = labels or {s.id: s.load_label() for s in samples}

    def quads_for(s: Sample, img: np.ndarray):
        if args.boxes == "gt":
            return gt_quads(labels[s.id])
        return cached[s.id] if args.boxes == "cache" else finder.find(img)

    first = np.asarray(samples[0].load_image())
    for _ in range(args.warmup):
        q = quads_for(samples[0], first)
        if reader:
            reader.read(first, q)

    tag = f"{_safe(args.finder) if args.boxes != 'gt' else 'gt'}{'-cached' if args.boxes == 'cache' else ''}"
    if args.labels == "baseline":
        tag = f"{args.split}-vs-baseline__{tag}"
    run_name = f"{tag}__{_safe(args.reader)}_{args.device}_{dt.datetime.now():%Y%m%d-%H%M%S}"
    parses_dir = args.out / run_name / "parses"  # per-screenshot output for tools/view_parses.py
    run_cache = BoxCache(args.finder) if args.boxes == "run" else None
    per_image, finder_items, pairs, aligned = [], [], [], []
    for i, s in enumerate(samples):
        img = np.asarray(s.load_image())
        h, w = img.shape[:2]
        ms = {}
        if args.boxes == "run":
            quads, ms["ocr.det"] = _timed(lambda: finder.find(img), args.repeats, "ocr.det")
            run_cache.put(s.id, quads)
            if self_ref:
                ref[s.id] = run_cache.get(s.id)
        else:
            quads = quads_for(s, img)
        if reader:
            items, ms["ocr.rec"] = _timed(lambda: reader.read(img, quads), args.repeats, "ocr.rec")
            pred = as_parse(items, w, h)
            pairs.append((labels[s.id], pred))
            pred.meta = {"pipeline": f"ocr:{source}+{args.reader}", "run": run_name}
            pred.save(parses_dir / f"{s.id}.json")
            if args.boxes == "gt":
                aligned += aligned_pairs(labels[s.id], quads, items)
        ms["ocr"] = sum(ms.values())
        if args.boxes != "gt":
            finder_items.append((labels[s.id], quads_to_norm_xyxy(quads, w, h),
                                 quads_to_norm_xyxy(ref[s.id], w, h) if use_ref else None))
        per_image.append({"id": s.id, "app": s.app, "complexity": s.complexity, "size": [w, h],
                          "n_boxes": len(quads), "ms": ms})
        print(f"[{i + 1}/{len(samples)}] {s.id:28s} {w}x{h} boxes={len(quads):4d} "
              + " ".join(f"{k}={v:7.0f}" for k, v in ms.items()) + " ms", flush=True)

    groups = defaultdict(list)
    for r in per_image:
        groups[r["complexity"]].append(r["ms"])
    files = {}
    if finder:
        files["finder"] = finder.model_files()
    if reader:
        files["reader"] = reader.model_files()
    result = {"run": None, "finder": args.finder if args.boxes != "gt" else None,
              "reader": args.reader if use_reader else None, "boxes": args.boxes,
              "reference": args.reference if use_ref else None, "device": args.device, "split": args.split,
              "labels": args.labels,
              "time": dt.datetime.now().isoformat(timespec="seconds"), "env": env_info(args.device),
              "protocol": {"warmup": args.warmup, "repeats": args.repeats, "timed": sorted(per_image[0]["ms"])},
              "model_size_mb": metrics.model_size_mb(files),
              "speed": {"overall": summarize([r["ms"] for r in per_image]),
                        "by_complexity": {g: summarize(v) for g, v in groups.items()}, "per_image": per_image}}
    if reader is not None and getattr(reader, "quantized", None) is not None:
        result["reader_dynamic_int8"] = reader.quantized
    if finder_items:
        result["finder_metrics"] = metrics.finder_metrics(finder_items)
    if aligned:  # labeled boxes: score each box against its own reading
        result["reader_metrics"] = metrics.cer_aligned(aligned)
    elif pairs:
        result["reader_metrics"] = metrics.ocr_metrics(pairs)

    from tabulate import tabulate

    sp = result["speed"]
    gs = sorted(sp["by_complexity"])
    rows = [[k, f"{sp['overall'][k]['median']:.0f}", f"{sp['overall'][k]['p90']:.0f}"] +
            [f"{sp['by_complexity'][g].get(k, {}).get('median', 0):.0f}" for g in gs]
            for k in ("ocr.det", "ocr.rec", "ocr") if k in sp["overall"]]
    print(tabulate(rows, headers=["stage (ms)", "median", "p90"] + [f"{g} (med)" for g in gs]))
    for k in ("finder_metrics", "reader_metrics"):
        if k in result:
            print(f"[{k.split('_')[0]}] " + ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}"
                                                     for a, b in result[k].items()))
    print(f"[size] {result['model_size_mb']}")

    result["run"] = run_name
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{result['run']}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"[ocr-bench] wrote {out}")


if __name__ == "__main__":
    main()
