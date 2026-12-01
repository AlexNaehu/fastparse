"""Rebuild per-screenshot parses for ocr-bench runs made before ocr-bench saved them.

    python tools/backfill_parses.py                 # every results/ocr_bench/*.json without a full parses dir
    python tools/backfill_parses.py --dry-run       # list what would be rebuilt or skipped

A summary records its finder spec, reader spec and screenshot ids. The finder's boxes per screenshot
are in results/ocr_cache/<finder> (live runs write there too), so reading those boxes again with the
same reader spec rebuilds the run's output without running the finder. Reader options such as
min_score or qnnpack are part of the reader spec, so they are reproduced. The cache holds the latest
boxes per finder spec; the finders are deterministic, so that is the box set the run read.

Parses go to results/ocr_bench/<run>/parses/<id>.json, as ocr-bench writes them now. Each file is
written as soon as it is read, so an interrupted backfill resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastparse import paths  # noqa: E402
from fastparse.eval.data import load_samples  # noqa: E402
from fastparse.eval.ocr_bench import BoxCache, as_parse  # noqa: E402


def plan(bench: Path, manifest: Path) -> list[dict]:
    jobs = []
    for f in sorted(bench.glob("*.json")):
        d = json.loads(f.read_text())
        if "finder" not in d and "reader" not in d:
            continue
        run, ids = d.get("run") or f.stem, [r["id"] for r in d["speed"]["per_image"]]
        out = bench / run / "parses"
        todo = [i for i in ids if not (out / f"{i}.json").exists()]
        job = {"run": run, "summary": f, "finder": d.get("finder"), "reader": d.get("reader"),
               "boxes": d.get("boxes"), "split": d.get("split"), "ids": ids, "todo": todo, "out": out}
        if not todo:
            continue
        if not d.get("reader"):
            job["skip"] = "no reader (finder-only run)"
        elif d.get("boxes") == "gt":
            job["skip"] = "read labeled boxes; not rebuilt"
        else:
            cache = BoxCache(d["finder"])
            missing = [i for i in todo if cache.get(i) is None]
            if missing:
                job["skip"] = f"{len(missing)} screenshots missing from {cache.dir.name} cache"
        jobs.append(job)
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.RESULTS / "ocr_bench")
    ap.add_argument("--manifest", type=Path, default=paths.DATA / "manifest.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = plan(args.bench, args.manifest)
    jobs.sort(key=lambda j: (len(j["todo"]), j["run"]))  # small (dev) runs first
    for j in jobs:
        print(f"{'SKIP ' + j['skip'] if 'skip' in j else 'todo %3d/%3d' % (len(j['todo']), len(j['ids']))}  {j['run']}")
    if args.dry_run:
        return

    from fastparse.components.ocr_parts import build_reader

    samples = {}
    readers: dict[str, object] = {}
    for j in [j for j in jobs if "skip" not in j]:
        if j["split"] not in samples:
            samples[j["split"]] = {s.id: s for s in load_samples(j["split"], args.manifest, labeled_only=False)}
        reader = readers.get(j["reader"]) or readers.setdefault(j["reader"], build_reader(j["reader"], args.device))
        cache, source = BoxCache(j["finder"]), j["finder"] + (" (cached)" if j["boxes"] == "cache" else "")
        print(f"[backfill] {j['run']}: {len(j['todo'])} screenshots", flush=True)
        for n, sid in enumerate(j["todo"], 1):
            s = samples[j["split"]][sid]
            img = np.asarray(s.load_image())
            pred = as_parse(reader.read(img, cache.get(sid)), img.shape[1], img.shape[0])
            pred.meta = {"pipeline": f"ocr:{source}+{j['reader']}", "run": j["run"], "backfilled": True}
            pred.save(j["out"] / f"{sid}.json")
            print(f"  [{n}/{len(j['todo'])}] {sid}", flush=True)
    print("[backfill] done")


if __name__ == "__main__":
    main()
