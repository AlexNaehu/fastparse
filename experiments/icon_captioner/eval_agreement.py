"""How closely does each icon captioner agree with the original Florence-2 (the teacher)?

Held-out icons (default): captions the crops of --split in data/icons with each variant on CPU and compares
with the stored teacher caption. --dev: parses the 11 dev screenshots (never trained on) with the baseline,
and captions the same detected boxes with each variant. Variants are built through the pipeline registry.

    .venv/bin/python -I experiments/icon_captioner/eval_agreement.py --variants icon_classifier florence2_medium
    .venv/bin/python -I experiments/icon_captioner/eval_agreement.py --variants florence2_none --dev
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from fastparse import paths
from fastparse.eval.data import load_samples
from fastparse.icon_labels import OTHER, normalize_caption, to_label
from fastparse.pipeline import build_pipeline
from fastparse.timing import StageTimer

BATCH = 128


def rate(flags: list[bool]) -> float | None:
    return round(float(np.mean(flags)), 4) if flags else None


def _metrics(teacher: list[str], variant: list[str], label_map: dict[str, str]) -> dict:
    tl, vl = [to_label(c, label_map) for c in teacher], [to_label(c, label_map) for c in variant]
    return {
        "n": len(teacher),
        "exact_match": rate([normalize_caption(t) == normalize_caption(v) for t, v in zip(teacher, variant)]),
        "label_agreement": rate([t == v for t, v in zip(tl, vl)]),
        "teacher_other_rate": rate([t == OTHER for t in tl]),
        "variant_other_rate": rate([v == OTHER for v in vl]),
        "label_agreement_excl_teacher_other": rate([t == v for t, v in zip(tl, vl) if t != OTHER]),
    }


def agreement(teacher: list[str], variant: list[str], label_map: dict[str, str], unseen: list[bool] | None = None) -> dict:
    """Agreement numbers; with an `unseen` mask, the same numbers on those rows alone under "unseen"."""
    out = _metrics(teacher, variant, label_map)
    if unseen is not None:
        keep = [i for i, u in enumerate(unseen) if u]
        out["unseen"] = _metrics([teacher[i] for i in keep], [variant[i] for i in keep], label_map)
    return out


def held_out(args, label_map: dict[str, str]) -> None:
    crops = np.load(Path(args.icons) / "crops.npy", mmap_mode="r")
    meta = [json.loads(line) for line in (Path(args.icons) / "meta.jsonl").read_text().splitlines()]
    train = {m["crop_sha1"] for m in meta if m["split"] == "train"}
    rows = [i for i, m in enumerate(meta) if m["split"] == args.split]
    if args.limit:
        rows = sorted(np.random.default_rng(0).choice(rows, min(args.limit, len(rows)), replace=False).tolist())
    teacher = [meta[i]["caption"] for i in rows]
    unseen = [meta[i]["crop_sha1"] not in train for i in rows]
    for name in args.variants:
        captioner = build_pipeline(name, device="cpu").captioner
        out, timings = [], []
        for s in range(0, len(rows), BATCH):
            batch = np.ascontiguousarray(crops[rows[s:s + BATCH]])
            t0 = time.perf_counter()
            out += captioner.caption_crops(batch)
            timings.append((time.perf_counter() - t0, len(batch)))
        timed = timings[1:] or timings  # the first batch is warm-up, unless it is the only one
        result = agreement(teacher, out, label_map, unseen) | {
            "ms_per_icon": round(1e3 * sum(t for t, _ in timed) / sum(n for _, n in timed), 2), "batch_size": BATCH}
        save(f"agreement_{name}.json", result)
        print(f"{name}: n={result['n']} exact={result['exact_match']} label={result['label_agreement']} "
              f"excl_other={result['label_agreement_excl_teacher_other']} "
              f"unseen_label={result['unseen']['label_agreement']} {result['ms_per_icon']} ms/icon")


def dev(args, label_map: dict[str, str]) -> None:
    baseline, screens = build_pipeline("omniparser_v2", device="cpu"), []
    for sample in load_samples("dev"):
        image = np.asarray(sample.load_image())
        icons = [e for e in baseline.parse(image).elements if e.source == "detector+caption"]
        screens.append((sample.id, image, np.array([e.bbox for e in icons], np.float32).reshape(-1, 4),
                        [e.caption for e in icons]))
    teacher = [c for *_, caps in screens for c in caps]
    for name in args.variants:
        captioner = build_pipeline(name, device="cpu").captioner
        out = [c for _, image, boxes, _ in screens for c in captioner.caption(image, boxes, StageTimer())]
        result = agreement(teacher, out, label_map) | {"icons_per_screenshot": {s[0]: len(s[3]) for s in screens}}
        save(f"agreement_dev_{name}.json", result)
        print(f"{name} (dev): n={result['n']} exact={result['exact_match']} label={result['label_agreement']} "
              f"excl_other={result['label_agreement_excl_teacher_other']}")


def save(filename: str, result: dict) -> None:
    out_dir = paths.RESULTS / "icon_captioner"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / filename).write_text(json.dumps(result, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True, help="registered pipeline names")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, help="seeded random subset of the split")
    ap.add_argument("--dev", action="store_true", help="end to end on the dev screenshots instead")
    ap.add_argument("--icons", default=paths.DATA / "icons")
    ap.add_argument("--labels", default=paths.DATA / "icon_labels")
    args = ap.parse_args()
    label_map = json.loads((Path(args.labels) / "label_map.json").read_text())
    (dev if args.dev else held_out)(args, label_map)


if __name__ == "__main__":
    main()
