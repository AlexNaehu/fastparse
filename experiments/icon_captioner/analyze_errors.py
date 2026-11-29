"""Where does a variant disagree with the teacher? Error types, per-dataset, per-frequency and per-label breakdowns.

    HF_HUB_OFFLINE=1 .venv/bin/python -I experiments/icon_captioner/analyze_errors.py --variant icon_classifier
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from fastparse import paths
from fastparse.icon_labels import OTHER, to_label
from fastparse.pipeline import build_pipeline

sys.path.insert(0, str(Path(__file__).parent))  # python -I leaves the script dir off the path
from eval_agreement import BATCH, rate, save  # noqa: E402

BUCKETS = [("under_100", 0, 100), ("100_to_299", 100, 300), ("300_to_999", 300, 1000), ("1000_plus", 1000, float("inf"))]


def analyze(teacher: list[str], variant: list[str], datasets: list[str], train_counts: dict[str, int]) -> dict:
    """Error breakdown from per-icon teacher labels, variant labels and source datasets."""
    n, ok = len(teacher), [t == v for t, v in zip(teacher, variant)]
    errors = [(t, v) for t, v in zip(teacher, variant) if t != v]
    share = lambda k: round(sum(k(t, v) for t, v in errors) / n, 4)

    def bucket(label: str) -> str:
        if label == OTHER:
            return OTHER
        return next(name for name, lo, hi in BUCKETS if lo <= train_counts.get(label, 0) < hi)

    def group(keys: list[str]) -> dict:
        return {k: {"n": keys.count(k), "label_agreement": rate([o for o, g in zip(ok, keys) if g == k])}
                for k in sorted(set(keys))}

    per_label = group(teacher)
    worst = sorted(((v["label_agreement"], k, v["n"]) for k, v in per_label.items() if v["n"] >= 20))[:25]
    return {
        "n": n,
        "label_agreement": rate(ok),
        "error_types": {
            "label_to_other": share(lambda t, v: v == OTHER),
            "other_to_label": share(lambda t, v: t == OTHER),
            "label_to_different_label": share(lambda t, v: t != OTHER and v != OTHER),
        },
        "by_dataset": group(datasets),
        "by_teacher_label_frequency": group([bucket(t) for t in teacher]),
        "top_confusions": [{"teacher": t, "variant": v, "count": c} for (t, v), c in Counter(errors).most_common(40)],
        "worst_labels": [{"label": k, "n": m, "label_agreement": a} for a, k, m in worst],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="icon_classifier")
    ap.add_argument("--split", default="test")
    ap.add_argument("--icons", default=paths.DATA / "icons")
    ap.add_argument("--labels", default=paths.DATA / "icon_labels")
    args = ap.parse_args()
    label_map = json.loads((Path(args.labels) / "label_map.json").read_text())
    crops = np.load(Path(args.icons) / "crops.npy", mmap_mode="r")
    meta = [json.loads(line) for line in (Path(args.icons) / "meta.jsonl").read_text().splitlines()]
    rows = [i for i, m in enumerate(meta) if m["split"] == args.split]
    train_counts = Counter(to_label(m["caption"], label_map) for m in meta if m["split"] == "train")
    captioner = build_pipeline(args.variant, device="cpu").captioner
    out = []
    for s in range(0, len(rows), BATCH):
        out += captioner.caption_crops(np.ascontiguousarray(crops[rows[s:s + BATCH]]))
    result = analyze([to_label(meta[i]["caption"], label_map) for i in rows], [to_label(c, label_map) for c in out],
                     [meta[i]["dataset"] for i in rows], train_counts)
    save(f"errors_{args.variant}.json", result)
    print(json.dumps({k: result[k] for k in ("n", "label_agreement", "error_types")}))


if __name__ == "__main__":
    main()
