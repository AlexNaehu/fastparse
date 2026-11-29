"""Group the icon dataset's Florence-2 captions into a fixed label list.

Counts normalized train captions in data/icons/meta.jsonl, clusters them with
fastparse.icon_labels.build_label_map, and writes label_map.json and labels.json
(plus overrides.json edits applied: cluster-level "labels" and caption-level "captions" pins) and results/icon_captioner/label_stats.json.

    python -I experiments/icon_captioner/build_labels.py --icons data/icons --out data/icon_labels
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fastparse.icon_labels import OTHER, cluster_captions, cut_labels, normalize_caption, pin_captions, to_label

GRID_MIN_LABEL_COUNT = (20, 40, 80, 160)
GRID_MAX_LABELS = (100, 200, 400, 800)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--icons", default="data/icons")
    ap.add_argument("--out", default="data/icon_labels")
    ap.add_argument("--min-caption-count", type=int, default=8)
    ap.add_argument("--distance-threshold", type=float, default=0.30)
    ap.add_argument("--min-label-count", type=int, default=40)
    ap.add_argument("--max-labels", type=int, default=400)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    cache: dict[str, list[float]] = {}

    def embed(texts):
        todo = [t for t in dict.fromkeys(texts) if t not in cache]
        if todo:
            cache.update(zip(todo, model.encode(todo, normalize_embeddings=True)))
        return np.array([cache[t] for t in texts])

    rows = [json.loads(line) for line in (Path(args.icons) / "meta.jsonl").read_text().splitlines()]
    caps = [(r["split"], normalize_caption(r["caption"])) for r in rows]
    counts = Counter(c for s, c in caps if s == "train")
    extra = {c for s, c in caps if s != "train"} - counts.keys()
    overrides = json.loads((Path(args.out) / "overrides.json").read_text())
    label_overrides, caption_overrides = overrides["labels"], overrides["captions"]

    assigned = cluster_captions(counts, embed, min_caption_count=args.min_caption_count,
                                distance_threshold=args.distance_threshold, overrides=label_overrides, extra_captions=extra)
    assigned = pin_captions(assigned, caption_overrides, label_overrides)
    label_map = cut_labels(assigned, counts, min_label_count=args.min_label_count, max_labels=args.max_labels)
    labels = sorted({*label_map.values(), OTHER})

    split_n, split_other = Counter(), Counter()
    for s, c in caps:
        split_n[s] += 1
        split_other[s] += to_label(c, label_map) == OTHER
    other_rate = {s: split_other[s] / split_n[s] for s in sorted(split_n)}

    members = defaultdict(Counter)
    for c, n in counts.items():
        members[label_map[c]][c] = n
    label_counts = Counter({l: sum(m.values()) for l, m in members.items() if l != OTHER})
    top = [{"label": l, "count": n, "captions": [c for c, _ in members[l].most_common(8)]}
           for l, n in label_counts.most_common(40)]

    train_n = split_n["train"]
    coverage = {}
    for mlc in GRID_MIN_LABEL_COUNT:
        for ml in GRID_MAX_LABELS:
            m = cut_labels(assigned, counts, min_label_count=mlc, max_labels=ml)
            coverage[f"min_label_count={mlc},max_labels={ml}"] = {
                "labels": len({l for l in m.values() if l != OTHER}),
                "train_coverage": sum(n for c, n in counts.items() if m[c] != OTHER) / max(train_n, 1)}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "label_map.json").write_text(json.dumps(label_map, indent=1, sort_keys=True) + "\n")
    (out / "labels.json").write_text(json.dumps(labels, indent=1) + "\n")
    stats = {"labels": len(labels), "other_rate": other_rate, "top_labels": top, "coverage_grid": coverage,
             "args": {k: v for k, v in vars(args).items() if k not in ("icons", "out")}}
    stats_path = Path("results/icon_captioner/label_stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=1) + "\n")

    print(f"{len(labels)} labels (including {OTHER!r}); other rate " + ", ".join(f"{s} {r:.1%}" for s, r in other_rate.items()))
    for t in top:
        print(f"{t['count']:7d} {t['label']:<24} {', '.join(t['captions'])}")


if __name__ == "__main__":
    main()
