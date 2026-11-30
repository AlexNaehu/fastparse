"""Build the icon dataset: 64x64 crops the baseline Florence-2 captioner saw, with its captions.

Runs the unchanged omniparser_v2 pipeline over every screenshot in the index, stores crops of the
"detector+caption" elements in resumable part files, then merges them into crops.npy + meta.jsonl.
Each row gets a split: train, val or test by a hash of the screen id, or held_out for the screens whose id starts
with one of HELD_OUT_PREFIXES (OS-Atlas Linux). Held-out rows stay in crops.npy and meta.jsonl so indexes stay
aligned, but no script may use them for labels, training, calibration or evaluation.

    .venv/bin/python -I experiments/icon_captioner/build_icon_dataset.py --index data/screens/public/index.jsonl --out data/icons
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fastparse.components.icon_classifier import crop_icons
from fastparse.pipeline import build_pipeline


# The team test set samples OS-Atlas Linux; that subset is one desktop with many near-identical frames,
# so all of it is held out of the label list, training, validation and our own test split.
HELD_OUT_PREFIXES = ("os_atlas/linux_",)


def split_of(screen_id: str) -> str:
    if screen_id.startswith(HELD_OUT_PREFIXES):
        return "held_out"
    n = int(hashlib.sha1(screen_id.encode()).hexdigest(), 16) % 10
    return "test" if n == 0 else "val" if n == 1 else "train"


def load_part(path: Path):
    z = np.load(path)
    return z["crops"], json.loads(str(z["meta"])), json.loads(str(z["ids"]))


def merge_parts(parts, screen_ids):
    """Concatenate part files, keeping only icons of screenshots that are in the index (crops and meta stay aligned)."""
    crops = np.concatenate([p[0] for p in parts]) if parts else np.zeros((0, 64, 64, 3), np.uint8)
    meta = [m for p in parts for m in p[1]]
    keep = [m["screen_id"] in screen_ids for m in meta]
    return crops[keep], [m for m, k in zip(meta, keep) if k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/screens/public/index.jsonl")
    ap.add_argument("--out", default="data/icons")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--part-size", type=int, default=100)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(args.index) if line.strip()][: args.limit]
    done = {i for p in sorted((out / "parts").glob("part_*.npz")) for i in load_part(p)[2]}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows) - len(todo)}/{len(rows)} screenshots already done", flush=True)

    if todo:
        pipe = build_pipeline("omniparser_v2", device=args.device)
        n_parts, n_icons, t0 = len(list((out / "parts").glob("part_*.npz"))), 0, time.time()
        for start in range(0, len(todo), args.part_size):
            crops, meta, ids = [], [], []
            for r in todo[start:start + args.part_size]:
                ids.append(r["id"])
                try:
                    image = np.asarray(Image.open(r["path"]).convert("RGB"))
                    els = [e for e in pipe.parse(image).elements if e.source == "detector+caption"]
                    boxes = np.array([e.bbox for e in els], dtype=np.float32).reshape(-1, 4)
                    crops.append(crop_icons(image, boxes))
                    meta += [{"screen_id": r["id"], "dataset": r["dataset"], "bbox": e.bbox, "caption": e.caption} for e in els]
                except Exception as e:
                    with open(out / "failed.jsonl", "a") as f:
                        f.write(json.dumps({"id": r["id"], "error": repr(e)}) + "\n")
                if args.device == "mps":
                    torch.mps.empty_cache()  # the cache of per-shape buffers otherwise grows until the machine swaps
            tmp = out / "parts" / "tmp.npz"
            np.savez(tmp, crops=np.concatenate(crops) if crops else np.zeros((0, 64, 64, 3), np.uint8),
                     meta=json.dumps(meta), ids=json.dumps(ids))
            os.replace(tmp, out / "parts" / f"part_{n_parts:06d}.npz")
            n_parts += 1
            n_icons += len(meta)
            finished = min(start + args.part_size, len(todo))
            per = (time.time() - t0) / finished
            print(f"{len(rows) - len(todo) + finished}/{len(rows)} screenshots, {n_icons} icons, "
                  f"{per:.2f} s/screenshot, ETA {per * (len(todo) - finished) / 60:.1f} min", flush=True)

    parts = [load_part(p) for p in sorted((out / "parts").glob("part_*.npz"))]
    crops, meta = merge_parts(parts, {r["id"] for r in rows})
    np.save(out / "crops.npy", crops)
    with open(out / "meta.jsonl", "w") as f:
        for crop, m in zip(crops, meta):
            f.write(json.dumps({**m, "split": split_of(m["screen_id"]), "crop_sha1": hashlib.sha1(crop.tobytes()).hexdigest()}) + "\n")
    print(f"merged {len(crops)} crops from {len(parts)} parts into {out}")


if __name__ == "__main__":
    main()
