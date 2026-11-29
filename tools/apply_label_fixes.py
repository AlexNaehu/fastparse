"""Apply hand-review fixes to draft labels: delete wrong elements, correct text, add missing ones.

    python tools/apply_label_fixes.py data/labels/review.json

The fixes file maps a screenshot id to
    {"verdict": "keep" | "fix" | "drop", "reason": "...",
     "delete": [element ids], "retext": {"<element id>": "visible text", or "" for none},
     "add": [{"type": ..., "interactable": ..., "bbox_px": [x1, y1, x2, y2], "text": ..., "caption": ...}]}
"drop" removes the screenshot from the manifest and deletes its files. Added boxes are given in
screenshot pixels and snapped to the element's visible edges (the pixels that differ from the box's
border color), so a reviewer's slightly loose box becomes a tight one. Element ids are renumbered.
Each label records what was changed in meta["review"]; a label that already has it is left alone,
so reapplying the same fixes file changes nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastparse.schema import Element, ParseResult  # noqa: E402

DATA = ROOT / "data"


def snap(img: np.ndarray, box: list[float], tol: int = 24) -> list[int]:
    """Tighten a pixel box to the content inside it; the box's border color counts as background."""
    h, w = img.shape[:2]
    x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
    x2, y2 = min(int(np.ceil(box[2])), w), min(int(np.ceil(box[3])), h)
    crop = img[y1:y2, x1:x2].astype(int)
    if crop.shape[0] < 3 or crop.shape[1] < 3:
        return [x1, y1, x2, y2]
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    ys, xs = np.nonzero(np.abs(crop - np.median(border, axis=0)).max(axis=2) > tol)
    if len(xs) == 0:  # nothing stands out (e.g. a flat button): keep the reviewer's box
        return [x1, y1, x2, y2]
    return [x1 + xs.min(), y1 + ys.min(), x1 + xs.max() + 1, y1 + ys.max() + 1]


def apply(label: ParseResult, fix: dict) -> dict:
    img = np.asarray(Image.open(DATA / label.image).convert("RGB"))
    gone = set(fix.get("delete", []))
    retext = {int(k): v for k, v in fix.get("retext", {}).items()}
    kept = [e for e in label.elements if e.id not in gone]
    deleted = len(label.elements) - len(kept)
    for e in kept:
        if e.id in retext:
            e.text = retext[e.id] or None  # "": the name is not rendered as text
    for a in fix.get("add", []):
        x1, y1, x2, y2 = snap(img, a["bbox_px"])
        kept.append(Element(id=0, type=a["type"], interactable=bool(a["interactable"]),
                            bbox=[x1 / label.width, y1 / label.height, x2 / label.width, y2 / label.height],
                            text=a.get("text") or None, caption=a.get("caption") or None, source="review"))
    for i, e in enumerate(kept):
        e.id = i
    label.elements = kept
    return {"verdict": fix["verdict"], "reason": fix.get("reason", ""), "deleted": deleted,
            "retexted": len(retext), "added": len(fix.get("add", []))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixes", type=Path)
    args = ap.parse_args()
    fixes = json.loads(args.fixes.read_text())
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    keep = []
    for entry in manifest["images"]:
        fix = fixes.get(entry["id"])
        if fix is None:
            keep.append(entry)
            continue
        label_path = DATA / entry["label"]
        if fix["verdict"] == "drop":
            label_path.unlink()
            (DATA / entry["image"]).unlink()
            print(f"drop {entry['id']}: {fix.get('reason', '')}")
            continue
        label = ParseResult.load(label_path)
        if "review" not in label.meta:
            label.meta["review"] = r = apply(label, fix)
            label.validate()
            label.save(label_path)
            print(f"{fix['verdict']:4s} {entry['id']:40s} -{r['deleted']} ~{r['retexted']} +{r['added']}")
        keep.append(entry)
    manifest["images"] = keep
    manifest_path.write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
