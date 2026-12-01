"""Apply hand-review fixes to draft labels: delete wrong elements, correct text, add missing ones.

    python tools/apply_label_fixes.py data/labels/review.json
    python tools/apply_label_fixes.py data/labels/review2.json --key review2   # a later review round

The fixes file maps a screenshot id to
    {"verdict": "keep" | "fix" | "drop", "reason": "...",
     "delete": [element ids], "retext": {"<element id>": "visible text", or "" for none},
     "to_caption": [element ids whose text is a name not drawn on screen: text moves to caption],
     "recaption": {"<element id>": "new caption", or "" for none},
     "retype": {"<element id>": {"type": ..., "interactable": ...}},   # either key, or both
     "rebox": {"<element id>": [x1, y1, x2, y2]},                      # new box in screenshot pixels, used as is
     "set": {"<element id>": {"type": ..., "interactable": ..., "text": ..., "caption": ..., "bbox_px": [...]}},
     "add": [{"type": ..., "interactable": ..., "bbox_px": [x1, y1, x2, y2], "text": ..., "caption": ...}]}
Element ids refer to the label as it was before this round. A "set" text or caption of "" removes it,
and a "set" bbox_px replaces the box as given (not snapped).
"drop" removes the screenshot from the manifest and deletes its files. Added boxes are given in
screenshot pixels and snapped to the element's visible edges (the pixels that differ from the box's
border color), so a reviewer's slightly loose box becomes a tight one; "snap": false on an added
element keeps its box as given (a control whose clickable shape is larger than its glyph).
Element ids are renumbered.
Each label records what was changed in meta[<key>] (default "review"); a label that already has
that key is left alone, so reapplying the same fixes file changes nothing. Use a new --key for each
later review round.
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


def apply(label: ParseResult, fix: dict, image: np.ndarray | None = None) -> dict:
    img = image if image is not None else np.asarray(Image.open(DATA / label.image).convert("RGB"))
    gone = set(fix.get("delete", []))
    retext = {int(k): v for k, v in fix.get("retext", {}).items()}
    to_caption = set(fix.get("to_caption", []))
    by_id = lambda key: {int(k): v for k, v in fix.get(key, {}).items()}  # noqa: E731
    recaption, retype, rebox = by_id("recaption"), by_id("retype"), by_id("rebox")
    sets = {int(k): v for k, v in fix.get("set", {}).items()}
    kept = [e for e in label.elements if e.id not in gone]
    deleted = len(label.elements) - len(kept)
    for e in kept:
        if e.id in retext:
            e.text = retext[e.id] or None  # "": the name is not rendered as text
        if e.id in to_caption and e.text:
            e.caption = e.caption or e.text  # the accessible name, not visible text
            e.text = None
        if e.id in recaption:
            e.caption = recaption[e.id] or None
        if e.id in retype:
            e.type = retype[e.id].get("type", e.type)
            e.interactable = bool(retype[e.id].get("interactable", e.interactable))
        if e.id in rebox:
            x1, y1, x2, y2 = rebox[e.id]
            e.bbox = [x1 / label.width, y1 / label.height, x2 / label.width, y2 / label.height]
        for k, v in sets.get(e.id, {}).items():
            if k == "bbox_px":
                e.bbox = [v[0] / label.width, v[1] / label.height, v[2] / label.width, v[3] / label.height]
            elif k in ("type", "interactable"):
                setattr(e, k, v)
            elif k in ("caption", "text"):
                setattr(e, k, v or None)
            else:
                raise ValueError(f"unknown set field {k!r}")
    for a in fix.get("add", []):
        x1, y1, x2, y2 = a["bbox_px"] if a.get("snap") is False else snap(img, a["bbox_px"])
        kept.append(Element(id=0, type=a["type"], interactable=bool(a["interactable"]),
                            bbox=[x1 / label.width, y1 / label.height, x2 / label.width, y2 / label.height],
                            text=a.get("text") or None, caption=a.get("caption") or None, source="review"))
    for i, e in enumerate(kept):
        e.id = i
    label.elements = kept
    return {"verdict": fix["verdict"], "reason": fix.get("reason", ""), "deleted": deleted,
            "retexted": len(retext), "to_caption": len(to_caption), "recaptioned": len(recaption),
            "retyped": len(retype), "reboxed": len(rebox), "changed": len(sets), "added": len(fix.get("add", []))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixes", type=Path)
    ap.add_argument("--key", default="review", help="meta key recording this round (one per review round)")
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
        if args.key not in label.meta:
            label.meta[args.key] = r = apply(label, fix)
            label.validate()
            label.save(label_path)
            print(f"{fix['verdict']:4s} {entry['id']:40s} -{r['deleted']} ~{r['retexted']} >{r['to_caption']} ={r.get('changed', 0)} +{r['added']}")
        keep.append(entry)
    manifest["images"] = keep
    manifest_path.write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
