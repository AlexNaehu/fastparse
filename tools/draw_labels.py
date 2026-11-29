"""Draw a label file's boxes over its screenshot, to check labels by eye.

    python tools/draw_labels.py data/labels/web/*.json --out /tmp/overlays

Colors by type; interactables get a thick outline. Each box is tagged with its element id, so a
correction can name the element.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastparse.schema import ParseResult  # noqa: E402

COLORS = {"text": (0, 150, 255), "icon": (255, 0, 200), "button": (255, 140, 0), "input": (0, 200, 0),
          "checkbox": (160, 0, 255), "link": (230, 200, 0), "image": (0, 220, 220), "menu": (255, 60, 60),
          "other": (128, 128, 128)}


def draw(label_path: Path, out_dir: Path) -> Path:
    label = ParseResult.load(label_path)
    img = Image.open(ROOT / "data" / label.image).convert("RGB")
    d = ImageDraw.Draw(img)
    s = max(1, round(img.width / 1600))
    font = ImageFont.load_default(size=9 * s)
    for e in label.elements:
        b = [e.bbox[0] * img.width, e.bbox[1] * img.height, e.bbox[2] * img.width, e.bbox[3] * img.height]
        c = COLORS.get(e.type, COLORS["other"])
        d.rectangle(b, outline=c, width=(2 if e.interactable else 1) * s)
        d.text((b[0] + s, b[1]), str(e.id), fill=c, font=font)
    out = out_dir / f"{label_path.stem}.png"
    img.save(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for p in args.labels:
        print(draw(p, args.out))


if __name__ == "__main__":
    main()
