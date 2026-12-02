"""Training lines for the text reader (pruning + fine-tuning), from apps outside the test split.

    python experiments/ocr/build_line_dataset.py desktop         # OS-Atlas Linux screenshots of non-test apps + dev
    python experiments/ocr/build_line_dataset.py synth --n 60000  # rendered UI-style lines

Every line is stored the way the reader sees it: a grey crop resized to 64 px high by EasyOCR's own
get_image_list (from a screenshot) or compute_ratio_and_resize (synthetic), as a PNG under
data/reader_train/lines/<source>/, with one JSON record per line in data/reader_train/<source>.jsonl:
``{"path", "text", "source", "app", "split", "teacher_conf"}``.

Sources and their targets:
- desktop: OS-Atlas Linux screenshots (Apache-2.0) whose element names place them in an app that hashes
  to train/val (tools/capture.split_for). Its index has no app field and about half its screenshots are
  LibreOffice or Firefox (test apps), so only screenshots matched to exactly one non-test app by the rules
  in APPS are used, and any screenshot mentioning a test app is dropped. Plus the dev split (OmniParser's
  samples). Lines come from the baseline CRAFT; the target is the baseline reader's reading (the teacher).
- synth: strings (wikitext words, UI phrases, numbers, dates, paths, shortcuts...) rendered with the Mac's
  fonts at several sizes, weights and colors. The target is the rendered string.

Never reads the test split.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastparse import paths  # noqa: E402
from tools.capture import split_for  # noqa: E402

OUT = paths.DATA / "reader_train"
CHARSET = set('0123456789!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~ €ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')

# --------------------------------------------------------------------------- desktop (OS-Atlas)

OSATLAS_JSON = "https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data/resolve/main/desktop_domain/linux_splited.json"
TEST_APPS = re.compile(r"libreoffice|\bcalc\b|writer|impress|firefox|mozilla|chromium|nautilus|gimp|rhythmbox|inkscape",
                       re.I)
APPS = {  # app name (hashed for the split) -> pattern over a screenshot's element names
    "Terminal": r"\bterminal\b|\bbash\b",
    "GNOME Settings": r"wi-fi|bluetooth|displays|appearance|privacy",
    "VS Code": r"visual studio|vs ?code",
    "Thunderbird": r"thunderbird|\binbox\b|\bcompose\b",
    "GNOME Files": r"other locations",
    "Text Editor": r"gedit|text editor|plain text",
}


def desktop_screens(index: list[dict]) -> dict[str, str]:
    """OS-Atlas screenshot -> app, for screenshots matched to exactly one non-test app."""
    names: dict[str, list[str]] = {}
    for r in index:
        names.setdefault(r["img_filename"], []).extend(e["instruction"] for e in r["elements"])
    chosen = {}
    for f, ns in names.items():
        text = " ".join(ns)
        if TEST_APPS.search(text):
            continue
        hits = [a for a, pat in APPS.items() if re.search(pat, text, re.I)]
        if len(hits) == 1 and split_for(hits[0]) != "test":
            chosen[f] = hits[0]
    return chosen


def build_desktop(args) -> None:
    import urllib.request

    from easyocr.utils import get_image_list, reformat_input

    from fastparse.components.ocr_parts import EasyOCRReader, build_finder, is_axis_aligned
    from fastparse.eval.data import load_samples
    from scripts.import_desktop_datasets import OSATLAS_ZIP, zip_members

    shots = OUT / "screens"
    shots.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(OSATLAS_JSON) as r:
        chosen = desktop_screens(json.load(r))
    if args.limit:
        chosen = dict(list(chosen.items())[:args.limit])
    print(f"[desktop] {len(chosen)} OS-Atlas screenshots of non-test apps:",
          {a: list(chosen.values()).count(a) for a in sorted(set(chosen.values()))}, flush=True)
    todo = [f for f in chosen if not (shots / f).exists()]
    if todo:
        z, members = zip_members(OSATLAS_ZIP)
        for i, f in enumerate(todo, 1):
            (shots / f).write_bytes(z.read(members[f]))
            print(f"  [{i}/{len(todo)}] downloaded {f}", flush=True)

    screens = [(f, app, split_for(app), Image.open(shots / f).convert("RGB")) for f, app in chosen.items()]
    screens += [(s.id, s.app, "dev", s.load_image().convert("RGB")) for s in load_samples("dev", labeled_only=False)]
    assert all(sp != "test" for _, _, sp, _ in screens)

    finder, teacher = build_finder("craft"), EasyOCRReader("cpu", quantize=False)
    lines_dir = OUT / "lines" / "desktop"
    lines_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT / "desktop.jsonl", "w") as out:
        for i, (sid, app, split, img) in enumerate(screens, 1):
            arr = np.asarray(img)
            quads = finder.find(arr)
            items = teacher.read(arr, quads)  # same order as the crops below (horizontal, then free)
            _, grey = reformat_input(arr)
            crops = []
            for q in [q for q in quads if is_axis_aligned(q)] + [q for q in quads if not is_axis_aligned(q)]:
                hl, fl = ([[int(q[0][0]), int(q[1][0]), int(q[0][1]), int(q[2][1])]], []) if is_axis_aligned(q) \
                    else ([], [q])
                crops += [c for _, c in get_image_list(hl, fl, grey, model_height=64)[0]]
            if len(crops) != len(items):
                print(f"  skip {sid}: {len(crops)} crops vs {len(items)} readings", flush=True)
                continue
            stem = Path(sid).stem
            for k, (crop, it) in enumerate(zip(crops, items)):
                p = lines_dir / f"{stem}_{k:03d}.png"
                Image.fromarray(crop).save(p)
                out.write(json.dumps({"path": str(p.relative_to(OUT)), "text": it.text, "source": "desktop",
                                      "app": app, "split": split, "teacher_conf": round(it.score, 4)}) + "\n")
                n += 1
            print(f"  [{i}/{len(screens)}] {sid} ({app}): {len(items)} lines", flush=True)
    print(f"[desktop] {n} lines -> {OUT / 'desktop.jsonl'}")


# --------------------------------------------------------------------------- synthetic

FONT_DIRS = [Path("/System/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts")]
FONT_NAMES = ["SFNS.ttf", "SFNSMono.ttf", "Helvetica.ttc", "HelveticaNeue.ttc", "Avenir Next.ttc", "LucidaGrande.ttc",
              "Menlo.ttc", "Monaco.ttf", "Geneva.ttf", "Courier.ttc", "Arial.ttf", "Arial Bold.ttf", "Verdana.ttf",
              "Verdana Bold.ttf", "Tahoma.ttf", "Tahoma Bold.ttf", "Georgia.ttf", "Times New Roman.ttf",
              "Trebuchet MS.ttf", "Courier New.ttf", "Arial Narrow.ttf", "Microsoft Sans Serif.ttf"]
UI_WORDS = """File Edit View Insert Format Tools Window Help Open Save Close Undo Redo Cut Copy Paste Delete Select All
Find Replace Settings Preferences Account Sign in Sign out Log out Profile Home Back Forward Reload Search Filter Sort
Share Export Import Download Upload New Folder Document Untitled Recent Favorites Trash Inbox Sent Drafts Archive Spam
Reply Forward Compose Send Cancel OK Apply Done Next Previous Continue Submit Confirm Learn more Show all Hide Details
Notifications Privacy Security Display Sound Network Bluetooth Battery Keyboard Mouse Trackpad Printers Users General
Dashboard Overview Analytics Reports Projects Tasks Team Members Calendar Messages Files Activity Billing Pricing Plans
Add Remove Edit Rename Duplicate Move Pin Unpin Mute Follow Like Comment Subscribe Cart Checkout Order Shipping Total
Terminal Console Output Problems Debug Run Build Test Branch Commit Push Pull Merge Status Changes Staged Extensions
Name Date Size Kind Modified Created Type Description Owner Location Tags Version Language Theme Font Zoom Layout""".split()
TLDS = ["com", "org", "net", "io", "dev", "edu", "app"]


def _wikitext() -> list[str]:
    import glob

    import pandas as pd

    files = glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--wikitext/snapshots/*/wikitext-2-raw-v1/train-*.parquet"))
    if not files:
        return []
    words = " ".join(pd.read_parquet(files[0])["text"].tolist()).split()
    return [w for w in words if w not in {"@,@", "@.@", "="} and set(w) <= CHARSET]


def make_text(rng: random.Random, wiki: list[str]) -> str:
    r = rng.random()
    if r < 0.30 and wiki:  # running text
        i = rng.randrange(len(wiki) - 12)
        s = " ".join(wiki[i:i + rng.randint(1, 9)])
        s = re.sub(r" ([,.;:!?)\]'])", r"\1", re.sub(r"([(\[]) ", r"\1", s))  # wikitext spaces out punctuation
        s = s.replace(" @-@ ", "-").lstrip("= ").rstrip(" =")
    elif r < 0.55:  # UI labels
        s = " ".join(rng.choice(UI_WORDS) for _ in range(rng.randint(1, 4)))
        s = rng.choice([s, s.upper(), s.lower(), s.title()])
    elif r < 0.68:  # numbers
        s = rng.choice([f"{rng.randint(0, 99999):,}", f"${rng.uniform(0, 9999):,.2f}", f"{rng.uniform(0, 100):.1f}%",
                        f"{rng.randint(1, 12)}/{rng.randint(1, 28)}/{rng.randint(2019, 2026)}",
                        f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}", f"{rng.randint(1, 999)} items",
                        f"Q{rng.randint(1, 4)} {rng.randint(2019, 2026)}", f"{rng.uniform(0, 999):.1f} MB",
                        f"v{rng.randint(0, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 99)}",
                        f"({rng.randint(100, 999)}) {rng.randint(100, 999)}-{rng.randint(1000, 9999)}"])
    elif r < 0.80:  # web / file things
        w = [x.lower() for x in rng.sample(wiki or UI_WORDS, 3)]
        w = [re.sub(r"[^a-z0-9]", "", x) or "app" for x in w]
        s = rng.choice([f"https://www.{w[0]}.{rng.choice(TLDS)}/{w[1]}", f"{w[0]}.{rng.choice(TLDS)}",
                        f"{w[0]}.{w[1]}@{w[2]}.{rng.choice(TLDS)}", f"~/{w[0]}/{w[1]}_{w[2]}.py",
                        f"/usr/local/{w[0]}/{w[1]}", f"{w[0]}_{w[1]}.{rng.choice(['csv', 'pdf', 'png', 'json', 'docx'])}",
                        f"@{w[0]}{rng.randint(1, 99)}", f"#{w[1]}"])
    elif r < 0.88:  # shortcuts and code
        s = rng.choice([f"Ctrl+{rng.choice('ABCDEFNOPSTVWXZ')}", f"Ctrl+Shift+{rng.choice('ABCDEFNPTZ')}",
                        f"Alt+F{rng.randint(1, 12)}", f"{rng.choice(UI_WORDS).lower()}({rng.randint(0, 9)})",
                        f"{rng.choice(UI_WORDS)}{rng.choice(UI_WORDS)}.{rng.choice(['tsx', 'js', 'py', 'md'])}",
                        f"git {rng.choice(['status', 'commit -m', 'push origin', 'checkout -b'])} {rng.choice(UI_WORDS).lower()}"])
    else:  # mixed
        s = f"{rng.choice(UI_WORDS)} ({rng.randint(1, 999)})" if rng.random() < 0.5 else \
            f"{rng.choice(UI_WORDS)}: {rng.choice(wiki or UI_WORDS)}"
    s = s.replace("@-@", "-").replace("@,@", ",").replace("@.@", ".")
    s = "".join(c for c in s if c in CHARSET).strip().lstrip(",.;:'\" ")
    return re.sub(r" {2,}", " ", s)[:60].strip() or "OK"


def render_line(rng: random.Random, text: str, fonts: list[Path]) -> np.ndarray:
    """An RGB screen patch with one line of text, cropped like a CRAFT box (a margin around the text)."""
    scale = rng.choice([1, 1, 2])
    size = rng.randint(10, 26) * scale
    font = ImageFont.truetype(str(rng.choice(fonts)), size)
    dark_bg = rng.random() < 0.25
    bg = tuple(rng.randint(0, 60) for _ in range(3)) if dark_bg else tuple(rng.randint(200, 255) for _ in range(3))
    if rng.random() < 0.15:  # colored panels and buttons
        bg = tuple(rng.randint(30, 230) for _ in range(3))
    lum = sum(bg) / 3
    fg = tuple(rng.randint(200, 255) for _ in range(3)) if lum < 128 else tuple(rng.randint(0, 90) for _ in range(3))
    if rng.random() < 0.2:  # link / accent colors
        fg = rng.choice([(26, 115, 232), (0, 102, 204), (220, 53, 69), (25, 135, 84)]) if lum >= 128 else (120, 180, 255)
    x0, y0, x1, y1 = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=font)
    pad = int(size * 0.6)
    img = Image.new("RGB", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), bg)
    d = ImageDraw.Draw(img)
    d.text((pad - x0, pad - y0), text, fill=fg, font=font)
    if rng.random() < 0.1:  # an underline (links) or a box edge nearby
        d.line([(pad, pad + y1 - y0 + 2), (pad + x1 - x0, pad + y1 - y0 + 2)], fill=fg, width=max(1, scale))
    arr = np.asarray(img)
    # a CRAFT-like box: the text's extent plus ~10% of its height, a little jitter on each side
    h = y1 - y0
    m = [max(0, int(h * rng.uniform(0.02, 0.3))) for _ in range(4)]
    crop = arr[max(0, pad - m[1]): pad + h + m[3], max(0, pad - m[0]): pad + (x1 - x0) + m[2]]
    if size >= 16 and rng.random() < 0.3:  # mild softness (scaled screenshots); never on small text
        f = rng.uniform(0.65, 0.85)
        small = (max(1, int(crop.shape[1] * f)), max(1, int(crop.shape[0] * f)))
        crop = np.asarray(Image.fromarray(crop).resize(small, Image.BILINEAR).resize((crop.shape[1], crop.shape[0]),
                                                                                      Image.BILINEAR))
    return crop


def build_synth(args) -> None:
    from easyocr.utils import compute_ratio_and_resize, reformat_input

    rng = random.Random(args.seed)
    fonts = [d / f for f in FONT_NAMES for d in FONT_DIRS if (d / f).exists()]
    print(f"[synth] {len(fonts)} fonts: {', '.join(sorted({f.stem for f in fonts}))}", flush=True)
    wiki = _wikitext()
    print(f"[synth] wikitext words: {len(wiki):,}", flush=True)
    lines_dir = OUT / "lines" / "synth"
    lines_dir.mkdir(parents=True, exist_ok=True)
    with open(OUT / "synth.jsonl", "w") as out:
        for k in range(args.n):
            text = make_text(rng, wiki)
            rgb = render_line(rng, text, fonts)
            _, grey = reformat_input(rgb)  # as the reader converts a screenshot (RGB treated as BGR)
            crop, _ = compute_ratio_and_resize(grey, grey.shape[1], grey.shape[0], 64)
            p = lines_dir / f"s{k:06d}.png"
            Image.fromarray(crop).save(p)
            out.write(json.dumps({"path": str(p.relative_to(OUT)), "text": text, "source": "synth", "app": "synthetic",
                                  "split": "train", "teacher_conf": None}) + "\n")
            if (k + 1) % 5000 == 0:
                print(f"  {k + 1}/{args.n}", flush=True)
    print(f"[synth] {args.n} lines -> {OUT / 'synth.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["desktop", "synth"])
    ap.add_argument("--n", type=int, default=60000, help="synthetic lines")
    ap.add_argument("--limit", type=int, default=None, help="desktop: at most this many OS-Atlas screenshots")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"desktop": build_desktop, "synth": build_synth}[args.source](args)


if __name__ == "__main__":
    main()
