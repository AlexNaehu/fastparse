"""Training lines for the text reader (pruning + fine-tuning), from apps outside the test split.

    python experiments/ocr/build_line_dataset.py desktop         # OS-Atlas Linux screenshots of non-test apps + dev
    python experiments/ocr/build_line_dataset.py synth --n 60000  # rendered UI-style lines
    python experiments/ocr/build_line_dataset.py synth2 --n 60000 # hard cases: maps, outlines, tiny text, symbols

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
- synth2: the cases the baseline reader gets wrong on real screens, with exact targets: text drawn over
  maps, photos and gradients (blurred screenshot patches, smooth color fields with border/road lines),
  white text with a dark outline or dark text with a halo, small caps, italics (sheared), tiny text
  (7-13 px, upscaled to 64 px by the reader's own resize), low contrast, and characters english_g2 can't
  output (easyocr_lines.EXTRA_CHARS: degree sign, curly quotes, dashes, bullets...). The box around the
  text is jittered (loose, tight, sometimes clipping the top/bottom of the glyphs like a tight finder
  box), so the reader doesn't depend on one finder's margins.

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
from fastparse.components.ocr.easyocr_lines import EXTRA_CHARS  # noqa: E402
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

    from fastparse.components.ocr import EasyOCRReader, build_finder
    from fastparse.components.ocr.easyocr_lines import line_crops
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
            crops = [c for _, c, _ in line_crops(arr, quads)]  # the reader's own crops, in its order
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


# --------------------------------------------------------------------------- synthetic, hard cases (v2)

CHARSET2 = CHARSET | set(EXTRA_CHARS)
PLACE_WORDS = ["LAKE {}", "GULF OF {}", "{} RIVER", "{} BAY", "NORTH {}", "SOUTH {}", "{} SEA", "MOUNT {}",
               "{} ISLAND", "{} STRAIT", "NEW {}", "{} COUNTY", "{} NATIONAL PARK", "{}", "{}", "{}"]


def _proper_nouns(wiki: list[str]) -> list[str]:
    words = {w for w in wiki if len(w) >= 4 and w.isalpha() and w[0].isupper() and w[1:].islower()}
    return sorted(words) or [w for w in UI_WORDS if len(w) >= 4]


def make_text2(rng: random.Random, wiki: list[str], nouns: list[str]) -> tuple[str, str]:
    """(text, kind). kind 'place' asks for map-label styling."""
    r = rng.random()
    if r < 0.30:
        return make_text(rng, wiki), "ui"
    if r < 0.50:  # map labels: places, states, seas
        s = rng.choice(PLACE_WORDS).format(rng.choice(nouns).upper())
        if rng.random() < 0.3:
            s = s.title()
        return s, "place"
    if r < 0.65:  # weather and measurements with the degree sign
        t = lambda: rng.randint(-20, 110)  # noqa: E731
        s = rng.choice([f"{t()}°", f"{t()}°", f"{t()}° / {t()}°", f"{t()}°F", f"{t()}°C", f"{t()}° {rng.choice(['F', 'C'])}",
                        f"Feels like {t()}°", f"H: {t()}° L: {t()}°", f"{rng.uniform(0, 360):.1f}°",
                        f"{rng.randint(0, 89)}°{rng.randint(0, 59)}' {rng.choice('NS')}", f"{t()}°  {rng.randint(0, 99)}%",
                        f"{rng.choice(['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'])} {rng.randint(1, 31)}"])
        return s, rng.choice(["place", "ui"])
    if r < 0.85:  # typography english_g2 can't output
        w = lambda: rng.choice(wiki or UI_WORDS)  # noqa: E731
        u = lambda: rng.choice(UI_WORDS)  # noqa: E731
        s = rng.choice([f"“{w()} {w()}”", f"‘{w()}’", f"{w()}’s {w()}", f"Don’t {u().lower()}", f"It’s {w()}",
                        f"{rng.randint(1, 50)}–{rng.randint(51, 99)}", f"{w()} — {w()}", f"{u()} – {u()}",
                        f"{u()} • {u()} • {u()}", f"• {w()} {w()}", f"{u()}…", f"Read more…", f"Loading…",
                        f"© {rng.randint(1998, 2026)} {w()} Inc.", f"{w()}®", f"{w()}™", f"{rng.randint(1, 9)} × {rng.randint(1, 99)}",
                        f"{rng.randint(640, 3840)}×{rng.randint(480, 2160)}", f"{u()} →", f"Next →", f"→ {u()}",
                        f"{u()} · {u()}", f"{rng.randint(1, 59)} min · {u()}"])
        return s, "ui"
    s = " ".join(rng.choice(UI_WORDS) for _ in range(rng.randint(1, 3)))  # labels for small caps / italics
    return s, "label"


def _clean2(s: str) -> str:
    s = "".join(c for c in s if c in CHARSET2).strip()
    return re.sub(r" {2,}", " ", s)[:60].strip() or "OK"


_TOFU: dict = {}


def _font_has(font_path: Path, text: str) -> bool:
    """Whether every non-ASCII character of text has a glyph in the font (not the .notdef box)."""
    for c in {c for c in text if ord(c) > 126}:
        key = (font_path, c)
        if key not in _TOFU:
            f = ImageFont.truetype(str(font_path), 24)
            notdef = bytes(f.getmask("\U000F0000"))
            _TOFU[key] = bytes(f.getmask(c)) != notdef
        if not _TOFU[key]:
            return False
    return True


def _smooth_field(rng: random.Random, w: int, h: int) -> np.ndarray:
    """A map-like background: a few color blobs blended smoothly, sometimes with border/road lines."""
    gw, gh = rng.randint(2, 6), rng.randint(2, 4)
    if rng.random() < 0.5:  # weather-map palette (blues, greens, yellows, oranges)
        pal = [(40, 90, 170), (60, 140, 190), (70, 170, 120), (120, 190, 80), (220, 200, 70), (230, 140, 60),
               (200, 70, 60), (150, 80, 160)]
        cells = [[rng.choice(pal) for _ in range(gw)] for _ in range(gh)]
    else:
        cells = [[tuple(rng.randint(0, 255) for _ in range(3)) for _ in range(gw)] for _ in range(gh)]
    img = Image.fromarray(np.asarray(cells, np.uint8)).resize((w, h), Image.BICUBIC)
    if rng.random() < 0.5:
        d = ImageDraw.Draw(img)
        for _ in range(rng.randint(1, 4)):
            pts = [(rng.randint(0, w), rng.randint(0, h)) for _ in range(rng.randint(2, 4))]
            d.line(pts, fill=tuple(rng.randint(150, 255) for _ in range(3)), width=rng.choice([1, 1, 2]))
    return np.asarray(img)


def _background(rng: random.Random, w: int, h: int, screens: list[np.ndarray]) -> tuple[np.ndarray, str]:
    from PIL import ImageFilter

    r = rng.random()
    if r < 0.30 and screens:  # a real screenshot patch, blurred until its own text is illegible
        s = rng.choice(screens)
        H, W = s.shape[:2]
        f = max(w / W, h / H, rng.uniform(0.5, 2.0))
        s = np.asarray(Image.fromarray(s).resize((max(w, int(W * f)), max(h, int(H * f)))))
        y, x = rng.randint(0, s.shape[0] - h), rng.randint(0, s.shape[1] - w)
        patch = Image.fromarray(s[y:y + h, x:x + w]).filter(ImageFilter.GaussianBlur(rng.uniform(4, 9)))
        return np.asarray(patch), "photo"
    if r < 0.65:
        return _smooth_field(rng, w, h), "map"
    if r < 0.85:  # flat colored panel
        return np.full((h, w, 3), [rng.randint(0, 255) for _ in range(3)], np.uint8), "flat"
    a, b = [np.array([rng.randint(0, 255) for _ in range(3)], np.float32) for _ in range(2)]  # gradient
    t = np.linspace(0, 1, w if rng.random() < 0.5 else h, dtype=np.float32)
    g = a + (b - a) * t[:, None]
    g = np.broadcast_to(g[None], (h, w, 3)) if len(t) == w else np.broadcast_to(g[:, None], (h, w, 3))
    return np.ascontiguousarray(g.astype(np.uint8)), "gradient"


def _draw_chars(layer: Image.Image, x: float, base: float, text: str, fonts: list, fill, stroke: int, stroke_fill):
    d = ImageDraw.Draw(layer)
    for c, f in zip(text, fonts):
        d.text((x, base), c, font=f, fill=fill, anchor="ls", stroke_width=stroke, stroke_fill=stroke_fill)
        x += f.getlength(c)


def render_line2(rng: random.Random, text: str, kind: str, fonts: list[Path], screens: list[np.ndarray]):
    """(RGB crop, label). The label differs from text only for small caps (shown in capitals)."""
    tiny = rng.random() < 0.45
    size = rng.randint(7, 13) if tiny else rng.randint(12, 28)
    font_path = rng.choice([f for f in fonts if _font_has(f, text)] or fonts)
    label = text
    small_caps = kind in ("place", "label") and rng.random() < 0.35 and any(c.islower() for c in text)
    if small_caps:  # lowercase letters drawn as smaller capitals
        sc = rng.uniform(0.72, 0.85)
        big, small = ImageFont.truetype(str(font_path), size), ImageFont.truetype(str(font_path), max(6, round(size * sc)))
        chars = "".join(c.upper() for c in text)
        fs = [small if c.islower() else big for c in text]
        label = chars
    else:
        chars, fs = text, [ImageFont.truetype(str(font_path), size)] * len(text)
    spacing = rng.choice([0, 0, 0, 1, 2]) if kind == "place" else 0  # letter-spaced map labels

    outline = kind == "place" and rng.random() < 0.6 or rng.random() < 0.1
    stroke = rng.choice([1, 1, 2]) if outline and size >= 9 else (1 if outline else 0)
    pad = size + 4
    adv = sum(f.getlength(c) for c, f in zip(chars, fs)) + spacing * size * 0.08 * len(chars)
    layer = Image.new("RGBA", (int(adv) + 2 * pad, int(size * 1.6) + 2 * pad), (0, 0, 0, 0))

    w, h = layer.size
    bg, bg_kind = _background(rng, w, h, screens)
    lum = float(bg.mean())
    if outline:  # white on dark outline, or dark on a light halo
        if rng.random() < 0.7:
            fill, sfill = tuple(rng.randint(225, 255) for _ in range(3)), tuple(rng.randint(0, 60) for _ in range(3))
        else:
            fill, sfill = tuple(rng.randint(0, 50) for _ in range(3)), tuple(rng.randint(210, 255) for _ in range(3))
    else:
        contrast = rng.uniform(85, 125) if rng.random() < 0.2 else rng.uniform(130, 220)
        v = lum - contrast if lum > 128 else lum + contrast
        v = int(np.clip(v, 0, 255))
        jitter = lambda: int(np.clip(v + rng.randint(-25, 25), 0, 255))  # noqa: E731
        fill, sfill = (jitter(), jitter(), jitter()), None
        if rng.random() < 0.15:
            fill = rng.choice([(255, 255, 255), (20, 20, 20), (26, 115, 232), (220, 53, 69), (255, 210, 0)])
    base = pad + size * 1.15
    if spacing:
        x = pad
        for c, f in zip(chars, fs):
            _draw_chars(layer, x, base, c, [f], fill + (255,), stroke, (sfill or fill) + (255,))
            x += f.getlength(c) + spacing * size * 0.08
    else:
        _draw_chars(layer, pad, base, chars, fs, fill + (255,), stroke, (sfill or fill) + (255,))
    if kind in ("place", "label") and rng.random() < 0.35 or rng.random() < 0.05:  # italic: shear the text layer
        k = rng.uniform(0.12, 0.3)
        layer = layer.transform(layer.size, Image.AFFINE, (1, k, -k * base, 0, 1, 0), Image.BICUBIC)
    img = Image.fromarray(bg).convert("RGBA")
    img.alpha_composite(layer)
    arr = np.asarray(img.convert("RGB"))

    alpha = np.asarray(layer)[:, :, 3]
    ys, xs = np.nonzero(alpha > 40)
    if len(xs) == 0:
        return None, label
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    th = y1 - y0
    # finder-like box around the ink: loose or tight, sometimes clipping the top/bottom of the glyphs
    if rng.random() < 0.15:
        mt, mb = [int(-th * rng.uniform(0.0, 0.15)) for _ in range(2)]
    else:
        mt, mb = [int(th * rng.uniform(0.0, 0.45)) for _ in range(2)]
    ml, mr = [int(th * rng.uniform(0.0, 0.6)) for _ in range(2)]
    crop = arr[max(0, y0 - mt): min(h, y1 + mb), max(0, x0 - ml): min(w, x1 + mr)]
    if crop.shape[0] < 4 or crop.shape[1] < 4:
        return None, label
    if not tiny and rng.random() < 0.3:  # softness of a scaled screenshot
        f = rng.uniform(0.55, 0.85)
        small_sz = (max(1, int(crop.shape[1] * f)), max(1, int(crop.shape[0] * f)))
        crop = np.asarray(Image.fromarray(crop).resize(small_sz, Image.BILINEAR).resize((crop.shape[1], crop.shape[0]),
                                                                                       Image.BILINEAR))
    if rng.random() < 0.15:  # JPEG-compressed screenshots and map tiles
        import io
        buf = io.BytesIO()
        Image.fromarray(crop).save(buf, "JPEG", quality=rng.randint(35, 85))
        crop = np.asarray(Image.open(buf).convert("RGB"))
    return crop, label


def _screens_for_backgrounds() -> list[np.ndarray]:
    """Non-test screenshots (OS-Atlas non-test apps from `desktop`, plus dev) used as blurred backgrounds."""
    from fastparse.eval.data import load_samples

    out = [np.asarray(Image.open(p).convert("RGB")) for p in sorted((OUT / "screens").glob("*.png"))]
    out += [np.asarray(s.load_image().convert("RGB")) for s in load_samples("dev", labeled_only=False)]
    return out


def build_synth2(args) -> None:
    from easyocr.utils import compute_ratio_and_resize, reformat_input

    rng = random.Random(args.seed + 1)
    fonts = [d / f for f in FONT_NAMES for d in FONT_DIRS if (d / f).exists()]
    wiki = _wikitext()
    nouns = _proper_nouns(wiki)
    screens = _screens_for_backgrounds()
    print(f"[synth2] {len(fonts)} fonts, {len(wiki):,} wikitext words, {len(nouns):,} proper nouns, "
          f"{len(screens)} background screenshots", flush=True)
    lines_dir = OUT / "lines" / "synth2"
    lines_dir.mkdir(parents=True, exist_ok=True)
    k = 0
    with open(OUT / "synth2.jsonl", "w") as out:
        while k < args.n:
            text, kind = make_text2(rng, wiki, nouns)
            text = _clean2(text)
            try:
                rgb, label = render_line2(rng, text, kind, fonts, screens)
            except OSError:  # a font that can't lay out this size/text (FreeType errors); draw another line
                continue
            if rgb is None:
                continue
            _, grey = reformat_input(rgb)  # as the reader converts a screenshot (RGB treated as BGR)
            crop, _ = compute_ratio_and_resize(grey, grey.shape[1], grey.shape[0], 64)
            p = lines_dir / f"h{k:06d}.png"
            Image.fromarray(crop).save(p)
            out.write(json.dumps({"path": str(p.relative_to(OUT)), "text": label, "source": "synth2",
                                  "app": "synthetic", "split": "train", "teacher_conf": None, "kind": kind},
                                 ensure_ascii=False) + "\n")
            k += 1
            if k % 5000 == 0:
                print(f"  {k}/{args.n}", flush=True)
    print(f"[synth2] {args.n} lines -> {OUT / 'synth2.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["desktop", "synth", "synth2"])
    ap.add_argument("--n", type=int, default=60000, help="synthetic lines")
    ap.add_argument("--limit", type=int, default=None, help="desktop: at most this many OS-Atlas screenshots")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"desktop": build_desktop, "synth": build_synth, "synth2": build_synth2}[args.source](args)


if __name__ == "__main__":
    main()
