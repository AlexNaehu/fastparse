"""Real screen text lines with exact labels, for training and validating the text reader.

    python experiments/ocr/build_real_lines.py capture val      # screenshots + DOM text lines (headless Chromium)
    python experiments/ocr/build_real_lines.py lines val        # crops on DOM boxes and on matched CRAFT boxes
    python experiments/ocr/build_real_lines.py sheets val       # contact sheets of lines the baseline disagrees on
    python experiments/ocr/build_real_lines.py lines val        # rerun after editing checks_val.json

Pages come from ``data/reader_pages_{val,train}.tsv``. Every app there hashes to that split
(``tools/capture.split_for``), and no page's domain (or a parent domain) appears in the test split; both are
checked before anything is captured. Each page is captured twice, at 1440x900 @2x and 1920x1080 @1x, the two
settings the test split's web screenshots use, so small 1x text is well represented.

Labels are the page's own text: ``tools/dom_labels.js`` groups visible words into lines the way OCR does
and skips words that are hidden, covered or mostly clipped. Each line gives up to two crops:
- ``box="dom"``: the DOM line box plus a small fixed margin (no finder involved).
- ``box="craft"``: a baseline CRAFT box matched one-to-one to a DOM line (IoU >= 0.5, no other DOM line
  centered inside it). This is what the reader sees in the pipeline.

Labels can still be wrong where the DOM and the screen differ: text cut with an ellipsis, text drawn over by
an image, letter-spaced or reflowed text. ``sheets`` draws every line whose baseline reading is far from its
label (case-insensitive CER > 0.25) with its id, for checking by eye. Verdicts go in
``data/reader_train/real/checks_<split>.json`` as ``{"<id>": "<true text>" | null}`` (null drops the line).
A line is ``checked`` when it has a verdict or the baseline reading agrees with the label.

Output (git-ignored), read by ``train_reader.py``:
  data/reader_train/real/screens/<capture>.png, .json        screenshot + raw DOM labels
  data/reader_train/real/lines/<split>/<id>.png              native-size RGB crop
  data/reader_train/real/<split>.jsonl                       {"path", "text", "split", "app", "box", "checked",
                                                              "id", "capture", "scale", "height_px",
                                                              "baseline", "baseline_conf", "url"}
Never reads the test split.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastparse import paths  # noqa: E402
from tools.capture import slug, split_for  # noqa: E402

OUT = paths.DATA / "reader_train" / "real"
SETTINGS = [(1440, 900, 2), (1920, 1080, 1)]  # viewport width, height, device scale
MIN_H = 6  # px; shorter DOM lines are dropped
DISAGREE = 0.25  # baseline vs label CER above which a line goes on a contact sheet


def pages(split: str) -> list[tuple[str, str]]:
    path = paths.DATA / f"reader_pages_{split}.tsv"
    rows = [ln.rstrip("\n").split("\t") for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    test_domains = {urlparse(e["url"]).netloc.removeprefix("www.")
                    for e in json.loads((paths.DATA / "manifest.json").read_text())["images"] if e.get("url")}
    for app, url in rows:
        host = urlparse(url).netloc.removeprefix("www.")
        if split_for(app) != split:
            sys.exit(f"{app!r} hashes to {split_for(app)!r}, not {split!r}")
        if any(host == d or host.endswith("." + d) for d in test_domains):
            sys.exit(f"{url} is on a test-split domain")
    return [(a, u) for a, u in rows]


def captures(split: str) -> list[tuple[str, str, str, int]]:
    """(capture id, app, url, scale) for every page and setting, in order."""
    out, counts = [], {}
    for app, url in pages(split):
        counts[app] = counts.get(app, 0) + 1
        for w, h, s in SETTINGS:
            out.append((f"{slug(app)}_{counts[app]:02d}_{w}x{h}@{s}", app, url, s))
    return out


# --------------------------------------------------------------------------- capture

REJECT = re.compile(r"^\s*(reject( all)?( cookies)?|decline( all)?|deny( all)?|necessary (cookies )?only|"
                    r"only (allow )?(strictly )?(necessary|essential)( cookies)?|use necessary cookies only|"
                    r"continue without accepting)\s*$", re.I)


def _reject_cookies(page, url: str) -> None:
    """Load the page once and decline optional cookies if a consent banner offers it, so the banner doesn't
    cover the page (the choice is kept in the browser context). Never accepts anything."""
    try:
        page.goto(url, wait_until="load", timeout=60_000)
        page.wait_for_timeout(1500)
        for frame in page.frames:
            btn = frame.get_by_role("button", name=REJECT)
            if btn.count():
                btn.first.click(timeout=2000)
                page.wait_for_timeout(800)
                return
    except Exception:
        pass


def cmd_capture(args) -> None:
    from playwright.sync_api import sync_playwright

    from tools.capture_web import LABEL_JS, capture  # noqa: F401  (capture() evaluates LABEL_JS)

    shots = OUT / "screens"
    shots.mkdir(parents=True, exist_ok=True)
    todo = [c for c in captures(args.split) if not (shots / f"{c[0]}.json").exists()]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(**({"channel": args.channel} if args.channel else {}))
        for w, h, s in SETTINGS:
            ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=s, bypass_csp=True,
                                      locale="en-US", timezone_id="America/New_York")
            for cid, app, url, _ in [c for c in todo if c[0].endswith(f"_{w}x{h}@{s}")]:
                page = ctx.new_page()
                try:
                    _reject_cookies(page, url)
                    png, raw = capture(page, url, args.settle_ms)
                except Exception as e:  # one broken site should not stop the batch
                    print(f"  failed {cid} {url}: {str(e).splitlines()[0]}", flush=True)
                    continue
                finally:
                    page.close()
                (shots / f"{cid}.png").write_bytes(png)
                (shots / f"{cid}.json").write_text(json.dumps({"app": app, "url": url, "split": args.split, "scale": s,
                                                               "width": w * s, "height": h * s, "elements": raw}))
                n = sum(e["type"] == "text" for e in raw)
                print(f"{cid:45s} {n:4d} text lines  {url}", flush=True)
            ctx.close()
        browser.close()


# --------------------------------------------------------------------------- lines

def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def _clean_text(t: str) -> str | None:
    """Mathematical italic/bold letters (U+1D400-1D7FF, e.g. GeoGebra's x) -> plain letters; None for
    text with private-use characters (icon fonts), which no reader should write."""
    if any(0xE000 <= ord(c) <= 0xF8FF or ord(c) >= 0xF0000 for c in t):
        return None
    return "".join(unicodedata.normalize("NFKC", c) if 0x1D400 <= ord(c) <= 0x1D7FF else c for c in t)


def _dom_lines(meta: dict) -> list[tuple[list[float], str | None]]:
    """(box in px, text) per DOM text line, in label order; text None for lines that can't be used:
    private-use characters, or a box touching the screenshot's edge (text cut off by the viewport, which
    dom_labels.js doesn't catch vertically)."""
    W, H = meta["width"], meta["height"]
    out = []
    for e in meta["elements"]:
        t = (e.get("text") or "").strip()
        if e["type"] != "text" or not t or len(t) > 100:
            continue
        x1, y1, x2, y2 = e["bbox"][0] * W, e["bbox"][1] * H, e["bbox"][2] * W, e["bbox"][3] * H
        if y2 - y1 >= MIN_H and x2 - x1 >= 2:
            edge = x1 <= 1 or y1 <= 1 or x2 >= W - 1 or y2 >= H - 1
            out.append(([x1, y1, x2, y2], None if edge else _clean_text(t)))
    return out


def _faint(crop: np.ndarray) -> bool:
    """Almost nothing drawn in the crop (text the DOM has but the screen doesn't show): under 3% of pixels
    differ from the border's median grey by more than 40."""
    if crop.shape[0] < 2 or crop.shape[1] < 2:
        return True
    a = crop.astype(np.float32).mean(2)
    bg = np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]))
    return float((np.abs(a - bg) > 40).mean()) < 0.03


def _margin_box(b, W, H) -> list[int]:
    h = b[3] - b[1]
    return [max(0, int(b[0] - 0.15 * h)), max(0, int(b[1] - 0.05 * h)),
            min(W, int(np.ceil(b[2] + 0.15 * h))), min(H, int(np.ceil(b[3] + 0.05 * h)))]


def _cer(ref: str, hyp: str) -> float:
    from rapidfuzz.distance import Levenshtein

    return Levenshtein.distance(ref.lower(), hyp.lower()) / max(1, len(ref))


def cmd_lines(args) -> None:
    from fastparse.components.ocr import EasyOCRReader, build_finder, is_axis_aligned, xyxy_to_quad

    shots, cache = OUT / "screens", OUT / "craft_cache"
    cache.mkdir(parents=True, exist_ok=True)
    lines_dir = OUT / "lines" / args.split
    lines_dir.mkdir(parents=True, exist_ok=True)
    checks_path = OUT / f"checks_{args.split}.json"
    checks = json.loads(checks_path.read_text()) if checks_path.exists() else {}
    finder = teacher = None
    n = {"dom": 0, "craft": 0, "filtered": 0, "dropped": 0, "checked": 0}
    with open(OUT / f"{args.split}.jsonl", "w") as out:
        for cid, app, url, scale in captures(args.split):
            if not (shots / f"{cid}.json").exists():
                continue
            meta = json.loads((shots / f"{cid}.json").read_text())
            img = np.asarray(Image.open(shots / f"{cid}.png").convert("RGB"))
            H, W = img.shape[:2]
            dom = _dom_lines(meta)
            if not dom:
                continue
            cpath = cache / f"{cid}.json"
            if cpath.exists():
                craft = json.loads(cpath.read_text())
            else:
                finder = finder or build_finder("craft", device=args.device)
                craft = [[[float(x), float(y)] for x, y in q] for q in finder.find(img)]
                cpath.write_text(json.dumps(craft))
            craft = [q for q in craft if is_axis_aligned(q)]
            cboxes = [[q[0][0], q[0][1], q[2][0], q[2][1]] for q in craft]

            # one-to-one CRAFT <-> DOM matches
            matched = {}
            for ci, cb in enumerate(cboxes):
                centers = [di for di, (b, _) in enumerate(dom)
                           if cb[0] <= (b[0] + b[2]) / 2 <= cb[2] and cb[1] <= (b[1] + b[3]) / 2 <= cb[3]]
                if len(centers) != 1:
                    continue
                di = centers[0]
                iou = _iou(cb, dom[di][0])
                if iou >= 0.5 and (di not in matched or iou > matched[di][1]):
                    matched[di] = (ci, iou)

            items = [("dom", di, _margin_box(b, W, H)) for di, (b, _) in enumerate(dom)]
            items += [("craft", di, [max(0, int(cboxes[ci][0])), max(0, int(cboxes[ci][1])), min(W, int(cboxes[ci][2])),
                                     min(H, int(cboxes[ci][3]))]) for di, (ci, _) in matched.items()]
            items = [it for it in items if it[2][2] - it[2][0] >= 2 and it[2][3] - it[2][1] >= MIN_H
                     and dom[it[1]][1] is not None]
            teacher = teacher or EasyOCRReader("cpu", quantize=False)
            reads = []
            for k in range(0, len(items), 200):  # recognize() reads in its own order; one box per call keeps them aligned
                for _, _, b in items[k:k + 200]:
                    r = teacher.read(img, [xyxy_to_quad(*b)])
                    reads.append((r[0].text, r[0].score) if r else ("", 0.0))
            for (kind, di, b), (btext, bconf) in zip(items, reads):
                lid = f"{cid}:{kind}:{di:04d}"
                text = dom[di][1]
                crop = img[b[1]:b[3], b[0]:b[2]]
                if text is None or _faint(crop):
                    n["filtered"] += 1
                    continue
                verdict = checks.get(lid, checks.get(f"{cid}:dom:{di:04d}", ...))  # a DOM-line verdict covers its CRAFT crop
                if verdict is None:
                    n["dropped"] += 1
                    continue
                checked = verdict is not ... or _cer(text, btext) <= 0.1
                if verdict is not ...:
                    text = verdict
                p = lines_dir / f"{lid.replace(':', '_').replace('@', '_')}.png"
                if not p.exists():
                    Image.fromarray(crop).save(p)
                out.write(json.dumps({"path": str(p.relative_to(OUT.parent)), "text": text, "split": args.split,
                                      "app": app, "box": kind, "checked": bool(checked), "id": lid, "capture": cid,
                                      "scale": scale, "height_px": b[3] - b[1], "baseline": btext,
                                      "baseline_conf": round(float(bconf), 4), "url": url}) + "\n")
                n[kind] += 1
                n["checked"] += bool(checked)
            print(f"  {cid:45s} dom={len(dom):4d} craft-matched={len(matched):4d}", flush=True)
    print(f"[{args.split}] {n} -> {OUT / f'{args.split}.jsonl'}")


# --------------------------------------------------------------------------- contact sheets

def cmd_sheets(args) -> None:
    recs = [json.loads(ln) for ln in open(OUT / f"{args.split}.jsonl")]
    checks_path = OUT / f"checks_{args.split}.json"
    checks = json.loads(checks_path.read_text()) if checks_path.exists() else {}
    todo = [r for r in recs if r["box"] == "dom" and r["id"] not in checks and _cer(r["text"], r["baseline"]) > DISAGREE]
    print(f"[{args.split}] {len(todo)} DOM lines to check (baseline CER > {DISAGREE})")
    sheet_dir = OUT / f"sheets_{args.split}"
    sheet_dir.mkdir(exist_ok=True)
    for old in sheet_dir.glob("*.png"):
        old.unlink()
    font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 15)
    per, row_h, width = args.per_sheet, 52, 1300
    index = {}
    for s in range(0, len(todo), per):
        chunk = todo[s:s + per]
        sheet = Image.new("RGB", (width, row_h * len(chunk)), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk):
            k = s + i
            index[k] = r["id"]
            crop = Image.open(OUT.parent / r["path"]).convert("RGB")
            crop = crop.resize((max(1, int(crop.width * 32 / crop.height)), 32))
            crop = crop.crop((0, 0, min(crop.width, 620), 32))
            y = i * row_h
            sheet.paste(crop, (60, y + 2))
            d.text((4, y + 8), f"{k}", fill="black", font=font)
            d.text((690, y + 2), f"L: {r['text'][:58]}", fill=(0, 110, 0), font=font)
            d.text((690, y + 22), f"B: {r['baseline'][:58]}", fill=(190, 0, 0), font=font)
            d.line([(0, y + row_h - 2), (width, y + row_h - 2)], fill=(220, 220, 220))
        sheet.save(sheet_dir / f"sheet_{s // per:03d}.png")
    (sheet_dir / "index.json").write_text(json.dumps(index))
    print(f"  {len(range(0, len(todo), per))} sheets -> {sheet_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["capture", "lines", "sheets"])
    ap.add_argument("split", choices=["val", "train"])
    ap.add_argument("--settle-ms", type=int, default=2500)
    ap.add_argument("--channel", default=None, help="capture: a system browser, e.g. 'chrome'")
    ap.add_argument("--per-sheet", type=int, default=30)
    ap.add_argument("--device", default="cpu", help="lines: device for CRAFT (cpu, mps, cuda)")
    args = ap.parse_args()
    {"capture": cmd_capture, "lines": cmd_lines, "sheets": cmd_sheets}[args.cmd](args)


if __name__ == "__main__":
    main()
