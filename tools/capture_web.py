"""Screenshot web pages in headless Chromium, with draft labels taken from the page's own DOM.

    python tools/capture_web.py pages.tsv                                  # 1440x900 at 2x (Retina)
    python tools/capture_web.py pages.tsv --width 1920 --height 1080 --scale 1

pages.tsv has one page per line, ``app<TAB>url`` (lines starting with ``#`` are skipped). For each page:
  data/screens/web/<id>.png       the viewport
  data/labels/web/<id>.json       draft labels (ParseResult format, label_source "web")
and adds it to data/manifest.json. The split is assigned per app by the same hash as tools/capture.py,
unless --split is given. Pages already in the manifest are skipped, so a rerun only fills gaps.

What dom_labels.js labels, clipped to the viewport and skipped when hidden or covered by something else:
  - interactables: buttons, links, inputs, checkboxes, selects, menu items and tabs (ARIA roles too).
    An interactable showing only an icon is one "icon" element with its accessible name as caption.
  - icons that are not interactable (svg, small images, icon fonts), images, video and canvas.
  - text lines: visible words grouped into lines the way OCR groups them.
Not labeled: anything inside iframes, ::before/::after text, and text drawn on a canvas.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastparse.schema import Element, ParseResult  # noqa: E402
from tools.capture import DATA, slug, split_for  # noqa: E402

LABEL_JS = (Path(__file__).parent / "dom_labels.js").read_text()
FREEZE_CSS = ("*,*::before,*::after{animation-play-state:paused!important;transition:none!important;"
              "caret-color:transparent!important}")


def read_pages(path: Path) -> list[tuple[str, str]]:
    lines = [ln.strip() for ln in path.read_text().splitlines()]
    return [tuple(p.strip() for p in ln.split("\t")) for ln in lines if ln and not ln.startswith("#")]


def capture(page, url: str, settle_ms: int) -> tuple[bytes, list[dict]]:
    """Screenshot plus labels of the same frame: retried until label passes before and after the shot agree."""
    resp = page.goto(url, wait_until="load", timeout=60_000)
    if resp and resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status}")
    try:
        page.wait_for_load_state("networkidle", timeout=15_000)
    except Exception:  # pages that long-poll never go idle; the settle wait still applies
        pass
    page.add_style_tag(content=FREEZE_CSS)
    page.mouse.move(0, 0)
    page.wait_for_timeout(settle_ms)
    for _ in range(3):
        before = page.evaluate(LABEL_JS)
        png = page.screenshot()
        after = page.evaluate(LABEL_JS)
        if before == after:
            return png, after
        page.wait_for_timeout(1000)
    print(f"  warning: page kept changing, labels may be a frame off: {url}")
    return png, after


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", type=Path, help="TSV of app<TAB>url")
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--scale", type=int, default=2, help="device pixel ratio")
    ap.add_argument("--settle-ms", type=int, default=2500)
    ap.add_argument("--split", default=None, choices=["test", "val", "train", "dev"])
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright

    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    done = {e["id"] for e in manifest["images"]}
    (DATA / "screens" / "web").mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(viewport={"width": args.width, "height": args.height},
                                  device_scale_factor=args.scale, bypass_csp=True,  # CSP can block the freeze style
                                  locale="en-US", timezone_id="America/New_York")
        counts: dict[str, int] = {}
        for app, url in read_pages(args.pages):
            counts[app] = counts.get(app, 0) + 1
            sid = f"web_{slug(app)}_{counts[app]:02d}"
            if sid in done:
                continue
            page = ctx.new_page()
            try:
                png, raw = capture(page, url, args.settle_ms)
            except Exception as e:  # one broken site should not stop the batch
                print(f"  failed {app} {url}: {e}")
                continue
            finally:
                page.close()

            img_rel, label_rel = f"screens/web/{sid}.png", f"labels/web/{sid}.json"
            (DATA / img_rel).write_bytes(png)
            label = ParseResult(elements=[Element(id=i, **e) for i, e in enumerate(raw)],
                                width=args.width * args.scale, height=args.height * args.scale, image=img_rel,
                                meta={"app": app, "url": url, "scale": args.scale, "label_source": "web"})
            label.validate()
            label.save(DATA / label_rel)
            manifest["images"].append({"id": sid, "image": img_rel, "label": label_rel,
                                       "split": args.split or split_for(app), "app": app, "scale": args.scale,
                                       "source": "web", "url": url})
            manifest_path.write_text(json.dumps(manifest, indent=1))
            print(f"{sid:40s} {len(label.elements):4d} elements  {url}")
        browser.close()


if __name__ == "__main__":
    main()
