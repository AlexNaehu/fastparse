"""Capture a screenshot of the focused window, plus draft labels from the macOS accessibility tree.

    python tools/capture.py --app Slack --complexity busy --delay 3
    python tools/capture.py --app Finder --complexity simple --delay 3 --no-ax

After --delay seconds (switch to the app you want), saves:
  data/screens/<id>.png         the focused window only (Retina pixels)
  data/labels/ax/<id>.json      draft labels from the accessibility tree (ParseResult format)
and adds the screenshot to data/manifest.json. Accessibility labels are a
*draft*: apps often skip labels (the problem FastParse addresses), so gold
labels must be checked by hand before going in the test split.

Split: assigned per app by hash (about 30% of apps -> test, 10% -> val, the
rest -> train) so test apps are never seen in training. Override with --split.

macOS permissions (System Settings > Privacy & Security) for the app running
this script (Terminal / VS Code): Screen Recording (for pixels) and
Accessibility (for --ax labels).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastparse.schema import Element, ParseResult  # noqa: E402

DATA = ROOT / "data"

# AX role -> (FastParse type, interactable)
ROLE_TYPE = {
    "AXButton": ("button", True), "AXPopUpButton": ("button", True), "AXMenuButton": ("button", True),
    "AXDisclosureTriangle": ("button", True), "AXIncrementor": ("button", True),
    "AXCheckBox": ("checkbox", True), "AXRadioButton": ("checkbox", True), "AXSwitch": ("checkbox", True),
    "AXTextField": ("input", True), "AXTextArea": ("input", True), "AXSearchField": ("input", True),
    "AXComboBox": ("input", True), "AXSlider": ("other", True),
    "AXLink": ("link", True), "AXMenuItem": ("menu", True), "AXMenuBarItem": ("menu", True),
    "AXStaticText": ("text", False), "AXImage": ("image", False),
}
MAX_ELEMENTS, MAX_DEPTH = 5000, 60


def split_for(app: str) -> str:
    h = int(hashlib.md5(app.strip().lower().encode()).hexdigest(), 16) % 10
    return "test" if h < 3 else "val" if h == 3 else "train"


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# --------------------------------------------------------------------------- macOS accessibility

def _ax():
    import ApplicationServices as AS

    return AS


def ax_attr(el, name):
    err, val = _ax().AXUIElementCopyAttributeValue(el, name, None)
    return val if err == 0 else None


def ax_frame(el):
    AS = _ax()
    pos, size = ax_attr(el, "AXPosition"), ax_attr(el, "AXSize")
    if pos is None or size is None:
        return None
    ok1, p = AS.AXValueGetValue(pos, AS.kAXValueCGPointType, None)
    ok2, s = AS.AXValueGetValue(size, AS.kAXValueCGSizeType, None)
    return (p.x, p.y, s.width, s.height) if ok1 and ok2 else None


def frontmost_app():
    from AppKit import NSWorkspace

    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    return app.localizedName(), app.processIdentifier()


def focused_window(pid):
    AS = _ax()
    app = AS.AXUIElementCreateApplication(pid)
    return ax_attr(app, "AXFocusedWindow") or (ax_attr(app, "AXWindows") or [None])[0]


def walk_ax(window, win_frame) -> list[Element]:
    """Collect labeled elements inside the window, in window-normalized coordinates."""
    wx, wy, ww, wh = win_frame
    out, stack = [], [(window, 0)]
    while stack and len(out) < MAX_ELEMENTS:
        el, depth = stack.pop()
        role = ax_attr(el, "AXRole")
        if role in ROLE_TYPE:
            f = ax_frame(el)
            if f and f[2] > 1 and f[3] > 1:
                x1, y1 = max(f[0], wx), max(f[1], wy)
                x2, y2 = min(f[0] + f[2], wx + ww), min(f[1] + f[3], wy + wh)
                if x2 - x1 > 1 and y2 - y1 > 1:  # visible inside the window
                    typ, inter = ROLE_TYPE[role]
                    title = ax_attr(el, "AXTitle") or ""
                    value = ax_attr(el, "AXValue")
                    desc = ax_attr(el, "AXDescription") or ""
                    text = title or (value if isinstance(value, str) else "") or ""
                    if typ == "text":
                        text = text or desc
                    out.append(Element(
                        id=len(out), type=typ, interactable=inter,
                        bbox=[(x1 - wx) / ww, (y1 - wy) / wh, (x2 - wx) / ww, (y2 - wy) / wh],
                        text=text.strip() or None,
                        caption=(desc.strip() or None) if typ != "text" and not text.strip() else None,
                        source=f"ax:{role}"))
        if depth < MAX_DEPTH:
            for child in ax_attr(el, "AXChildren") or []:
                stack.append((child, depth + 1))
    return out


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", required=True, help="app name used for the split (e.g. Slack)")
    ap.add_argument("--complexity", required=True, choices=["simple", "medium", "busy"])
    ap.add_argument("--delay", type=float, default=3.0)
    ap.add_argument("--split", default=None, choices=["test", "val", "train", "dev"])
    ap.add_argument("--no-ax", action="store_true", help="skip accessibility labels")
    ap.add_argument("--full-screen", action="store_true", help="capture the whole display instead of the window")
    args = ap.parse_args()

    import mss
    from AppKit import NSScreen
    from PIL import Image

    AS = _ax()
    if not args.no_ax and not AS.AXIsProcessTrusted():
        sys.exit("Accessibility permission missing: System Settings > Privacy & Security > Accessibility, "
                 "enable the app running this script (or pass --no-ax).")

    print(f"Capturing in {args.delay:.0f}s: switch to {args.app} now.")
    time.sleep(args.delay)
    name, pid = frontmost_app()
    scale = float(NSScreen.mainScreen().backingScaleFactor())
    win = None if args.full_screen else focused_window(pid)
    frame = ax_frame(win) if win is not None else None
    with mss.mss() as sct:
        mon = sct.monitors[1]
        region = ({"left": int(frame[0]), "top": int(frame[1]), "width": int(frame[2]), "height": int(frame[3])}
                  if frame else mon)
        shot = sct.grab(region)
    img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    sid = f"{slug(args.app)}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    split = args.split or split_for(args.app)
    (DATA / "screens").mkdir(parents=True, exist_ok=True)
    img_rel = f"screens/{sid}.png"
    img.save(DATA / img_rel)

    label_rel = None
    if not args.no_ax and win is not None:
        if frame is None:
            frame = (mon["left"], mon["top"], mon["width"], mon["height"])
        elements = walk_ax(win, frame)
        label = ParseResult(elements=elements, width=img.width, height=img.height, image=img_rel,
                            meta={"app": args.app, "frontmost_app": name, "scale": scale, "label_source": "ax",
                                  "complexity": args.complexity})
        label_rel = f"labels/ax/{sid}.json"
        label.save(DATA / label_rel)
        print(f"accessibility labels: {len(elements)} elements -> data/{label_rel}")

    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"images": [], "sequences": []}
    manifest["images"].append({"id": sid, "image": img_rel, "label": label_rel, "split": split, "app": args.app,
                               "complexity": args.complexity, "scale": scale,
                               "source": "ax" if label_rel else "unlabeled"})
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"saved data/{img_rel} ({img.width}x{img.height}, frontmost: {name}, split: {split})")


if __name__ == "__main__":
    main()
