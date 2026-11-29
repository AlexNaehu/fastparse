"""Record an interaction sequence (frames + input events) for testing incremental parsing.

    python tools/record_sequence.py --app Slack --kind typing --seconds 45 --fps 5

Records the focused window (chosen after --delay) at --fps until --seconds pass
or you press Ctrl-C. Saves to data/sequences/<id>/:
  frames/000000.png ...   one PNG per frame (Retina pixels)
  frames.jsonl            {"i", "t"} capture time of each frame, seconds from start
  events.jsonl            {"t", "type": "key"|"click"|"scroll", ...} input events
  meta.json               app, kind, fps, window frame, scale
and adds the sequence to data/manifest.json.

Privacy: key events record only *that* a key was pressed, never which key, so
typing a password while recording does not leak it. Clicks and scrolls record
position and direction. No labels are needed: incremental parsing is checked
against a fresh full parse of each frame.

Kinds to cover (see docs/SPEC.md): typing, scrolling, menus, dialogs, mixed.
Needs Screen Recording, Accessibility and Input Monitoring permissions for the
app running this script.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from capture import ax_frame, focused_window, frontmost_app, slug, split_for  # noqa: E402

DATA = ROOT / "data"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", required=True)
    ap.add_argument("--kind", required=True, choices=["typing", "scrolling", "menus", "dialogs", "mixed"])
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--delay", type=float, default=3)
    ap.add_argument("--split", default=None, choices=["test", "val", "train", "dev"])
    args = ap.parse_args()

    import mss
    from AppKit import NSScreen
    from PIL import Image
    from pynput import keyboard, mouse

    print(f"Recording starts in {args.delay:.0f}s: switch to {args.app}. Ctrl-C to stop early.")
    time.sleep(args.delay)
    name, pid = frontmost_app()
    win = focused_window(pid)
    frame = ax_frame(win) if win is not None else None
    scale = float(NSScreen.mainScreen().backingScaleFactor())

    sid = f"{slug(args.app)}_{args.kind}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    out = DATA / "sequences" / sid
    (out / "frames").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    events, ev_lock = [], threading.Lock()

    def log(e: dict) -> None:
        e["t"] = round(time.perf_counter() - t0, 4)
        with ev_lock:
            events.append(e)

    kb = keyboard.Listener(on_press=lambda k: log({"type": "key"}))
    ms = mouse.Listener(
        on_click=lambda x, y, b, pressed: pressed and log({"type": "click", "x": x, "y": y, "button": b.name}),
        on_scroll=lambda x, y, dx, dy: log({"type": "scroll", "x": x, "y": y, "dx": dx, "dy": dy}))
    kb.start()
    ms.start()

    # PNG encoding is slower than capture on Retina screens, so a writer thread does it.
    q: queue.Queue = queue.Queue()

    def writer() -> None:
        while (item := q.get()) is not None:
            i, shot = item
            Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX").save(out / "frames" / f"{i:06d}.png",
                                                                             compress_level=1)

    n_writers = 3  # zlib releases the GIL, so threads encode in parallel
    writers = [threading.Thread(target=writer, daemon=True) for _ in range(n_writers)]
    for th in writers:
        th.start()
    frames = []
    try:
        with mss.mss() as sct:
            region = ({"left": int(frame[0]), "top": int(frame[1]), "width": int(frame[2]), "height": int(frame[3])}
                      if frame else sct.monitors[1])
            i, period = 0, 1.0 / args.fps
            while time.perf_counter() - t0 < args.seconds:
                t = time.perf_counter() - t0
                q.put((i, sct.grab(region)))
                frames.append({"i": i, "t": round(t, 4)})
                i += 1
                time.sleep(max(0.0, (i * period) - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        kb.stop()
        ms.stop()
        for _ in writers:
            q.put(None)
        print(f"finishing {q.qsize()} frame writes...")
        for th in writers:
            th.join()

    with open(out / "frames.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in frames)
    with open(out / "events.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in sorted(events, key=lambda e: e["t"]))
    meta = {"id": sid, "app": args.app, "frontmost_app": name, "kind": args.kind, "fps": args.fps,
            "n_frames": len(frames), "window_frame_points": frame, "scale": scale,
            "note": "key events record that a key was pressed, never which key"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"images": [], "sequences": []}
    manifest.setdefault("sequences", []).append({"id": sid, "dir": f"sequences/{sid}",
                                                 "split": args.split or split_for(args.app), "app": args.app,
                                                 "kind": args.kind, "n_frames": len(frames), "fps": args.fps})
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"saved {len(frames)} frames and {len(events)} events to data/sequences/{sid}")


if __name__ == "__main__":
    main()
