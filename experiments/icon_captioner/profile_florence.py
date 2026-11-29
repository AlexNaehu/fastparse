"""Where does the time go inside Florence-2 captioning on CPU?

Hooks the vision tower, text encoder, decoder layers and output layer of the
baseline captioner and splits `caption.generate` time between them for one
batch of dev-screen icon boxes.

    python experiments/icon_captioner/profile_florence.py --icons 128 --repeats 3
"""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from fastparse.components.omniparser_v2 import Florence2Captioner, YoloDetector
from fastparse.eval.data import load_samples
from fastparse.timing import StageTimer


def pick_boxes(n: int):
    """First dev screen with >= n boxes, else the busiest screen's first n."""
    det, best = YoloDetector(device="cpu"), None
    for s in load_samples("dev"):
        img = np.asarray(s.load_image())
        boxes = det.detect(img, StageTimer()).boxes
        if best is None or len(boxes) > len(best[1]):
            best = (img, boxes)
        if len(boxes) >= n:
            break
    return best[0], best[1][:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--icons", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/icon_captioner/florence_profile_cpu.json")
    args = ap.parse_args()

    image, boxes = pick_boxes(args.icons)
    cap = Florence2Captioner(device="cpu", resize_crops=False)
    lm = cap.model.language_model
    parts = {"vision_tower": [], "text_encoder": [lm.model.encoder],
             "decoder_layers": list(lm.model.decoder.layers), "output_layer": [lm.lm_head]}
    acc = dict.fromkeys(parts, 0.0)
    steps, starts = [0], {}
    for key, mods in parts.items():
        for m in mods:
            m.register_forward_pre_hook(lambda mod, a, k=key: starts.__setitem__(id(mod), time.perf_counter()))
            m.register_forward_hook(lambda mod, a, o, k=key: acc.__setitem__(
                k, acc[k] + (time.perf_counter() - starts[id(mod)]) * 1e3))
    # Florence-2 calls vision_tower.forward_features_unpool, never vision_tower.forward, so time that.
    tower, unpool = cap.model.vision_tower, cap.model.vision_tower.forward_features_unpool

    def timed_unpool(*a, **kw):
        t0 = time.perf_counter()
        out = unpool(*a, **kw)
        acc["vision_tower"] += (time.perf_counter() - t0) * 1e3
        return out

    tower.forward_features_unpool = timed_unpool
    lm.model.decoder.layers[0].register_forward_hook(lambda *a: steps.__setitem__(0, steps[0] + 1))

    cap.caption(image, boxes, StageTimer())  # warm-up
    runs = []
    for _ in range(args.repeats):
        for k in acc:
            acc[k] = 0.0
        steps[0], timer = 0, StageTimer()
        cap.caption(image, boxes, timer)
        runs.append({"total": timer.ms["caption.generate"], **acc, "steps": steps[0]})
    r = sorted(runs, key=lambda x: x["total"])[len(runs) // 2]  # median repeat

    rows = {k: r[k] for k in parts}
    rows["other_generate_overhead"] = r["total"] - sum(rows.values())
    out = {"generate_total_ms": r["total"],
           **{k: {"ms": v, "share": v / r["total"]} for k, v in rows.items()},
           "decode_steps": r["steps"], "icons": len(boxes), "batch_size": cap.batch_size,
           "repeat_generate_ms": [x["total"] for x in runs], "torch": torch.__version__,
           "torch_threads": torch.get_num_threads(), "platform": platform.platform()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"{'part':<26}{'ms':>10}{'share':>8}")
    for k, v in rows.items():
        print(f"{k:<26}{v:>10.1f}{v / r['total']:>8.1%}")
    print(f"{'generate total':<26}{r['total']:>10.1f}\nsteps={r['steps']} icons={len(boxes)} threads={torch.get_num_threads()}")


if __name__ == "__main__":
    main()
