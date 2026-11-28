"""Does upstream's CPU-only 64->768 upsampling change Florence-2's captions?

Upstream OmniParser passes do_resize=False on GPU (64x64 crops) but lets the
processor upsample crops to 768x768 on CPU. This captions the same icon boxes
both ways and reports agreement and time per icon, to decide which behavior
the CPU baseline should use.

    python experiments/phase1/compare_caption_resize.py third_party/OmniParser/imgs/excel.png --n 24
"""
import argparse
import json
import time

import numpy as np
from PIL import Image

from fastparse.components.omniparser_v2 import Florence2Captioner, YoloDetector
from fastparse.timing import StageTimer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--n", type=int, default=24, help="icons per image")
    ap.add_argument("--batch", type=int, default=8, help="small batches keep the 768px run out of swap")
    args = ap.parse_args()

    det = YoloDetector()
    cap = Florence2Captioner(batch_size=args.batch, resize_crops=False)
    rows, agree, total, t = [], 0, 0, {True: 0.0, False: 0.0}
    for path in args.images:
        img = np.asarray(Image.open(path).convert("RGB"))
        boxes = det.detect(img, StageTimer()).boxes[: args.n]
        out = {}
        for resize in (False, True):
            cap.resize_crops = resize
            t0 = time.perf_counter()
            out[resize] = cap.caption(img, boxes, StageTimer())
            t[resize] += time.perf_counter() - t0
        for a, b in zip(out[False], out[True]):
            rows.append({"image": path, "64px": a, "768px": b})
            agree += a.lower() == b.lower()
            total += 1
    for r in rows:
        print(f"{r['64px']:<30} | {r['768px']}")
    print(json.dumps({"icons": total, "exact_agreement": round(agree / max(total, 1), 3),
                      "ms_per_icon_64px": round(1e3 * t[False] / max(total, 1), 1),
                      "ms_per_icon_768px": round(1e3 * t[True] / max(total, 1), 1)}, indent=1))


if __name__ == "__main__":
    main()
