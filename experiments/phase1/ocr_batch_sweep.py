"""How much does PaddleOCR's recognition batch size cost? (Phase-1 profiling finding)

Upstream OmniParser sets rec_batch_num=1024, so every text crop on a screen goes
into one batch, padded to the width of the widest line. PaddleOCR's own default
is 6. Run once per batch size (fresh process each, so peak memory is per config):

    for b in 6 32 1024; do python experiments/phase1/ocr_batch_sweep.py --rec-batch $b --out results/ocr_sweep_$b.json IMAGES...; done
"""
import argparse
import json
import resource
import sys

import numpy as np
from PIL import Image

from fastparse.components.omniparser_v2 import PaddleFullScreenOCR
from fastparse.timing import StageTimer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--rec-batch", type=int, required=True)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ocr = PaddleFullScreenOCR()
    ocr.engine.text_recognizer.rec_batch_num = args.rec_batch
    warm = np.asarray(Image.open(args.images[0]).convert("RGB"))
    ocr.read(warm, StageTimer())  # warmup
    rows = []
    for path in args.images:
        img = np.asarray(Image.open(path).convert("RGB"))
        times, items = [], None
        for _ in range(args.repeats):
            t = StageTimer()
            items = ocr.read(img, t)
            times.append(t.as_dict())
        rows.append({"image": path, "size": list(img.shape[1::-1]), "n_text": len(items),
                     "texts": [i.text for i in items],
                     "ms": {k: float(np.median([d[k] for d in times])) for k in times[0]}})
        print(f"b={args.rec_batch:5d} {path.split('/')[-1]:22s} n={len(items):3d} "
              f"det={rows[-1]['ms']['ocr.det']:8.0f} rec={rows[-1]['ms']['ocr.rec']:8.0f} ms", flush=True)
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
    json.dump({"rec_batch": args.rec_batch, "peak_rss_gb": round(peak_gb, 2), "rows": rows}, open(args.out, "w"), indent=1)
    print(f"peak RSS {peak_gb:.2f} GB")


if __name__ == "__main__":
    main()
