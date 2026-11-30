"""Check that SplitOCR(craft, easyocr) gives exactly the baseline EasyOCRFullScreen output.

    python experiments/ocr/check_split_equivalence.py --split dev --limit 4

Also checks that reading cached (JSON round-tripped) boxes gives the same text as reading live boxes.
"""
import argparse
import json

import numpy as np

from fastparse.components.ocr_parts import SplitOCR, build_finder, build_reader
from fastparse.components.omniparser_v2 import EasyOCRFullScreen
from fastparse.eval.data import load_samples
from fastparse.eval.ocr_bench import _jsonable
from fastparse.timing import StageTimer

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--limit", type=int, default=4)
args = ap.parse_args()

base = EasyOCRFullScreen()
split = SplitOCR(build_finder("craft"), build_reader("easyocr"))
ok = True
for s in load_samples(args.split)[: args.limit]:
    img = np.asarray(s.load_image())
    a, b = base.read(img, StageTimer()), split.read(img, StageTimer())
    quads = split.finder.find(img)
    c = split.reader.read(img, json.loads(json.dumps(quads, default=_jsonable)))
    same = [(x.bbox, x.text, x.score) for x in a] == [(y.bbox, y.text, y.score) for y in b]
    same_cached = [(x.bbox, x.text, x.score) for x in b] == [(y.bbox, y.text, y.score) for y in c]
    ok &= same and same_cached
    print(f"{s.id:28s} {len(a):4d} items  identical={same}  cached_identical={same_cached}")
print("PASS" if ok else "FAIL")
