"""Fill in each manifest screenshot's complexity bucket, where it is missing.

    python scripts/set_complexity.py [--device mps]

Buckets are fixed once per screenshot from the element count of the baseline without captioning
(OCR + detector + merge, CPU by default), so every pipeline is grouped the same way:
simple < 60 elements <= medium < 150 <= busy. See docs/SPEC.md, section 6.
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastparse import paths  # noqa: E402
from fastparse.components.omniparser_v2 import EasyOCRFullScreen, YoloDetector  # noqa: E402
from fastparse.pipeline import Pipeline  # noqa: E402


def bucket(n: int) -> str:
    return "simple" if n < 60 else "medium" if n < 150 else "busy"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda: counts can differ by an element or two")
    args = ap.parse_args()
    manifest_path = paths.DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    todo = [e for e in manifest["images"] if "n_elements_baseline" not in e]
    pipe = Pipeline("count", YoloDetector(device=args.device), EasyOCRFullScreen(device=args.device), captioner=None,
                    merge_iou=0.7, device=args.device)
    for i, e in enumerate(todo):
        n = len(pipe.parse(Image.open(paths.DATA / e["image"]).convert("RGB")).elements)
        e["n_elements_baseline"], e["complexity"] = n, bucket(n)
        manifest_path.write_text(json.dumps(manifest, indent=1))  # after each, so an interrupted run keeps its work
        print(f"[{i + 1}/{len(todo)}] {e['id']:40s} elements={n:4d} -> {e['complexity']}", flush=True)


if __name__ == "__main__":
    main()
