"""Check that fastparse's timed baseline matches upstream OmniParser exactly.

Compares, per image, the merged element list (boxes, types, OCR text, order)
from upstream util.utils.get_som_labeled_img against fastparse's Pipeline, with
captioning off in both. Then checks captions on a few icon boxes against
upstream get_parsed_content_icon.

    python experiments/phase1/check_baseline_equivalence.py --config server third_party/OmniParser/imgs/{excel,word}.png

--config server: util/omniparser.py (EasyOCR, merge IoU 0.7) = fastparse "omniparser_v2"
--config gradio: gradio_demo.py defaults (PaddleOCR, merge IoU 0.1) = fastparse "omniparser_v2_gradio"
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

from fastparse import paths
from fastparse.components.omniparser_v2 import (EasyOCRFullScreen, Florence2Captioner, PaddleFullScreenOCR,
                                                YoloDetector)
from fastparse.pipeline import Pipeline
from fastparse.timing import StageTimer

CONFIGS = {
    "server": dict(ocr_kw=dict(easyocr_args={"text_threshold": 0.8}, use_paddleocr=False), merge_iou=0.7),
    "gradio": dict(ocr_kw=dict(easyocr_args={"paragraph": False, "text_threshold": 0.9}, use_paddleocr=True),
                   merge_iou=0.1),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--config", choices=CONFIGS, default="server")
    ap.add_argument("--caption-boxes", type=int, default=6)
    args = ap.parse_args()
    cfg = CONFIGS[args.config]

    # Upstream uses repo-relative imports and builds its OCR engines at import time.
    sys.path.insert(0, str(paths.OMNIPARSER_REPO))
    cwd = os.getcwd()
    os.chdir(paths.OMNIPARSER_REPO)
    from util import utils as up  # noqa: E402

    os.chdir(cwd)
    det = YoloDetector()
    if args.config == "server":
        ocr = EasyOCRFullScreen()
        up.reader = ocr.reader  # upstream builds Reader(gpu=True), i.e. MPS on a Mac; compare on CPU
    else:
        ocr = PaddleFullScreenOCR()
        up.paddle_ocr = ocr.engine  # one Paddle engine per process (two can crash Paddle on macOS)
    ours = Pipeline(f"omniparser_v2[{args.config}]", det, ocr, captioner=None, merge_iou=cfg["merge_iou"])
    ok = True
    for path in args.images:
        img = Image.open(path).convert("RGB")
        (text, ocr_bbox), _ = up.check_ocr_box(img, display_img=False, output_bb_format="xyxy", **cfg["ocr_kw"])
        _, _, upstream = up.get_som_labeled_img(img, det.model, BOX_TRESHOLD=0.05, output_coord_in_ratio=True,
                                                ocr_bbox=ocr_bbox, ocr_text=text, use_local_semantics=False,
                                                iou_threshold=cfg["merge_iou"])
        mine = ours.parse(img).elements
        same_len = len(upstream) == len(mine)
        max_dev = max((np.abs(np.array(u["bbox"]) - np.array(m.bbox)).max() for u, m in zip(upstream, mine)),
                      default=0.0)
        text_match = all((u["content"] or "").strip() == (m.text or "").strip() for u, m in zip(upstream, mine))
        type_match = all(u["type"] == m.type for u, m in zip(upstream, mine))
        print(f"{path}: upstream={len(upstream)} ours={len(mine)} max_bbox_dev={max_dev:.2e} "
              f"types={'ok' if type_match else 'DIFF'} text={'ok' if text_match else 'DIFF'}", flush=True)
        ok &= same_len and max_dev < 1e-6 and text_match and type_match

        # Captions: upstream's function vs ours on the same boxes (upstream CPU behavior = 768px).
        # Checked on the first image only; it loads a second Florence-2 copy.
        boxes = np.array([u["bbox"] for u in upstream if u["content"] is None][: args.caption_boxes], np.float32)
        if len(boxes) and path == args.images[0]:
            cm = up.get_caption_model_processor("florence2", str(paths.WEIGHTS / "icon_caption_florence"), "cpu")
            up_caps = up.get_parsed_content_icon(boxes, 0, np.asarray(img), cm, batch_size=8)
            del cm
            our_caps = Florence2Captioner(resize_crops=None).caption(np.asarray(img), boxes, StageTimer())
            cap_ok = up_caps == our_caps
            print(f"  captions on {len(boxes)} boxes: {'ok' if cap_ok else 'DIFF'}", flush=True)
            if not cap_ok:
                for a, b in zip(up_caps, our_caps):
                    print(f"    {a!r} vs {b!r}")
            ok &= cap_ok
    print("EQUIVALENT" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
