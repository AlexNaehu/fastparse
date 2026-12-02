"""Score text readers on the real validation lines (true text from the page DOM), for choosing a reader
without touching the test split.

    python experiments/ocr/eval_real_val.py english_g2 p50_r5 full_v2
    python experiments/ocr/eval_real_val.py weights/ocr/reader/english_g2_full_v2.pth --split val

Each model is ``english_g2`` (EasyOCR's reader, the baseline), a name under weights/ocr/reader/
(english_g2_<name>.pth), a checkpoint path, or an ONNX file (FP32 or INT8, from export_reader_onnx.py /
quantize_reader_onnx.py; run on the ONNX Runtime CPU provider). Every line is read alone at its own padded width, as the
pipeline reads it (greedy CTC, EasyOCR's ignored characters zeroed). Scores against the raw label text:
CER (case-sensitive and case-insensitive) and exact match, overall and by subset:
- box: dom (page layout box + margin) / craft (the baseline finder's box, what the pipeline reads);
- degree: lines containing "°" (english_g2 has no such character);
- small: crops under 16 px high; caps: labels with 3+ letters, all upper case.
Writes results/reader_val/<model>.json (summary + per-line readings).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "ocr"))
from fastparse import paths  # noqa: E402

DATA = paths.DATA / "reader_train"


def subsets(r: dict) -> list[str]:
    s = ["all", f"box={r['box']}"]
    if "°" in r["text"]:
        s.append("degree")
    if r["height_px"] < 16:
        s.append("small")
    letters = [c for c in r["text"] if c.isalpha()]
    if len(letters) >= 3 and all(c.isupper() for c in letters):
        s.append("caps")
    return s


def evaluate(run, recs: list[dict]) -> tuple[dict, list[str]]:
    """``run(x)`` maps a (1, 1, 64, W) float tensor to logits (1, steps, classes)."""
    from PIL import Image
    from rapidfuzz.distance import Levenshtein

    from fastparse.components.ocr.easyocr_lines import batch_tensor, greedy_texts
    from train_reader import _to_reader_crop

    preds = []
    for r in recs:
        a = _to_reader_crop(np.asarray(Image.open(DATA / r["path"]).convert("RGB")))
        w = max(64, math.ceil(a.shape[1] / 64) * 64)
        preds.append(greedy_texts(run(batch_tensor([a], w)))[0])
    acc: dict[str, list[float]] = {}
    for r, p in zip(recs, preds):
        t = r["text"]
        row = [Levenshtein.distance(t, p), Levenshtein.distance(t.lower(), p.lower()), len(t), float(t == p), 1.0]
        for s in subsets(r):
            acc.setdefault(s, [0.0] * 5)
            acc[s] = [a + b for a, b in zip(acc[s], row)]
    summary = {s: {"cer": round(v[0] / max(1, v[2]), 4), "cer_ci": round(v[1] / max(1, v[2]), 4),
                   "exact": round(v[3] / v[4], 4), "lines": int(v[4])} for s, v in acc.items()}
    return summary, preds


def main() -> None:
    import torch

    from train_reader import load_reader

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None, help="first N lines only (smoke tests)")
    ap.add_argument("--out", type=Path, default=paths.ROOT / "results" / "reader_val")
    args = ap.parse_args()
    recs = [json.loads(ln) for ln in open(DATA / "real" / f"{args.split}.jsonl", encoding="utf-8")][:args.limit]
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["all", "box=craft", "box=dom", "degree", "small", "caps"]
    print(f"{len(recs)} {args.split} lines. CER (case-insensitive CER) / exact match")
    print(f"{'model':28s}" + "".join(f"{k:>24s}" for k in keys))
    dev = torch.device(args.device)
    for m in args.models:
        if m.endswith(".onnx"):
            import onnxruntime as ort

            sess = ort.InferenceSession(m, providers=["CPUExecutionProvider"])
            run = lambda x: torch.from_numpy(sess.run(None, {"image": x.numpy()})[0])  # noqa: E731
            path = Path(m)
        else:
            path = None if m == "english_g2" else Path(m) if m.endswith(".pth") else \
                paths.WEIGHTS / "ocr" / "reader" / f"english_g2_{m}.pth"
            model = load_reader(path).eval().to(dev)

            def run(x, model=model):
                with torch.no_grad():
                    return model(x.to(dev), None).cpu()
        summary, preds = evaluate(run, recs)
        name = path.stem.removeprefix("english_g2_") if path else m
        (out_dir / f"{name}.json").write_text(json.dumps(
            {"model": m, "split": args.split, "summary": summary,
             "lines": [{"id": r["id"], "text": r["text"], "pred": p} for r, p in zip(recs, preds)]},
            indent=1, ensure_ascii=False))
        cells = [f"{summary[k]['cer']:.3f} ({summary[k]['cer_ci']:.3f}) / {summary[k]['exact']:.2f}"
                 if k in summary else "-" for k in keys]
        print(f"{name:28s}" + "".join(f"{c:>24s}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
