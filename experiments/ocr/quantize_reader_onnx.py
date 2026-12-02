"""INT8 variants of the exported english_g2 reader with ONNX Runtime quantization.

    python experiments/ocr/export_reader_onnx.py           # first: weights/ocr/reader/english_g2_fp32.onnx
    python experiments/ocr/quantize_reader_onnx.py         # -> weights/ocr/reader/english_g2_{dyn,conv,both}_int8.onnx

Variants:
- dyn:  dynamic INT8 on LSTM / MatMul / Gemm (weights INT8, activations quantized on the fly)
- conv: static QDQ INT8 on Conv (per-channel weights), calibrated on real line crops
- both: conv static + LSTM/MatMul dynamic

Calibration uses line crops from the dev split (cached CRAFT boxes) and, with --calib-split, any other
non-test split, or ``real``: the real web training lines in data/reader_train/real/train.jsonl (no
screenshots needed, e.g. on Colab). Never the test split. INT8 files are written next to the FP32 file.

Each variant is checked on held-out dev lines: share of lines whose greedy CTC text matches FP32, and
model ms per line at batch 1 and 8.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastparse import paths  # noqa: E402

OUT = paths.WEIGHTS / "ocr" / "reader"


def line_tensors(split: str, limit: int | None = None) -> list[np.ndarray]:
    """Every line of a split as the reader's input tensor (1, 1, 64, W), prepared as the readers do."""
    from fastparse.components.ocr import easyocr_lines as L
    from fastparse.eval.data import load_samples
    from fastparse.eval.ocr_bench import cached_boxes

    if split == "test":
        sys.exit("calibration must not use the test split")
    if split == "real":
        import json

        from PIL import Image

        sys.path.insert(0, str(ROOT / "experiments" / "ocr"))
        from train_reader import _to_reader_crop

        data = paths.DATA / "reader_train"
        recs = [json.loads(ln) for ln in open(data / "real" / "train.jsonl", encoding="utf-8")]
        random.Random(1).shuffle(recs)
        out = []
        for r in recs[:limit or 2000]:
            a = _to_reader_crop(np.asarray(Image.open(data / r["path"]).convert("RGB")))
            out.append(L.batch_tensor([a], max(64, -(-a.shape[1] // 64) * 64)).numpy())
        return out
    samples = load_samples(split, labeled_only=False)[:limit]
    boxes = cached_boxes("craft", samples, "cpu")
    return [L.batch_tensor([crop], width).numpy()
            for s in samples for _, crop, width in L.line_crops(np.asarray(s.load_image()), boxes[s.id])]


def text_of(logits: np.ndarray) -> str:
    """Greedy CTC text of a single-line logits array, decoded as the readers decode it."""
    from fastparse.components.ocr.easyocr_lines import greedy_texts

    return greedy_texts(logits)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp32", type=Path, default=OUT / "english_g2_fp32.onnx",
                    help="FP32 export; english_g2_<name>_fp32.onnx gives english_g2_<name>_<variant>_int8.onnx")
    ap.add_argument("--calib-split", default="dev")
    ap.add_argument("--calib-lines", type=int, default=300)
    ap.add_argument("--method", default="minmax", choices=["minmax", "entropy", "percentile"])
    ap.add_argument("--variants", default="dyn,conv,both")
    ap.add_argument("--exclude", default="", help="Conv layers kept FP32, by index in the network (e.g. 0,6)")
    ap.add_argument("--sensitivity", action="store_true",
                    help="quantize the convs with one layer at a time kept FP32, and report text agreement")
    args = ap.parse_args()

    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_dynamic, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    lines = line_tensors(args.calib_split)
    random.Random(0).shuffle(lines)
    held, calib = lines[:200], lines[200:200 + args.calib_lines]
    print(f"{len(lines)} {args.calib_split} lines: {len(calib)} for calibration, {len(held)} held out")

    base = args.fp32.name.removesuffix("_fp32.onnx")  # english_g2 or english_g2_<name>
    out_dir = args.fp32.parent
    pre = out_dir / f"{base}_fp32_pre.onnx"
    quant_pre_process(str(args.fp32), str(pre), skip_symbolic_shape=False)

    def fixed(x: np.ndarray, w: int = 256) -> np.ndarray:
        """Histogram calibrators stack activations, so give every line one width: pad like EasyOCR's
        NormalizePAD (repeat the last column) or keep the first w columns."""
        if x.shape[-1] >= w:
            return np.ascontiguousarray(x[..., :w])
        return np.concatenate([x, np.repeat(x[..., -1:], w - x.shape[-1], axis=-1)], axis=-1)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib if args.method == "minmax" else [fixed(x) for x in calib])

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"image": x}

    import onnx
    convs = [n.name for n in onnx.load(str(pre)).graph.node if n.op_type == "Conv"]
    excl = [convs[int(i)] for i in args.exclude.split(",") if i != ""]
    if excl:
        print("kept FP32:", ", ".join(excl))

    method = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
              "percentile": CalibrationMethod.Percentile}[args.method]
    made = {"fp32": args.fp32}
    for v in args.variants.split(","):
        path = out_dir / f"{base}_{v}_int8.onnx"
        if v == "dyn":
            quantize_dynamic(str(pre), str(path), op_types_to_quantize=["LSTM", "MatMul", "Gemm"],
                             weight_type=QuantType.QInt8)
        elif v in ("conv", "both"):
            tmp = path if v == "conv" else out_dir / f"{base}_conv_tmp.onnx"
            quantize_static(str(pre), str(tmp), Reader(), quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv"],
                            per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                            calibrate_method=method, nodes_to_exclude=excl)
            if v == "both":
                quantize_dynamic(str(tmp), str(path), op_types_to_quantize=["LSTM", "MatMul", "Gemm"],
                                 weight_type=QuantType.QInt8)
                tmp.unlink()
        made[v] = path

    if args.sensitivity:
        so = ort.SessionOptions()
        fp = ort.InferenceSession(str(args.fp32), so, providers=["CPUExecutionProvider"])
        ref = [text_of(fp.run(None, {"image": x})[0]) for x in held]
        tmp = out_dir / "english_g2_sens_tmp.onnx"
        for i, name in enumerate([None] + convs):
            quantize_static(str(pre), str(tmp), Reader(), quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv"],
                            per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                            calibrate_method=method, nodes_to_exclude=[name] if name else [])
            s = ort.InferenceSession(str(tmp), so, providers=["CPUExecutionProvider"])
            same = np.mean([text_of(s.run(None, {"image": x})[0]) == r for x, r in zip(held, ref)])
            print(f"  {'all convs INT8' if name is None else f'conv {i - 1} kept FP32 ({name})':60s} same text {same:.1%}")
        tmp.unlink()
        return

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = {k: ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"]) for k, p in made.items()}
    ref = [text_of(sess["fp32"].run(None, {"image": x})[0]) for x in held]

    def bench(s, W, B, n=5):
        x = np.random.randn(B, 1, 64, W).astype(np.float32)
        s.run(None, {"image": x})
        t = time.perf_counter()
        for _ in range(n):
            s.run(None, {"image": x})
        return 1000 * (time.perf_counter() - t) / n / B

    print(f"\n{'variant':8s} {'MB':>6s} {'same text':>10s} {'ms/line W256 B1':>16s} {'W256 B8':>8s} {'W512 B1':>8s}")
    for k, s in sess.items():
        same = np.mean([text_of(s.run(None, {"image": x})[0]) == r for x, r in zip(held, ref)])
        print(f"{k:8s} {made[k].stat().st_size / 1e6:6.1f} {same:10.1%} {bench(s, 256, 1):16.2f} "
              f"{bench(s, 256, 8):8.2f} {bench(s, 512, 1):8.2f}")


if __name__ == "__main__":
    main()
