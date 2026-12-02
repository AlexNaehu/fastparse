"""INT8 variants of the exported english_g2 reader with ONNX Runtime quantization.

    python experiments/ocr/export_reader_onnx.py           # first: weights/ocr/reader/english_g2_fp32.onnx
    python experiments/ocr/quantize_reader_onnx.py         # -> weights/ocr/reader/english_g2_{dyn,conv,both}_int8.onnx

Variants:
- dyn:  dynamic INT8 on LSTM / MatMul / Gemm (weights INT8, activations quantized on the fly)
- conv: static QDQ INT8 on Conv (per-channel weights), calibrated on real line crops
- both: conv static + LSTM/MatMul dynamic

Calibration uses line crops from the dev split (cached CRAFT boxes) and, with --calib-split, any other
non-test split. Never the test split.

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
    """Every line of a split as the reader's input tensor (1, 1, 64, W), via EasyOCR's own preprocessing."""
    from PIL import Image
    from easyocr.recognition import AlignCollate
    from easyocr.utils import get_image_list, reformat_input

    from fastparse.components.ocr_parts import is_axis_aligned
    from fastparse.eval.data import load_samples
    from fastparse.eval.ocr_bench import cached_boxes

    if split == "test":
        sys.exit("calibration must not use the test split")
    samples = load_samples(split, labeled_only=False)[:limit]
    boxes = cached_boxes("craft", samples, "cpu")
    out = []
    for s in samples:
        _, grey = reformat_input(np.asarray(s.load_image()))
        for q in boxes[s.id]:
            hl, fl = ([[int(q[0][0]), int(q[1][0]), int(q[0][1]), int(q[2][1])]], []) if is_axis_aligned(q) else ([], [q])
            for _, crop in get_image_list(hl, fl, grey, model_height=64)[0]:
                w = get_image_list(hl, fl, grey, model_height=64)[1]
                t = AlignCollate(imgH=64, imgW=int(w), keep_ratio_with_pad=True)([Image.fromarray(crop, "L")])
                out.append(t.numpy())
    return out


def greedy(logits: np.ndarray) -> list[tuple]:
    """Greedy CTC paths (collapsed, blanks removed) per batch item, as index tuples."""
    res = []
    for row in logits.argmax(-1):
        path, prev = [], -1
        for k in row:
            if k != prev and k != 0:
                path.append(int(k))
            prev = k
        res.append(tuple(path))
    return res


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
    pre = OUT / f"{base}_fp32_pre.onnx"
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
        path = OUT / f"{base}_{v}_int8.onnx"
        if v == "dyn":
            quantize_dynamic(str(pre), str(path), op_types_to_quantize=["LSTM", "MatMul", "Gemm"],
                             weight_type=QuantType.QInt8)
        elif v in ("conv", "both"):
            tmp = path if v == "conv" else OUT / f"{base}_conv_tmp.onnx"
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
        ref = [greedy(fp.run(None, {"image": x})[0])[0] for x in held]
        tmp = OUT / "english_g2_sens_tmp.onnx"
        for i, name in enumerate([None] + convs):
            quantize_static(str(pre), str(tmp), Reader(), quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv"],
                            per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                            calibrate_method=method, nodes_to_exclude=[name] if name else [])
            s = ort.InferenceSession(str(tmp), so, providers=["CPUExecutionProvider"])
            same = np.mean([greedy(s.run(None, {"image": x})[0])[0] == r for x, r in zip(held, ref)])
            print(f"  {'all convs INT8' if name is None else f'conv {i - 1} kept FP32 ({name})':60s} same text {same:.1%}")
        tmp.unlink()
        return

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = {k: ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"]) for k, p in made.items()}
    ref = [greedy(sess["fp32"].run(None, {"image": x})[0])[0] for x in held]

    def bench(s, W, B, n=5):
        x = np.random.randn(B, 1, 64, W).astype(np.float32)
        s.run(None, {"image": x})
        t = time.perf_counter()
        for _ in range(n):
            s.run(None, {"image": x})
        return 1000 * (time.perf_counter() - t) / n / B

    print(f"\n{'variant':8s} {'MB':>6s} {'same text':>10s} {'ms/line W256 B1':>16s} {'W256 B8':>8s} {'W512 B1':>8s}")
    for k, s in sess.items():
        same = np.mean([greedy(s.run(None, {"image": x})[0])[0] == r for x, r in zip(held, ref)])
        print(f"{k:8s} {made[k].stat().st_size / 1e6:6.1f} {same:10.1%} {bench(s, 256, 1):16.2f} "
              f"{bench(s, 256, 8):8.2f} {bench(s, 512, 1):8.2f}")


if __name__ == "__main__":
    main()
