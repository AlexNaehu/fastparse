"""Export the trained icon classifier to ONNX (FP32 and static INT8) and check what quantization cost.

export() writes model_fp32.onnx (opset 17, dynamic batch, crops -> logits) and model_int8.onnx (ONNX Runtime
static QDQ quantization, S8S8, per-channel). main() exports <run>/model.pt calibrated on 1,024 train crops and
writes <run>/quant_check.json: val top-1 and FP32/INT8 agreement, op counts, file sizes, CPU latency.

    python -I experiments/icon_captioner/export_classifier.py --run weights/icon_captioner/classifier \
        --icons data/icons --labels data/icon_labels
"""
import argparse
import importlib.util
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

spec = importlib.util.spec_from_file_location("train_classifier", Path(__file__).with_name("train_classifier.py"))
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def export(model: torch.nn.Module, calib: np.ndarray, out_dir: Path) -> None:
    """calib: float32 (K, 3, 64, 64) in [0, 255]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32, int8 = out_dir / "model_fp32.onnx", out_dir / "model_int8.onnx"
    torch.onnx.export(model.eval().cpu(), torch.zeros(1, 3, 64, 64), str(fp32), opset_version=17, dynamo=False,
                      input_names=["crops"], output_names=["logits"], dynamic_axes={"crops": {0: "N"}, "logits": {0: "N"}})
    batches = iter([{"crops": calib[i:i + 64]} for i in range(0, len(calib), 64)])
    with tempfile.TemporaryDirectory() as tmp:
        quant_pre_process(str(fp32), str(Path(tmp) / "pre.onnx"))
        quantize_static(str(Path(tmp) / "pre.onnx"), str(int8), SimpleNamespace(get_next=lambda: next(batches, None)),
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        per_channel=True)


def median_ms(fn, runs: int = 20, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(times))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--icons", type=Path, default=Path("data/icons"))
    ap.add_argument("--labels", type=Path, default=Path("data/icon_labels"))
    args = ap.parse_args()

    ckpt = torch.load(args.run / "model.pt", map_location="cpu")
    model = train.Net(ckpt["arch"], len(ckpt["labels"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    crops, y, split, _ = train.load_data(args.icons, args.labels)
    calib = np.random.default_rng(0).choice(np.flatnonzero(split == "train"), 1024, replace=False)
    export(model, crops[np.sort(calib)].transpose(0, 3, 1, 2).astype(np.float32), args.run)

    val = np.ascontiguousarray(crops[split == "val"].transpose(0, 3, 1, 2), dtype=np.float32)
    y_val = y[split == "val"]
    threads = torch.get_num_threads()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sessions = {p: ort.InferenceSession(str(args.run / f"model_{p}.onnx"), opts, providers=["CPUExecutionProvider"]) for p in ("fp32", "int8")}
    preds = {p: np.concatenate([s.run(["logits"], {"crops": val[i:i + 256]})[0].argmax(1) for i in range(0, len(val), 256)])
             for p, s in sessions.items()}
    ops = [n.op_type for n in onnx.load(args.run / "model_int8.onnx").graph.node]
    batch = val[:128]
    with torch.no_grad():
        latency = {"torch_fp32": median_ms(lambda: model(torch.from_numpy(batch))),
                   **{f"ort_{p}": median_ms(lambda s=s: s.run(["logits"], {"crops": batch})) for p, s in sessions.items()}}
    check = {"val_top1_fp32": float((preds["fp32"] == y_val).mean()), "val_top1_int8": float((preds["int8"] == y_val).mean()),
             "argmax_agreement": float((preds["fp32"] == preds["int8"]).mean()),
             "int8_op_counts": {op: ops.count(op) for op in ("QuantizeLinear", "DequantizeLinear", "QLinearConv", "Conv")},
             "size_mb": {p: (args.run / f"model_{p}.onnx").stat().st_size / 1e6 for p in ("fp32", "int8")},
             "latency_ms_batch128": latency, "threads": {"torch": threads, "ort": threads}}
    (args.run / "quant_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
