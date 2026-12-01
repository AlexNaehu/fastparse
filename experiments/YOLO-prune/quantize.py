"""Phase I: INT8 post-training quantization with ONNX Runtime (PLAN.md §8.2).

    .venv/bin/python experiments/YOLO-prune/quantize.py all            # every stage, every model (resumable)
    .venv/bin/python experiments/YOLO-prune/quantize.py export|quantize|kernels|evaluate [--models a,b]

Models: the unpruned baseline and the three fine-tuned 50% models (epoch 10, pre-committed).
  export    PyTorch -> ONNX FP32 with dynamic batch/height/width (a 16:9 screen runs at 1280x736, as in PyTorch),
            BatchNorm folded by Ultralytics; checked against PyTorch on CPU on a 16:10 and a 16:9 screen.
  quantize  ONNX Runtime static quantization: QDQ format, per-channel INT8 weights, INT8 activations calibrated
            (MinMax) on calib_ptq (512 train images, never held-out/test). Only Conv nodes are quantized; the Detect
            head's final output convs (box and class) and the DFL conv stay FP32.
  kernels   ORT-optimized graph of the INT8 model: counts integer conv kernels (QLinearConv) vs float Conv left.
  evaluate  fidelity (all 555 held-out, CPU) and CPU detector latency (50-image timing set) for PyTorch FP32,
            ONNX FP32 and ONNX INT8, all through YoloDetector (Ultralytics loads the ONNX files directly).
Files: weights/yolo_prune/onnx/<model>/{model.pt, fp32.onnx, fp32_prep.onnx, int8.onnx};
results: results/yolo_prune/phaseI_ptq.json (+ fidelity_/timing_ files per variant).
"""
from __future__ import annotations

import argparse
import functools
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import BASELINE_WEIGHTS, RESULTS, load_list, load_rgb  # noqa: E402

ONNX_DIR = Path(__file__).resolve().parents[2] / "weights" / "yolo_prune" / "onnx"
MODELS = {
    "baseline": BASELINE_WEIGHTS,
    "flap_50_comp_ft": "weights/yolo_prune/flap_50_comp_ft/epoch10/model.pt",
    "wanda_sp_50_ft": "weights/yolo_prune/wanda_sp_50_ft/epoch10/model.pt",
    "magnitude_50_ft": "weights/yolo_prune/magnitude_50_ft/epoch10/model.pt",
    # Landon's distilled YOLO11-s student (experiments/distill/), quantized with the same recipe for a like-for-like
    # comparison; not in the default --models list
    "distill_yolo11s": "weights/distill/yolo11s_1280_kd_v1/best.pt",
}
DEFAULT_MODELS = ["baseline", "flap_50_comp_ft", "wanda_sp_50_ft", "magnitude_50_ft"]
IMGSZ = 1280
OUT = RESULTS / "phaseI_ptq.json"


def head_output_nodes(model) -> list[str]:
    """Detect head's final convs (cv2.i.2 box logits, cv3.i.2 class logits) and the DFL conv: kept in FP32."""
    return [n.name for n in model.graph.node if n.op_type == "Conv" and (
        any(f"/cv{k}.{i}/cv{k}.{i}.2/" in n.name for k in (2, 3) for i in range(3)) or "/dfl/" in n.name)]


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """Exactly Ultralytics' predict preprocessing for a single image: rectangular letterbox (long side 1280,
    padded to a multiple of 32 with grey 114), [0, 1] float, NCHW."""
    from ultralytics.data.augment import LetterBox

    im = LetterBox((IMGSZ, IMGSZ), auto=True, stride=32)(image=rgb)
    return np.ascontiguousarray(im.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


# --------------------------------------------------------------------------- stages

def export(name: str, src) -> Path:
    import torch
    from ultralytics import YOLO

    d = ONNX_DIR / name
    out = d / "fp32.onnx"
    if out.exists():
        return out
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, d / "model.pt")  # Ultralytics writes the .onnx next to the .pt
    # torch >= 2.9 defaults to the dynamo exporter (needs onnxscript); Ultralytics 8.3.70 expects the classic one
    orig = torch.onnx.export
    torch.onnx.export = functools.partial(orig, dynamo=False)
    try:
        f = YOLO(str(d / "model.pt")).export(format="onnx", dynamic=True, imgsz=IMGSZ, simplify=False, opset=17)
    finally:
        torch.onnx.export = orig
    Path(f).rename(out)
    check_export(name, d / "model.pt", out)
    return out


def check_export(name, pt, onnx_path):
    """ONNX FP32 vs PyTorch FP32 (CPU, BN folded the same way) on one 16:10 and one 16:9 held-out screen."""
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    net = YOLO(str(pt)).model.float().fuse().eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rows = load_list("heldout")
    picked = {}
    for r in rows:
        x = preprocess(load_rgb(r))
        picked.setdefault(x.shape[2:], x)
        if len(picked) >= 2:
            break
    for shape, x in picked.items():
        with torch.no_grad():
            ref = net(torch.from_numpy(x))[0].numpy()
        got = sess.run(None, {"images": x})[0]
        diff = np.abs(got - ref)
        print(f"[export] {name} {shape}: max |onnx - torch| {diff.max():.2e} (class prob max diff "
              f"{diff[:, 4:].max():.2e}), output {got.shape}", flush=True)
        assert diff[:, 4:].max() < 1e-3, "ONNX export does not match PyTorch"


class Calib:
    """CalibrationDataReader over calib_ptq, preprocessed like deployment (each image at its own shape)."""

    def __init__(self, n=None):
        self.rows = load_list("calib_ptq")[:n]
        self.i = 0

    def get_next(self):
        if self.i >= len(self.rows):
            return None
        x = preprocess(load_rgb(self.rows[self.i]))
        self.i += 1
        if self.i % 64 == 0:
            print(f"  calibration {self.i}/{len(self.rows)}", flush=True)
        return {"images": x}

    def rewind(self):
        self.i = 0


def quantize(name: str) -> Path:
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    d = ONNX_DIR / name
    out = d / "int8.onnx"
    if out.exists():
        return out
    prep = d / "fp32_prep.onnx"
    # symbolic shape inference cannot resolve the dynamic height/width; ONNX shape inference + ORT optimization run
    quant_pre_process(str(d / "fp32.onnx"), str(prep), skip_symbolic_shape=True)
    m = onnx.load(str(prep))
    excl = head_output_nodes(m)
    t = time.time()
    quantize_static(str(prep), str(out), Calib(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, op_types_to_quantize=["Conv"],
                    nodes_to_exclude=excl, calibrate_method=CalibrationMethod.MinMax)
    # (no CalibMaxIntermediateOutputs: the calibration graph keeps only per-tensor min/max per image, so memory is
    # small, and in ORT 1.32 that option discards each flushed chunk instead of merging it)
    # keep Ultralytics' metadata (stride, names, imgsz) so YOLO() can load the INT8 file
    src = onnx.load(str(d / "fp32.onnx"))
    q = onnx.load(str(out))
    del q.metadata_props[:]
    q.metadata_props.extend(src.metadata_props)
    onnx.save(q, str(out))
    print(f"[quantize] {name}: {len(excl)} head convs kept FP32, calibration + quantization {time.time() - t:.0f} s",
          flush=True)
    return out


def kernels(name: str) -> dict:
    """Op types after ORT's graph optimization (what actually runs on CPU)."""
    import onnx
    import onnxruntime as ort
    from collections import Counter

    d = ONNX_DIR / name
    opt = d / "int8_ort_optimized.onnx"
    so = ort.SessionOptions()
    so.optimized_model_filepath = str(opt)
    ort.InferenceSession(str(d / "int8.onnx"), so, providers=["CPUExecutionProvider"])
    ops = Counter(n.op_type for n in onnx.load(str(opt)).graph.node)
    res = {"QLinearConv": ops.get("QLinearConv", 0), "Conv (float)": ops.get("Conv", 0) + ops.get("FusedConv", 0),
           "QuantizeLinear": ops.get("QuantizeLinear", 0), "DequantizeLinear": ops.get("DequantizeLinear", 0),
           "all": dict(ops.most_common())}
    print(f"[kernels] {name}: {res['QLinearConv']} integer convs, {res['Conv (float)']} float convs", flush=True)
    opt.unlink()
    return res


def evaluate(name: str, src) -> dict:
    from evaluate import run_fidelity, run_timing

    out = {}
    for variant, w in (("torch_fp32", src), ("onnx_fp32", ONNX_DIR / name / "fp32.onnx"),
                       ("onnx_int8", ONNX_DIR / name / "int8.onnx")):
        key = f"ptq_{name}_{variant}"
        f = run_fidelity(w, key, device="cpu")
        t = run_timing(w, key)["overall"]["detector"]
        out[variant] = {"fidelity": f, "cpu_ms_median": t["median"], "cpu_ms_p90": t["p90"]}
        print(f"== {key}: mAP50 {f['all']['mAP@0.5']:.4f}, mAP50-95 {f['all']['mAP@0.5:0.95_1000']:.4f}, "
              f"CPU {t['median']:.1f} ms", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("all", "export", "quantize", "kernels", "evaluate"))
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    a = ap.parse_args()
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in a.models.split(","):
        src = MODELS[name]
        rec = done.setdefault(name, {"source": str(src)})
        if a.stage in ("all", "export"):
            export(name, src)
        if a.stage in ("all", "quantize"):
            quantize(name)
        if a.stage in ("all", "kernels"):
            rec["kernels"] = kernels(name)
        if a.stage in ("all", "evaluate") and "evaluate" not in rec:
            rec["evaluate"] = evaluate(name, src)
        OUT.write_text(json.dumps(done, indent=1))
    print("done ->", OUT)


if __name__ == "__main__":
    main()
