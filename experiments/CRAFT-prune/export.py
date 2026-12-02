"""Phase B: ONNX export, equivalence with the baseline, and the INT8 speed check (PLAN.md §6, §9).

    .venv/bin/python experiments/CRAFT-prune/export.py all [--model baseline] [--n-equiv 30] [--calib 128]
    .venv/bin/python experiments/CRAFT-prune/export.py export|equiv|quantize|kernels|timing

  export    CRAFT -> ONNX FP32 (opset 17, dynamic height/width, output = the NHWC region/affinity map);
            checked against PyTorch on a 16:9 and a 16:10 held-out screen.
  equiv     boxes from the `craft_onnx` finder (FP32 ONNX) vs Ayman's `craft` finder (the baseline) on n held-out
            screens: images with identical boxes, and recall/precision at IoU 0.5 against the baseline boxes.
  quantize  naive INT8 for the speed check, the same recipe as YOLO-prune quantize.py: quant_pre_process, QDQ,
            per-channel S8 weights, S8 activations, MinMax on the first --calib images of calib_ptq, Conv only, the
            last two 1x1 conv_cls convs kept FP32. (The full 512-image PTQ is Phase F.)
  kernels   integer (QLinearConv) vs float convs in ORT's optimized INT8 graph.
  timing    on the 50-image held-out timing set: forward-only time (median of 3) for PyTorch FP32, ORT FP32 and ORT
            INT8 on the same input tensors, plus one full find() each (boxes, agreement with the baseline).
Files: weights/craft_prune/onnx/<model>/{fp32.onnx, fp32_prep.onnx, int8.onnx}; results/craft_prune/phaseB_<model>.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (RESULTS, WEIGHTS, env_info, load_craft, load_list, load_rgb, preprocess,  # noqa: E402
                    timing_set)

ONNX_DIR = WEIGHTS / "onnx"
KEEP_FP32 = ["conv_cls.6/", "conv_cls.8/"]  # last two 1x1 output convs (matched inside ONNX node names)


class MapOnly:
    @staticmethod
    def wrap(net):
        from fastparse.components.craft_onnx import CraftMap

        return net.eval() if isinstance(net, CraftMap) else CraftMap(net).eval()


def two_shapes(n=200):
    """One held-out image per distinct CRAFT input shape, first two shapes found."""
    picked = {}
    for r in load_list("heldout")[:n]:
        x, _ = preprocess(load_rgb(r))
        picked.setdefault(x.shape[2:], (r["id"], x))
        if len(picked) >= 2:
            break
    return picked


def export(name: str, net, check: bool = True) -> Path:
    """net: plain CRAFT or a (pruned) CraftMap. Writes weights/craft_prune/onnx/<name>/fp32.onnx."""
    import torch

    d = ONNX_DIR / name
    out = d / "fp32.onnx"
    if out.exists():
        return out
    d.mkdir(parents=True, exist_ok=True)
    m = MapOnly.wrap(net)
    x = torch.randn(1, 3, 736, 1280)
    torch.onnx.export(m, (x,), str(out), input_names=["x"], output_names=["map"], opset_version=17,
                      dynamic_axes={"x": {2: "h", 3: "w"}, "map": {1: "h2", 2: "w2"}}, dynamo=False)
    import onnxruntime as ort

    if not check:
        return out
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for shape, (img_id, xi) in two_shapes().items():
        with torch.no_grad():
            ref = m(torch.from_numpy(xi)).numpy()
        got = sess.run(None, {"x": xi})[0]
        diff = np.abs(got - ref).max()
        print(f"[export] {name} {tuple(shape)}: map {got.shape}, max |onnx - torch| {diff:.2e}", flush=True)
        assert got.shape == ref.shape and diff < 1e-3, "ONNX export does not match PyTorch"
    return out


def _boxes(finder, rgb):
    from fastparse.components.ocr_parts import quads_to_norm_xyxy

    h, w = rgb.shape[:2]
    return quads_to_norm_xyxy(finder.find(rgb), w, h)


def agreement(ref_boxes: list, boxes: list) -> dict:
    from fastparse.eval.metrics import greedy_match

    tp = n_ref = n_pred = identical = 0
    for r, p in zip(ref_boxes, boxes):
        m = greedy_match(r, p, None)
        tp += int((m >= 0).sum()); n_ref += len(r); n_pred += len(p)
        identical += int(r.shape == p.shape and np.allclose(r, p))
    return {"images": len(ref_boxes), "identical_images": identical, "ref_boxes": n_ref, "boxes": n_pred,
            "ref_recall@0.5": tp / max(n_ref, 1), "ref_precision@0.5": tp / max(n_pred, 1)}


def baseline_boxes(rows) -> list:
    """Ayman's `craft` finder (the baseline), cached per model-independent image list."""
    from fastparse.components.ocr_parts import build_finder

    cache = RESULTS / "baseline_boxes.npz"
    have = dict(np.load(cache, allow_pickle=True)) if cache.exists() else {}
    missing = [r for r in rows if r["id"] not in have]
    if missing:
        f = build_finder("craft")
        for i, r in enumerate(missing):
            have[r["id"]] = _boxes(f, load_rgb(r))
            print(f"  baseline boxes {i + 1}/{len(missing)}", flush=True)
        RESULTS.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **have)
    return [have[r["id"]] for r in rows]


def equiv(name: str, n: int) -> dict:
    from fastparse.components.ocr_parts import build_finder

    rows = load_list("heldout")[:n]
    ref = baseline_boxes(rows)
    f = build_finder(f"craft_onnx:model={ONNX_DIR / name / 'fp32.onnx'}")
    got = [_boxes(f, load_rgb(r)) for r in rows]
    res = agreement(ref, got)
    print(f"[equiv] {name} ONNX FP32 vs baseline: {res}", flush=True)
    return res


class Calib:
    def __init__(self, n):
        self.rows, self.i = load_list("calib_ptq")[:n], 0

    def get_next(self):
        if self.i >= len(self.rows):
            return None
        x, _ = preprocess(load_rgb(self.rows[self.i]))
        self.i += 1
        if self.i % 16 == 0:
            print(f"  calibration {self.i}/{len(self.rows)}", flush=True)
        return {"x": x}

    def rewind(self):
        self.i = 0


def quantize(name: str, n_calib: int) -> Path:
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    d = ONNX_DIR / name
    out = d / "int8.onnx"
    if out.exists():
        return out
    prep = d / "fp32_prep.onnx"
    quant_pre_process(str(d / "fp32.onnx"), str(prep), skip_symbolic_shape=True)
    convs = [n.name for n in onnx.load(str(prep)).graph.node if n.op_type == "Conv"]
    excl = [c for c in convs if any(k in c for k in KEEP_FP32)]
    if len(excl) != len(KEEP_FP32):
        print(f"[quantize] warning: expected {KEEP_FP32} among convs, kept FP32: {excl}", flush=True)
    t = time.time()
    quantize_static(str(prep), str(out), Calib(n_calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, op_types_to_quantize=["Conv"],
                    nodes_to_exclude=excl, calibrate_method=CalibrationMethod.MinMax,
                    # merge running min/max every k images instead of holding all activations (512 x 2560 px).
                    # k must not divide n_calib: ORT 1.32 then ends with an empty buffer, "No data is collected."
                    extra_options={"CalibMaxIntermediateOutputs": 16 if n_calib % 16 else 17})
    print(f"[quantize] {name}: {len(convs)} convs, kept FP32 {excl}, {time.time() - t:.0f} s", flush=True)
    return out


def kernels(name: str) -> dict:
    from collections import Counter

    import onnx
    import onnxruntime as ort

    d = ONNX_DIR / name
    opt = d / "int8_ort_optimized.onnx"
    so = ort.SessionOptions()
    so.optimized_model_filepath = str(opt)
    ort.InferenceSession(str(d / "int8.onnx"), so, providers=["CPUExecutionProvider"])
    ops = Counter(n.op_type for n in onnx.load(str(opt)).graph.node)
    opt.unlink()
    res = {"QLinearConv": ops.get("QLinearConv", 0), "Conv (float)": ops.get("Conv", 0) + ops.get("FusedConv", 0),
           "all": dict(ops.most_common())}
    print(f"[kernels] {name}: {res['QLinearConv']} integer convs, {res['Conv (float)']} float convs", flush=True)
    return res


def timing(name: str, repeats: int = 3, variants: tuple = ("torch_fp32", "onnx_fp32", "onnx_int8")) -> dict:
    """Run one variant per process for clean numbers: ORT's idle threads spin after each run and slow a PyTorch
    forward that follows in the same process (first run of this stage: PyTorch 3,900 ms vs 2,894 ms alone)."""
    import onnxruntime as ort
    import torch

    from fastparse.components.ocr_parts import build_finder

    rows = timing_set(50)
    ref = baseline_boxes(rows)
    d = ONNX_DIR / name
    net = MapOnly.wrap(load_craft()) if "torch_fp32" in variants else None
    sessions = {v: ort.InferenceSession(str(d / f"{v}.onnx"), providers=["CPUExecutionProvider"])
                for v in ("fp32", "int8") if f"onnx_{v}" in variants}
    if "torch_fp32" in variants and name != "baseline":
        raise SystemExit("torch_fp32 timing is the unpruned baseline only")
    fwd = {"torch_fp32": lambda x: net(torch.from_numpy(x)),  # noqa: E731
           "onnx_fp32": lambda x: sessions["fp32"].run(None, {"x": x}),
           "onnx_int8": lambda x: sessions["int8"].run(None, {"x": x})}
    spec = {"torch_fp32": "craft", "onnx_fp32": f"craft_onnx:model={d / 'fp32.onnx'}",
            "onnx_int8": f"craft_onnx:model={d / 'int8.onnx'}"}
    fwd = {v: fwd[v] for v in variants}
    finders = {v: build_finder(spec[v]) for v in variants}
    x0, _ = preprocess(load_rgb(rows[0]))
    with torch.no_grad():
        for f in fwd.values():
            for _ in range(2):
                f(x0)
        per = {v: {"forward": [], "find": [], "boxes": []} for v in fwd}
        for i, r in enumerate(rows):
            rgb = load_rgb(r)
            x, _ = preprocess(rgb)
            line = []
            for v, f in fwd.items():
                runs = []
                for _ in range(repeats):
                    t0 = time.perf_counter(); f(x); runs.append(time.perf_counter() - t0)
                per[v]["forward"].append(statistics.median(runs) * 1000)
                t0 = time.perf_counter(); b = _boxes(finders[v], rgb); per[v]["find"].append((time.perf_counter() - t0) * 1000)
                per[v]["boxes"].append(b)
                line.append(f"{v} {per[v]['forward'][-1]:6.0f}/{per[v]['find'][-1]:6.0f}")
            print(f"  [{i + 1}/{len(rows)}] {tuple(x.shape[2:])}  " + "  ".join(line) + "  ms (forward/find)", flush=True)
    out = {}
    for v, p in per.items():
        out[v] = {"forward_ms_median": statistics.median(p["forward"]),
                  "forward_ms_p90": float(np.percentile(p["forward"], 90)),
                  "find_ms_median": statistics.median(p["find"]),
                  "find_ms_p90": float(np.percentile(p["find"], 90)),
                  "agreement_vs_baseline": agreement(ref, p["boxes"])}
        print(f"== {v}: forward {out[v]['forward_ms_median']:.0f} ms, find {out[v]['find_ms_median']:.0f} ms, "
              f"agreement {out[v]['agreement_vs_baseline']}", flush=True)
    out["torch_threads"] = torch.get_num_threads()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("all", "export", "equiv", "quantize", "kernels", "timing"))
    ap.add_argument("--model", default="baseline")
    ap.add_argument("--n-equiv", type=int, default=30)
    ap.add_argument("--calib", type=int, default=128)
    ap.add_argument("--variant", default="", help="timing: one of torch_fp32, onnx_fp32, onnx_int8 (default all)")
    a = ap.parse_args()
    out_path = RESULTS / f"phaseB_{a.model}.json"
    rec = json.loads(out_path.read_text()) if out_path.exists() else {"env": env_info()}
    if a.stage in ("all", "export"):
        if a.model == "baseline":
            export(a.model, load_craft())
        else:
            import torch

            export(a.model, torch.load(WEIGHTS / a.model / "model.pt", map_location="cpu", weights_only=False))
    if a.stage in ("all", "equiv"):
        rec["equiv_fp32"] = equiv(a.model, a.n_equiv)
    if a.stage in ("all", "quantize"):
        quantize(a.model, a.calib)
        rec["calib_images"] = a.calib
    if a.stage in ("all", "kernels"):
        rec["kernels"] = kernels(a.model)
    if a.stage in ("all", "timing"):
        if a.variant:
            rec.setdefault("timing_isolated", {}).update(timing(a.model, variants=(a.variant,)))
        else:
            rec["timing"] = timing(a.model)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1))
    print("done ->", out_path)


if __name__ == "__main__":
    main()
