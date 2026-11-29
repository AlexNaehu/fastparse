"""Does the Florence-2 image path run faster on ONNX Runtime, and does static INT8 keep the captions?

Spike for the compressed Florence-2 captioner. Exports the baseline captioner's image path
(pixel_values (N, 3, 64, 64) -> the image features `generate` puts in front of the prompt embeddings)
to ONNX, makes two static INT8 versions (everything quantizable, Conv only) calibrated on 128 train crops, and
on CPU compares image-path latency for 128 icons and, on 224 val crops, caption exact-match vs the stored
baseline captions when each variant's features drive the unchanged PyTorch language model. Also times the language model alone
in FP32 and with dynamic INT8 Linear layers (qnnpack).

    .venv/bin/python -I experiments/icon_captioner/export_vision_tower.py --crops DIR  # DIR holds crops.npy + meta.jsonl (data/icons)
"""
import argparse
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from fastparse import paths
from fastparse.components.florence2_compressed import ImagePath
from fastparse.components.omniparser_v2 import Florence2Captioner

OUT = paths.WEIGHTS / "icon_captioner" / "florence2" / "spike"
BATCH = 128
N_VAL = 224


def median_ms(fn) -> float:
    for _ in range(2):
        fn()
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def captions(cap, ids, feats) -> list[str]:
    """Baseline decoding from given image features: the same merge Florence-2's generate does, passed as inputs_embeds."""
    model, out = cap.model, []
    for i in range(0, len(feats), BATCH):
        x = ids[i:i + BATCH]
        embeds, _ = model._merge_input_ids_with_image_features(feats[i:i + BATCH], model.get_input_embeddings()(x))
        g = model.generate(input_ids=x, inputs_embeds=embeds, max_new_tokens=20, num_beams=1, do_sample=False)
        out += [t.strip() for t in cap.processor.batch_decode(g, skip_special_tokens=True)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--out", default="results/icon_captioner/vision_tower_runtime.json")
    args = ap.parse_args()

    all_crops = np.load(args.crops / "crops.npy", mmap_mode="r")
    meta = [json.loads(line) for line in open(args.crops / "meta.jsonl")]
    rng = np.random.default_rng(0)
    sample = lambda split, n: sorted(rng.choice([i for i, m in enumerate(meta) if m["split"] == split], n, replace=False))
    calib_rows, val_rows = sample("train", BATCH), sample("val", N_VAL)
    crops, base = all_crops[val_rows], [meta[i]["caption"] for i in val_rows]
    cap = Florence2Captioner(device="cpu", resize_crops=False)
    model = cap.model
    inputs = cap.processor(images=[Image.fromarray(c) for c in crops], text=["<CAPTION>"] * len(crops),
                           return_tensors="pt", do_resize=False)
    pv, ids = inputs["pixel_values"], inputs["input_ids"]
    calib_pv = cap.processor(images=[Image.fromarray(c) for c in all_crops[calib_rows]], text=["<CAPTION>"] * BATCH,
                             return_tensors="pt", do_resize=False)["pixel_values"]
    encoder = ImagePath(model).eval()
    exact = lambda caps: sum(a == b for a, b in zip(caps, base)) / len(base)
    cosine = lambda f: torch.nn.functional.cosine_similarity(f, ref, dim=-1).mean().item()

    with torch.inference_mode():
        ref = torch.cat([encoder(pv[i:i + BATCH]) for i in range(0, len(pv), BATCH)])
        fidelity = {"torch_fp32": {"cosine": 1.0, "caption_exact_match": exact(captions(cap, ids, ref))}}
        ms = {"torch_fp32": median_ms(lambda: encoder(pv[:BATCH]))}
        model.vision_tower.to(memory_format=torch.channels_last)
        ms["torch_fp32_channels_last"] = median_ms(lambda: encoder(pv[:BATCH].contiguous(memory_format=torch.channels_last)))
        model.vision_tower.to(memory_format=torch.contiguous_format)

    OUT.mkdir(parents=True, exist_ok=True)
    files = {"ort_fp32": OUT / "vision_fp32.onnx", "ort_int8_all": OUT / "vision_int8.onnx",
             "ort_int8_conv": OUT / "vision_int8_conv.onnx"}
    with torch.no_grad():
        torch.onnx.export(encoder, (pv[:2],), str(files["ort_fp32"]), input_names=["pixel_values"],
                          output_names=["image_features"], opset_version=17, dynamo=False,
                          dynamic_axes={"pixel_values": {0: "n"}, "image_features": {0: "n"}})
    with tempfile.TemporaryDirectory() as tmp:
        prep = Path(tmp) / "vision_fp32_prep.onnx"
        quant_pre_process(str(files["ort_fp32"]), str(prep))
        for key, ops in [("ort_int8_all", None), ("ort_int8_conv", ["Conv"])]:
            calib = iter({"pixel_values": calib_pv[i:i + 16].numpy()} for i in range(0, BATCH, 16))
            quantize_static(str(prep), str(files[key]), SimpleNamespace(get_next=lambda: next(calib, None)),
                            quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                            weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=ops)

    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = torch.get_num_threads(), 1
    for key, path in files.items():
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        run = lambda x: torch.from_numpy(sess.run(None, {"pixel_values": x.numpy()})[0])
        feats = torch.cat([run(pv[i:i + BATCH]) for i in range(0, len(pv), BATCH)])
        with torch.inference_mode():
            fidelity[key] = {"cosine": cosine(feats), "max_abs_diff": (feats - ref).abs().max().item(),
                             "caption_exact_match": exact(captions(cap, ids, feats))}
        ms[key] = median_ms(lambda: run(pv[:BATCH]))

    with torch.inference_mode():
        lm = {"fp32_ms": median_ms(lambda: captions(cap, ids[:BATCH], ref[:BATCH])),
              "fp32_caption_exact_match": fidelity["torch_fp32"]["caption_exact_match"]}
        torch.backends.quantized.engine = "qnnpack"
        torch.ao.quantization.quantize_dynamic(model.language_model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        lm.update(engine=torch.backends.quantized.engine,
                  dynamic_int8_linear_modules=sum(isinstance(m, torch.ao.nn.quantized.dynamic.Linear)
                                                  for m in model.language_model.modules()),
                  dynamic_int8_ms=median_ms(lambda: captions(cap, ids[:BATCH], ref[:BATCH])),
                  dynamic_int8_caption_exact_match=exact(captions(cap, ids, ref)))

    out = {"icons_timed": BATCH, "fidelity_crops": len(base), "fidelity_split": "val", "image_features_shape": list(ref.shape),
           "image_path_ms": ms, "speedup_vs_torch_fp32": {k: ms["torch_fp32"] / v for k, v in ms.items()},
           "fidelity": fidelity, "onnx_mb": {k: p.stat().st_size / 2**20 for k, p in files.items()},
           "language_model_128": lm,
           "threads": {"torch": torch.get_num_threads(), "ort_intra_op": so.intra_op_num_threads,
                       "ort_inter_op": so.inter_op_num_threads, "ort_execution_mode": "sequential",
                       "ort_graph_optimization": "all"},
           "quantization": {"format": "QDQ", "activations": "QInt8", "weights": "QInt8", "per_channel": True,
                            "calibration": f"MinMax, {BATCH} train crops in batches of 16"},
           "export": {"exporter": "torch.onnx.export (TorchScript)", "opset": 17, "dynamic_axes": "batch"},
           "versions": {"torch": torch.__version__, "onnxruntime": ort.__version__}, "platform": platform.platform()}
    Path(args.out).write_text(json.dumps(out, indent=1))

    print(f"{'image path (128 icons)':<26}{'ms':>9}{'speedup':>9}{'cosine':>10}{'exact':>8}")
    for k, v in ms.items():
        f = fidelity.get(k, {})
        print(f"{k:<26}{v:>9.1f}{ms['torch_fp32'] / v:>8.2f}x{f.get('cosine', float('nan')):>10.5f}"
              f"{f.get('caption_exact_match', float('nan')):>8.1%}")
    print(f"\nlanguage model (128): fp32 {lm['fp32_ms']:.1f} ms, dynamic int8 {lm['dynamic_int8_ms']:.1f} ms "
          f"({lm['dynamic_int8_linear_modules']} Linear, {lm['engine']}), exact {lm['dynamic_int8_caption_exact_match']:.1%}")
    print("onnx MB: " + ", ".join(f"{k} {v:.1f}" for k, v in out["onnx_mb"].items()))
    print(f"threads: torch {torch.get_num_threads()}, ort intra {so.intra_op_num_threads}")


if __name__ == "__main__":
    main()
