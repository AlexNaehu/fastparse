"""Export EasyOCR's english_g2 text reader to ONNX (FP32), with dynamic batch and line width.

    python experiments/ocr/export_reader_onnx.py            # -> weights/ocr/reader/english_g2_fp32.onnx
    python experiments/ocr/export_reader_onnx.py --weights weights/ocr/reader/english_g2_p50.pth   # -> english_g2_p50_fp32.onnx

Input ``image``: float32 (batch, 1, 64, width), already normalized by EasyOCR's AlignCollate.
Output ``logits``: (batch, width / 4 + 1, 97 classes) before softmax, as Model.forward returns them.
Checks the ONNX output against PyTorch on random inputs of several widths and batch sizes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastparse import paths  # noqa: E402


class LogitsOnly(torch.nn.Module):
    """Model.forward without its unused `text` argument, so ONNX has a single input.

    AdaptiveAvgPool2d((None, 1)) on the permuted features does not export with a dynamic width; with an
    output size of 1 on the last axis it is exactly a mean over that axis (the 3 feature rows).
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        m = self.model
        visual = m.FeatureExtraction(image).permute(0, 3, 1, 2).mean(dim=3)  # [b, w, c]
        return m.Prediction(m.SequenceModeling(visual).contiguous())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=None,
                    help="a pruned reader from train_reader.py (state_dict + oc/hidden); default: EasyOCR's english_g2")
    ap.add_argument("--out", type=Path, default=None, help="default: weights/ocr/reader/english_g2[_<name>]_fp32.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    import easyocr
    import onnxruntime as ort

    reader = easyocr.Reader(["en"], gpu=False, detector=False, quantize=False, verbose=False)
    net = reader.recognizer
    if args.weights:
        from easyocr.model.vgg_model import Model

        ck = torch.load(args.weights, map_location="cpu")
        net = Model(1, ck["oc"], ck["hidden"], ck["state_dict"]["Prediction.weight"].shape[0])
        net.load_state_dict(ck["state_dict"])
    name = args.weights.stem.removeprefix("english_g2_") if args.weights else None
    args.out = args.out or paths.WEIGHTS / "ocr" / "reader" / (f"english_g2_{name}_fp32.onnx" if name else "english_g2_fp32.onnx")
    model = LogitsOnly(net).eval()  # eval on the wrapper too, or BatchNorm exports in training mode
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(2, 1, 64, 256)
    torch.onnx.export(model, (dummy,), str(args.out), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch", 3: "width"}, "logits": {0: "batch", 1: "steps"}},
                      opset_version=args.opset, dynamo=False)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    worst = 0.0
    with torch.no_grad():
        for b, w in [(1, 64), (1, 448), (8, 256), (3, 1280)]:
            x = torch.randn(b, 1, 64, w)
            ref = model(x).numpy()
            got = sess.run(None, {"image": x.numpy()})[0]
            assert ref.shape == got.shape, (ref.shape, got.shape)
            err = float(np.abs(ref - got).max())
            worst = max(worst, err)
            print(f"  batch {b} width {w}: logits {got.shape}, max |diff| {err:.2e}, "
                  f"argmax agree {np.mean(ref.argmax(-1) == got.argmax(-1)):.4f}")
    print(f"max |onnx - torch| = {worst:.2e}")


if __name__ == "__main__":
    main()
