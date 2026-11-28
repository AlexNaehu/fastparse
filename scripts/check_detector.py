"""Day-1 check: what does a detector checkpoint actually output?

Prints the class list, architecture family, parameter count, GFLOPs and file
size. Works for any Ultralytics checkpoint, so Hunter and Landon can run it on
their pruned and distilled models too.

    python scripts/check_detector.py weights/icon_detect/model.pt
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("--imgsz", type=int, default=None, help="default: the size saved in the checkpoint")
    args = ap.parse_args()

    model = YOLO(str(args.weights))
    args.imgsz = args.imgsz or model.overrides.get("imgsz", 640)
    net = model.model
    yaml = getattr(net, "yaml", {}) or {}
    blocks = sorted({str(layer[2]) for layer in yaml.get("backbone", []) + yaml.get("head", [])})
    family = "YOLO11" if "C3k2" in blocks else "YOLOv8" if "C2f" in blocks else "unknown"
    n_params = sum(p.numel() for p in net.parameters())

    try:
        from ultralytics.utils.torch_utils import get_flops

        gflops = round(get_flops(net, args.imgsz), 1)
    except Exception as e:  # FLOP counting is best-effort
        gflops = f"n/a ({e})"

    info = {
        "weights": str(args.weights),
        "task": model.task,
        "num_classes": len(model.names),
        "class_names": model.names,
        "family": family,
        "depth_multiple": yaml.get("depth_multiple"),
        "width_multiple": yaml.get("width_multiple"),
        "blocks": blocks,
        "params_M": round(n_params / 1e6, 2),
        f"GFLOPs@{args.imgsz}": gflops,
        "file_MB": round(args.weights.stat().st_size / 1e6, 1),
    }
    print(json.dumps(info, indent=2))
    if "text" not in {str(v).lower() for v in model.names.values()}:
        print("\nNOTE: no 'text' class. OCR cannot be restricted to detector text boxes as-is.")


if __name__ == "__main__":
    main()
