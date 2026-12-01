"""Phase A measurements on this machine.

    .venv/bin/python experiments/YOLO-prune/bench.py cpu     # baseline detector latency on CPU (dev split)
    .venv/bin/python experiments/YOLO-prune/bench.py train   # training-step speed on MPS (student + teacher)
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import BASELINE_WEIGHTS, env_info, load_images, save_result, time_detector  # noqa: E402


def bench_cpu():
    from fastparse.components.omniparser_v2 import YoloDetector

    det = YoloDetector(BASELINE_WEIGHTS, device="cpu")
    res = time_detector(det, load_images("dev"))
    o = res["overall"]
    print(f"detector median {o['detector']['median']:.0f} ms, p90 {o['detector']['p90']:.0f} ms "
          f"(inference {o['detector.inference']['median']:.0f} ms) over {o['detector']['n']} screenshots")
    print(save_result("phaseA_cpu_baseline_m5", {"env": env_info(), "imgsz": det.imgsz, **res}))


def bench_train(steps: int = 6, sizes=((1280, 1280), (1280, 800)), batches=(4, 8)):
    """Forward+backward of an FP32 YOLO11-m student plus a no-grad teacher forward, i.e. one distillation step."""
    import torch
    from ultralytics import YOLO

    dev = torch.device("mps")
    student = YOLO(str(BASELINE_WEIGHTS)).model.float().to(dev).train()
    for p in student.parameters():
        p.requires_grad_(True)
    teacher = YOLO(str(BASELINE_WEIGHTS)).model.float().to(dev).eval()
    opt = torch.optim.AdamW(student.parameters(), lr=1e-5)
    out = {"env": env_info(), "runs": []}
    for h, w in sizes:
        for b in batches:
            x = torch.rand(b, 3, h, w, device=dev)
            try:
                for i in range(steps + 2):  # first 2 steps are warm-up
                    if i == 2:
                        torch.mps.synchronize(); t0 = time.perf_counter()
                    with torch.no_grad():
                        t_out = teacher(x)
                    s_out = student(x)
                    loss = sum(o.float().mean() for o in s_out) + 0 * sum(o.float().mean() for o in t_out[1])
                    opt.zero_grad(); loss.backward(); opt.step()
                torch.mps.synchronize()
                dt = (time.perf_counter() - t0) / steps
                r = {"hw": [h, w], "batch": b, "s_per_step": round(dt, 3), "img_per_s": round(b / dt, 2),
                     "mps_alloc_GB": round(torch.mps.driver_allocated_memory() / 1e9, 1)}
            except RuntimeError as e:
                r = {"hw": [h, w], "batch": b, "error": str(e)[:200]}
            print(r)
            out["runs"].append(r)
            torch.mps.empty_cache()
    print(save_result("phaseA_train_speed_m5", out))


if __name__ == "__main__":
    {"cpu": bench_cpu, "train": bench_train}[sys.argv[1]]()
