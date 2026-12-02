"""Phase A: where CRAFT's time goes on CPU (PLAN.md §9).

    .venv/bin/python experiments/CRAFT-prune/profile_craft.py [--n 50] [--layers 2]

1. Stage split on the fixed 50-image held-out timing set (same images as YOLO-prune): preprocessing (resize +
   normalize), network forward, box extraction (getDetBoxes + coordinate adjustment), line grouping. Warm-up 2,
   3 timed runs per image, per-image median, then median / p90 across images.
2. Per-layer forward time on one image per input shape (forward hooks; CPU ops are synchronous, so wall-clock
   between a module's pre- and post-hook is that module's time). Each conv's achieved GFLOP/s shows which layers
   are compute-bound and which are limited by memory traffic.
Writes results/craft_prune/phaseA_profile.json.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import env_info, group, load_craft, load_rgb, postprocess, preprocess, save_result, timing_set  # noqa: E402

# VGG16-BN feature indices kept by EasyOCR's vgg16_bn slices -> layer names (conv5_3 is not used).
VGG_CONVS = {0: "conv1_1", 3: "conv1_2", 7: "conv2_1", 10: "conv2_2", 14: "conv3_1", 17: "conv3_2", 20: "conv3_3",
             24: "conv4_1", 27: "conv4_2", 30: "conv4_3", 34: "conv5_1", 37: "conv5_2"}


def layer_names(net) -> dict:
    """Readable name for every leaf module. BN / ReLU / pool take the name of the conv they follow."""
    import torch.nn as nn

    names, last = {}, "input"
    for full, m in net.named_modules():
        if list(m.children()):
            continue
        if isinstance(m, nn.Conv2d):
            parts = full.split(".")
            if full.startswith("basenet.slice5"):
                last = {"1": "fc6", "2": "fc7"}[parts[-1]]
            elif full.startswith("basenet"):
                last = VGG_CONVS[int(parts[-1])]
            elif full.startswith("upconv"):
                last = f"{parts[0]}.{'a' if parts[-1] == '0' else 'b'}"
            else:
                last = f"cls.{parts[-1]}"
        names[full] = (last, type(m).__name__)
    return names


def stage_times(net, rows, warmup=2, repeats=3) -> dict:
    import torch

    def run(rgb):
        t = {}
        t0 = time.perf_counter(); x, ratio = preprocess(rgb); t["pre"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        with torch.no_grad():
            y = net(torch.from_numpy(x))[0][0].numpy()
        t["forward"] = time.perf_counter() - t0
        t0 = time.perf_counter(); polys = postprocess(y, ratio); t["boxes"] = time.perf_counter() - t0
        t0 = time.perf_counter(); h, f = group(polys); t["group"] = time.perf_counter() - t0
        t["total"] = sum(t.values())
        return {k: v * 1000 for k, v in t.items()}, x.shape[2:], len(h) + len(f)

    first = load_rgb(rows[0])
    for _ in range(warmup):
        run(first)
    per_image = {}
    for i, r in enumerate(rows):
        rgb = load_rgb(r)
        runs = [run(rgb) for _ in range(repeats)]
        med = {k: statistics.median(rr[0][k] for rr in runs) for k in runs[0][0]}
        per_image[r["id"]] = {**med, "input_hw": list(runs[0][1]), "image_wh": [rgb.shape[1], rgb.shape[0]],
                              "n_boxes": runs[0][2], "source": r["source"]}
        print(f"  [{i + 1}/{len(rows)}] {r['id'][:40]:40s} in {runs[0][1]}  " +
              "  ".join(f"{k} {v:7.0f}" for k, v in med.items()) + " ms", flush=True)
    keys = ["pre", "forward", "boxes", "group", "total"]
    overall = {k: {"median": statistics.median(p[k] for p in per_image.values()),
                   "p90": float(np.percentile([p[k] for p in per_image.values()], 90))} for k in keys}
    by_shape = defaultdict(list)
    for p in per_image.values():
        by_shape["x".join(map(str, p["input_hw"]))].append(p)
    shapes = {s: {"n": len(ps), **{k: statistics.median(p[k] for p in ps) for k in keys}} for s, ps in by_shape.items()}
    return {"overall": overall, "by_input_shape": shapes, "per_image": per_image}


def layer_times(net, rgb, repeats=2) -> dict:
    import torch
    import torch.nn as nn

    names = layer_names(net)
    acc, starts, macs, out_mb = defaultdict(list), {}, {}, {}
    handles = []
    for full, m in net.named_modules():
        if full not in names:
            continue

        def pre(mod, inp, full=full):
            starts[full] = time.perf_counter()

        def post(mod, inp, out, full=full):
            acc[full].append(time.perf_counter() - starts[full])
            if isinstance(mod, nn.Conv2d):
                n, c, h, w = out.shape
                macs[full] = h * w * c * mod.in_channels // mod.groups * mod.kernel_size[0] * mod.kernel_size[1]
            out_mb[full] = out.numel() * 4 / 1e6

        handles += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
    x = torch.from_numpy(preprocess(rgb)[0])
    with torch.no_grad():
        net(x)  # warm-up
        for k in acc:
            acc[k].clear()
        totals = []
        for _ in range(repeats):
            t0 = time.perf_counter(); net(x); totals.append(time.perf_counter() - t0)
    for h in handles:
        h.remove()
    forward_ms = statistics.median(totals) * 1000
    rows = []
    for full, (label, kind) in names.items():
        ms = statistics.median(acc[full]) * 1000
        row = {"module": full, "layer": label, "type": kind, "ms": ms, "out_MB": out_mb.get(full)}
        if full in macs:
            row["GMAC"] = macs[full] / 1e9
            row["GFLOPs_per_s"] = 2 * macs[full] / 1e9 / (ms / 1000)
        rows.append(row)
    by_layer = defaultdict(float)
    by_type = defaultdict(float)
    for r in rows:
        by_layer[r["layer"]] += r["ms"]
        by_type[r["type"]] += r["ms"]
    hooked = sum(r["ms"] for r in rows)
    by_type["other (cat, interpolate, permute)"] = forward_ms - hooked
    return {"input_hw": list(x.shape[2:]), "forward_ms": forward_ms, "modules": rows, "by_layer": dict(by_layer),
            "by_type": dict(by_type)}


def print_layers(res):
    print(f"\n== per layer, input {res['input_hw']}, forward {res['forward_ms']:.0f} ms")
    convs = {r["layer"]: r for r in res["modules"] if r["type"] == "Conv2d"}
    for layer, ms in res["by_layer"].items():
        c = convs.get(layer, {})
        extra = (f"conv {c['ms']:6.0f} ms  {c['GMAC']:6.1f} GMAC  {c['GFLOPs_per_s']:6.0f} GFLOP/s  out {c['out_MB']:5.0f} MB"
                 if c else "")
        print(f"  {layer:9s} {ms:7.0f} ms {100 * ms / res['forward_ms']:5.1f}%   {extra}")
    print("  by type: " + ", ".join(f"{k} {v:.0f} ms" for k, v in res["by_type"].items()))


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--layers", type=int, default=2, help="timed forward passes per shape in the per-layer profile")
    a = ap.parse_args()
    net = load_craft()
    env = env_info()
    print("env:", env, flush=True)
    rows = timing_set(a.n)

    print("\n== per-layer profile (one image per input shape)", flush=True)
    seen, layers = set(), {}
    for r in rows:
        rgb = load_rgb(r)
        shape = preprocess(rgb)[0].shape[2:]
        if shape in seen:
            continue
        seen.add(shape)
        res = layer_times(net, rgb, a.layers)
        layers["x".join(map(str, shape))] = {"image": r["id"], **res}
        print_layers(res)

    print(f"\n== stage split on {len(rows)} held-out images", flush=True)
    stages = stage_times(net, rows)
    for k, v in stages["overall"].items():
        print(f"  {k:8s} median {v['median']:7.0f} ms   p90 {v['p90']:7.0f} ms")
    for s, v in stages["by_input_shape"].items():
        print(f"  {s:10s} n={v['n']:3d}  " + "  ".join(f"{k} {v[k]:.0f}" for k in ("pre", "forward", "boxes", "group", "total")))
    out = save_result("phaseA_profile", {"env": env, "torch_threads": torch.get_num_threads(), "stages": stages,
                                         "layers": layers})
    print("->", out)


if __name__ == "__main__":
    main()
