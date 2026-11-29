"""Where does the time go inside Florence-2 captioning on CPU?

Hooks the vision tower, text encoder, decoder layers and output layer of the
baseline captioner and splits `caption.generate` time between them for one
batch of dev-screen icon boxes.

    python experiments/icon_captioner/profile_florence.py --icons 128 --repeats 3
"""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from fastparse.components.omniparser_v2 import Florence2Captioner, YoloDetector
from fastparse.eval.data import load_samples
from fastparse.timing import StageTimer


def pick_boxes(n: int):
    """First dev screen with >= n boxes, else the busiest screen's first n."""
    det, best = YoloDetector(device="cpu"), None
    for s in load_samples("dev"):
        img = np.asarray(s.load_image())
        boxes = det.detect(img, StageTimer()).boxes
        if best is None or len(boxes) > len(best[1]):
            best = (img, boxes)
        if len(boxes) >= n:
            break
    return best[0], best[1][:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--icons", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/icon_captioner/florence_profile_cpu.json")
    args = ap.parse_args()

    image, boxes = pick_boxes(args.icons)
    cap = Florence2Captioner(device="cpu", resize_crops=False)
    lm = cap.model.language_model
    parts = {"vision_tower": [], "text_encoder": [lm.model.encoder],
             "decoder_layers": list(lm.model.decoder.layers), "output_layer": [lm.lm_head]}
    acc = dict.fromkeys(parts, 0.0)
    starts, steps = {}, [0]

    def time_into(mod, store, key):
        """Add this module's forward wall time (ms) to store[key]. Hooks return None, so outputs are untouched."""
        mod.register_forward_pre_hook(lambda m, a: starts.__setitem__(id(m), time.perf_counter()))
        mod.register_forward_hook(lambda m, a, o: store.__setitem__(
            key, store.get(key, 0.0) + (time.perf_counter() - starts[id(m)]) * 1e3))

    for key, mods in parts.items():
        for m in mods:
            time_into(m, acc, key)
    # Florence-2 calls vision_tower.forward_features_unpool, never vision_tower.forward, so time that.
    tower = cap.model.vision_tower
    unpool = tower.forward_features_unpool

    def timed_unpool(*a, **kw):
        t0 = time.perf_counter()
        out = unpool(*a, **kw)
        acc["vision_tower"] += (time.perf_counter() - t0) * 1e3
        return out

    tower.forward_features_unpool = timed_unpool
    lm.model.decoder.layers[0].register_forward_hook(lambda *a: steps.__setitem__(0, steps[0] + 1))

    # Inside the tower: patch-embed convs and blocks per stage, plus the op types inside each block.
    ops = {"window_attn": "spatial_attention", "channel_attn": "channel_attention", "ffn": "mlp",
           "conv1": "depthwise_conv_pos", "conv2": "depthwise_conv_pos"}
    stage_ms, op_ms, shapes = {}, {}, {}
    for name, mod in tower.named_modules():
        n = name.split(".")
        if n[0] == "convs" and len(n) == 2:
            time_into(mod, stage_ms, (int(n[1]), "patch_embed"))
            mod.register_forward_hook(lambda m, a, o, i=int(n[1]): shapes.__setitem__(i, (*o[1], o[0].shape[-1])))
        elif n[0] == "blocks" and len(n) == 2:
            time_into(mod, stage_ms, (int(n[1]), "blocks"))
        elif n[0] == "blocks" and len(n) == 5 and n[-1] in ops:
            time_into(mod, op_ms, (int(n[1]), ops[n[-1]]))
    # After the tower: how many image tokens reach the text encoder.
    seen = {}
    cap.model.image_proj_norm.register_forward_hook(lambda m, a, o: seen.__setitem__("image_tokens", o.shape[1]))
    lm.model.encoder.register_forward_pre_hook(
        lambda m, a, kw: seen.__setitem__("encoder_tokens", kw["inputs_embeds"].shape[1]), with_kwargs=True)

    cap.caption(image, boxes, StageTimer())  # warm-up
    runs = []
    for _ in range(args.repeats):
        acc.update(dict.fromkeys(acc, 0.0))
        stage_ms.clear(), op_ms.clear()
        steps[0], timer = 0, StageTimer()
        cap.caption(image, boxes, timer)
        runs.append({"total": timer.ms["caption.generate"], **acc, "steps": steps[0],
                     "stage": dict(stage_ms), "ops": dict(op_ms)})
    r = sorted(runs, key=lambda x: x["total"])[len(runs) // 2]  # median repeat

    rows = {k: r[k] for k in parts}
    rows["other_generate_overhead"] = r["total"] - sum(rows.values())
    vt = r["vision_tower"]
    ws = tower.blocks[0][0].spatial_block.window_attn.fn.window_size
    npar = lambda *ms: sum(p.numel() for m in ms for p in m.parameters())
    stages = []
    for i in range(4):
        H, W, C = shapes[i]
        Hp, Wp = -(-H // ws) * ws, -(-W // ws) * ws
        pe, bl = r["stage"][(i, "patch_embed")], r["stage"][(i, "blocks")]
        stages.append({"stage": i, "feature_map": f"{H}x{W}", "channels": C, "blocks": len(tower.blocks[i]),
                       "window_size": ws, "real_tokens": H * W, "padded_tokens": Hp * Wp,
                       "pad_share": 1 - H * W / (Hp * Wp), "patch_embed_ms": pe, "patch_embed_share": pe / vt,
                       "blocks_ms": bl, "blocks_share": bl / vt, "params": npar(tower.convs[i], tower.blocks[i])})
    op_tot, by_stage = {}, {}
    for (i, op), v in r["ops"].items():
        by_stage.setdefault(i, {})[op] = v
        op_tot[op] = op_tot.get(op, 0.0) + v
    op_tot["patch_embed"] = sum(r["stage"][(i, "patch_embed")] for i in range(4))
    op_tot["other"] = vt - sum(op_tot.values())
    breakdown = {"stages": stages, "ops": {k: {"ms": v, "share": v / vt} for k, v in op_tot.items()},
                 "block_ops_ms_by_stage": {str(i): v for i, v in sorted(by_stage.items())},
                 "tower_params": npar(tower), "model_params": npar(cap.model),
                 "image_feature_source": cap.model.image_feature_source, **seen}
    out = {"generate_total_ms": r["total"],
           **{k: {"ms": v, "share": v / r["total"]} for k, v in rows.items()},
           "decode_steps": r["steps"], "vision_tower_breakdown": breakdown, "icons": len(boxes), "batch_size": cap.batch_size,
           "repeat_generate_ms": [x["total"] for x in runs], "torch": torch.__version__,
           "torch_threads": torch.get_num_threads(), "platform": platform.platform()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"{'part':<26}{'ms':>10}{'share':>8}")
    for k, v in rows.items():
        print(f"{k:<26}{v:>10.1f}{v / r['total']:>8.1%}")
    print(f"{'generate total':<26}{r['total']:>10.1f}\nsteps={r['steps']} icons={len(boxes)} threads={torch.get_num_threads()}")
    print(f"\nvision tower {vt:.1f} ms; params {npar(tower) / 1e6:.1f}M of {npar(cap.model) / 1e6:.1f}M; "
          f"image tokens {seen['image_tokens']}, encoder tokens {seen['encoder_tokens']}")
    print(f"{'stage':<7}{'map':>7}{'C':>6}{'blk':>4}{'real/padded':>13}{'embed ms':>10}{'blocks ms':>11}{'share':>8}{'params M':>10}")
    for g in stages:
        print(f"{g['stage']:<7}{g['feature_map']:>7}{g['channels']:>6}{g['blocks']:>4}"
              f"{str(g['real_tokens']) + '/' + str(g['padded_tokens']):>13}{g['patch_embed_ms']:>10.1f}"
              f"{g['blocks_ms']:>11.1f}{g['patch_embed_share'] + g['blocks_share']:>8.1%}{g['params'] / 1e6:>10.2f}")
    for i, v in sorted(by_stage.items()):
        print(f"stage {i} block ops ms: " + ", ".join(f"{k} {x:.1f}" for k, x in v.items()))
    for k, v in breakdown["ops"].items():
        print(f"{k:<26}{v['ms']:>10.1f}{v['share']:>8.1%}")


if __name__ == "__main__":
    main()
