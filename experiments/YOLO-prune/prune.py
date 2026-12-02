"""Phase E: structured channel pruning of OmniParser V2's YOLO11-m (PLAN.md §7).

    .venv/bin/python experiments/YOLO-prune/prune.py check                      # step-by-step pipeline checks
    .venv/bin/python experiments/YOLO-prune/prune.py run --method magnitude --flops-cut 0.5

Pipeline: baseline in FP32 -> every C3k2 split rewritten as two convs (identical outputs) -> Torch-Pruning
dependency graph -> channel-group scores, z-scored per group and ranked globally (adaptive allocation) with a
per-layer floor -> ratio found by bisection to hit a FLOP target -> pruned model saved as an Ultralytics
checkpoint that keeps imgsz=1280 (weights/yolo_prune/<name>/model.pt).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from common import BASELINE_WEIGHTS  # noqa: E402
from fastparse import paths  # noqa: E402
from fastparse.components.pruned_yolo import remove_splits  # noqa: E402

IMGSZ = 1280
EXAMPLE_HW = (160, 256)      # tracing input; channel structure does not depend on resolution
MAX_PRUNING_RATIO = 0.75     # per-layer floor: every layer keeps >= 25% of its channels
ROUND_TO = 8                 # channel counts stay multiples of 8 (fast CPU kernels)
OUT_DIR = paths.WEIGHTS / "yolo_prune"


# --------------------------------------------------------------------------- model, graph, measurements

def load_baseline(weights=BASELINE_WEIGHTS):
    """(Ultralytics YOLO wrapper, FP32 DetectionModel with gradients enabled and splits removed)."""
    from ultralytics import YOLO

    y = YOLO(str(weights))
    net = copy.deepcopy(y.model).float().eval()
    for p in net.parameters():
        p.requires_grad_(True)
    remove_splits(net)
    return y, net


def example_input():
    return torch.rand(1, 3, *EXAMPLE_HW)


def _out_transform(out):
    # eval-mode Detect returns (decoded predictions, raw maps); all raw maps feed the decoded tensor
    return out[0] if isinstance(out, (tuple, list)) else out


def protected_layers(net):
    """Layers whose OUTPUT channels are never pruned:
    - Detect's output convs (64 DFL box channels + 1 class channel per scale) and the DFL conv, so the student's
      raw outputs line up with the teacher's for distillation;
    - every conv inside C2PSA (layer 10): its attention reshapes channels into heads of fixed size.
    Their INPUT channels may still shrink when the layer feeding them is pruned."""
    from ultralytics.nn.modules import C2PSA, Detect

    det = next(m for m in net.model if isinstance(m, Detect))
    out = [seq[-1] for seq in det.cv2] + [seq[-1] for seq in det.cv3] + [det.dfl.conv]
    for m in net.model:
        if isinstance(m, C2PSA):
            out += [c for c in m.modules() if isinstance(c, nn.Conv2d)]
    return out


def build_graph(net):
    """Full dependency graph. Protection is applied when choosing groups, NOT here: passing ignored layers to
    build_dependency made the graph treat C2PSA as a pass-through and couple unrelated channels."""
    import torch_pruning as tp

    return tp.DependencyGraph().build_dependency(net, example_inputs=example_input(),
                                                 output_transform=_out_transform, verbose=False)


def raw_outputs(net, x):
    """Detect's raw per-scale maps [B, 64+nc, H, W] (what distillation compares)."""
    net.eval()
    with torch.no_grad():
        out = net(x)
    return out[1] if isinstance(out, (tuple, list)) and len(out) == 2 else out


def max_abs_diff(a, b):
    return max(float((u - v).abs().max()) for u, v in zip(a, b))


def gflops(net) -> float:
    from ultralytics.utils.torch_utils import get_flops

    return float(get_flops(net, IMGSZ))


def n_params(net) -> int:
    return sum(p.numel() for p in net.parameters())


# --------------------------------------------------------------------------- scoring and pruning

ACT_STATS = paths.DATA / "screens" / "yolo_prune" / "_cache" / "act_stats.pt"
METHODS = ("magnitude", "wanda_sp", "flap", "random")


@torch.no_grad()
def activation_stats(net, n_images: int = 256, device: str = "mps", cache=ACT_STATS) -> dict:
    """Per INPUT channel of every Conv2d: mean, mean of squares and variance of the activations it reads, over all
    pixels of the calibration images (calib_prune list). Keyed by module name; computed on the unpruned model.
    Per-image channel means are taken on the device in float32 and accumulated on the CPU in float64."""
    from common import load_list, load_rgb

    if cache is not None and Path(cache).exists():
        return torch.load(cache)
    m = copy.deepcopy(net).to(device).eval()
    acc = {}

    def hook(name):
        def f(mod, inp):
            x = inp[0]
            n = x.shape[0] * x.shape[2] * x.shape[3]
            s1 = x.mean((0, 2, 3)).cpu().double() * n
            s2 = x.pow(2).mean((0, 2, 3)).cpu().double() * n
            a = acc.setdefault(name, [0.0, 0.0, 0])
            a[0] = a[0] + s1; a[1] = a[1] + s2; a[2] += n
        return f

    hooks = [mod.register_forward_pre_hook(hook(n)) for n, mod in m.named_modules() if isinstance(mod, nn.Conv2d)]
    for r in load_list("calib_prune")[:n_images]:
        m(letterbox_tensor(load_rgb(r)).to(device))
    for h in hooks:
        h.remove()
    stats = {}
    for name, (s1, s2, n) in acc.items():
        mean, sq = s1 / n, s2 / n
        stats[name] = {"mean": mean.float(), "rms": sq.sqrt().float(), "var": (sq - mean ** 2).clamp(min=0).float()}
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        torch.save(stats, cache)
    return stats


def _consumer_weights(layer, fn, idxs):
    """For a conv that READS the group's channels: its weights for each of those input channels, flattened
    (all output channels x kernel). Depthwise convs appear with their output channels coupled to their inputs."""
    import torch_pruning as tp

    if fn == tp.prune_conv_in_channels and layer.groups == 1:
        return layer.weight.data.transpose(0, 1).flatten(1)[idxs]
    if fn == tp.prune_conv_out_channels and layer.groups == layer.in_channels == layer.out_channels:
        return layer.weight.data.flatten(1)[idxs]  # depthwise: input channel j only feeds filter j
    return None


class ActivationImportance:
    """Consumer-side channel scores, summed over every conv in the group that reads the channel, then z-scored
    within the group (normalizer 'gaussian', as for magnitude):
      wanda_sp:  S_j = sum_c  RMS(X_j) * sum |W_c[:, j]|      (FLAP paper Eq. 7, structured Wanda)
      flap:      S_j = sum_c  Var(X_j) * ||W_c[:, j]||_2^2     (FLAP paper Eq. 5, WIFV)
    X_j: activations of channel j as read by consumer c (calibration images, all pixels)."""

    def __init__(self, method: str, stats: dict, names: dict):
        import torch_pruning as tp

        self.method, self.stats, self.names = method, stats, names
        self._helper = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer="gaussian")

    @torch.no_grad()
    def __call__(self, group):
        imps, root = [], []
        for i, (dep, idxs) in enumerate(group):
            layer, fn = dep.layer, dep.pruning_fn
            if not isinstance(layer, nn.Conv2d):
                continue
            w = _consumer_weights(layer, fn, idxs)
            if w is None:
                continue
            st = self.stats[self.names[layer]]
            if self.method == "wanda_sp":
                local = st["rms"][idxs] * w.abs().sum(1).cpu()
            else:
                local = st["var"][idxs] * w.pow(2).sum(1).cpu()
            imps.append(local.float()); root.append(group[i].root_idxs)
        if not imps:
            return None
        return self._helper._normalize(self._helper._reduce(imps, root), "gaussian")


def make_importance(method: str, net=None, stats=None):
    """Channel-group importance. 'gaussian' = z-score within each group, so groups from different layers are
    comparable when ranked globally (adaptive per-layer ratios)."""
    import torch_pruning as tp

    if method == "magnitude":
        return tp.importance.GroupMagnitudeImportance(p=2, normalizer="gaussian")
    if method == "random":
        return tp.importance.RandomImportance()
    if method in ("wanda_sp", "flap"):
        return ActivationImportance(method, stats, {m: n for n, m in net.named_modules()})
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


@torch.no_grad()
def _compensate(group, names, stats, base_mods, alive):
    """FLAP bias compensation for one group, applied just before it is pruned: every conv that reads a removed
    channel j gets  b_o += sum_j sum_kernel W[o, j] * mean(X_j)  on its outputs, i.e. the removed channel is
    replaced by its average value. Folded into the following BatchNorm (running_mean -= b) or, for the head's
    output convs, into the conv bias. `alive` maps each consumer's current input positions to original ones."""
    import torch_pruning as tp

    for dep, idxs in group:
        layer, fn = dep.layer, dep.pruning_fn
        if not (isinstance(layer, nn.Conv2d) and fn == tp.prune_conv_in_channels and layer.groups == 1):
            continue
        name = names[layer]
        pos = alive.setdefault(name, list(range(base_mods[name].in_channels)))
        orig = [pos[i] for i in idxs]
        mean = stats[name]["mean"][orig].to(layer.weight.dtype)
        b = (layer.weight.data[:, idxs].sum((2, 3)) * mean[None, :]).sum(1)  # [out_channels]
        bn_name = name[: -len(".conv")] + ".bn" if name.endswith(".conv") else None
        bn = base_mods.get("__current__", {}).get(bn_name) if bn_name else None
        if bn is not None:
            bn.running_mean.data -= b
        elif layer.bias is not None:
            layer.bias.data += b
        drop = set(idxs)
        alive[name] = [p for k, p in enumerate(pos) if k not in drop]


def prune_ratio(net, method: str, ratio: float, stats=None, compensate: bool = False):
    """Prune a copy of net with a global channel ratio; returns the pruned copy. With compensate=True each group
    gets FLAP bias compensation right before it is pruned (needs activation stats)."""
    import torch_pruning as tp

    m = copy.deepcopy(net)
    if ratio <= 0:
        return m
    torch.manual_seed(0)
    pruner = tp.pruner.BasePruner(m, example_input(), importance=make_importance(method, m, stats),
                                  global_pruning=True, pruning_ratio=ratio, max_pruning_ratio=MAX_PRUNING_RATIO,
                                  ignored_layers=protected_layers(m), round_to=ROUND_TO,
                                  output_transform=_out_transform)
    if not compensate:
        pruner.step()
        return m
    names = {mod: n for n, mod in m.named_modules()}
    base_mods = dict(net.named_modules())
    base_mods["__current__"] = dict(m.named_modules())
    alive = {}
    for g in pruner.step(interactive=True):
        _compensate(g, names, stats, base_mods, alive)
        g.prune()
    return m


def prune_to_flops(net, method: str, flops_cut: float, stats=None, compensate: bool = False, tol: float = 0.01):
    """Bisection on the global channel ratio until GFLOPs are within tol of (1 - flops_cut) x baseline.
    Compensation does not change which channels go, so it is applied once at the chosen ratio."""
    base = gflops(net)
    target = base * (1 - flops_cut)
    lo, hi, best = 0.0, MAX_PRUNING_RATIO, None
    for _ in range(14):
        mid = (lo + hi) / 2
        m = prune_ratio(net, method, mid, stats)
        g = gflops(m)
        if best is None or abs(g - target) < abs(best[2] - target):
            best = (m, mid, g)
        if abs(g - target) / base <= tol:
            break
        lo, hi = (mid, hi) if g > target else (lo, mid)
    m, ratio, g = best
    if compensate:
        m = prune_ratio(net, method, ratio, stats, compensate=True)
    return m, {"method": method, "compensated": compensate, "flops_cut_target": flops_cut,
               "channel_ratio": round(ratio, 4), "gflops": round(g, 1), "gflops_baseline": round(base, 1),
               "flops_cut": round(1 - g / base, 4), "params": n_params(m), "params_baseline": n_params(net)}


def letterbox_tensor(img, long: int = IMGSZ):
    """RGB uint8 array -> [1, 3, H, W] float in [0, 1], long side = `long`, both sides multiples of 32
    (Ultralytics' rectangular inference shape)."""
    import numpy as np
    from PIL import Image

    h, w = img.shape[:2]
    s = long / max(h, w)
    nh, nw = int(round(h * s / 32) * 32), int(round(w * s / 32) * 32)
    return torch.from_numpy(np.array(Image.fromarray(img).resize((nw, nh)))).permute(2, 0, 1)[None].float() / 255


@torch.no_grad()
def recalibrate_bn(net, n_images: int = 256, device: str = "mps"):
    """Re-estimate every BatchNorm's running mean/variance on calibration images (no weights change).

    Pruning removes channels whose outputs are not zero (BN shift through SiLU), so every later BatchNorm sees
    inputs with a different mean and spread than its stored statistics assume; the mismatch compounds through
    the network and zero-shot outputs collapse (Phase E finding). Recalibration ("adaptive BN", EagleEye,
    Li et al. 2020) fixes the statistics using the calibration list (drawn from train, never held-out/test)."""
    from common import load_list, load_rgb

    m = copy.deepcopy(net).to(device)
    bns = [mod for mod in m.modules() if isinstance(mod, nn.BatchNorm2d)]
    momentum = {mod: mod.momentum for mod in bns}
    for mod in bns:
        mod.reset_running_stats()
        mod.momentum = None  # cumulative average over all calibration images
    m.train()
    for r in load_list("calib_prune")[:n_images]:
        m(letterbox_tensor(load_rgb(r)).to(device))
    # restore the training momentum (0.03): left at None, any later training would keep a cumulative average over
    # every batch since calibration, and on MPS it leaks ~45 MB of host memory per step (Phase H finding)
    for mod in bns:
        mod.momentum = momentum[mod]
    return m.cpu().eval()


def kept_fraction_by_layer(pruned, base) -> dict:
    """Share of output channels kept per top-level layer (adaptive allocation result)."""
    out = {}
    pm = dict(pruned.named_modules())
    for n, mod in base.named_modules():
        if isinstance(mod, nn.Conv2d) and n.count(".") >= 1:
            layer = n.split(".")[1]
            k, t = out.get(layer, (0, 0))
            out[layer] = (k + pm[n].out_channels, t + mod.out_channels)
    return {k: round(a / b, 3) for k, (a, b) in sorted(out.items(), key=lambda t: int(t[0]))}


def save_checkpoint(net, name: str, meta: dict, yolo) -> Path:
    """Ultralytics checkpoint (loads with YOLO(path) / YoloDetector); keeps the baseline's train args, so
    imgsz stays 1280. Stored in FP16 like the baseline checkpoint."""
    out = OUT_DIR / name / "model.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    m = copy.deepcopy(net).half().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    torch.save({"model": m, "train_args": dict(yolo.overrides), "date": dt.datetime.now().isoformat(),
                "pruning": meta}, out)
    (out.parent / "pruning.json").write_text(json.dumps(meta, indent=1))
    return out


# --------------------------------------------------------------------------- checks

def check():
    import torch_pruning as tp

    torch.manual_seed(0)
    yolo, net = load_baseline()
    x = torch.rand(1, 3, 800, 1280)
    orig = copy.deepcopy(yolo.model).float().eval()
    ref = raw_outputs(orig, x)

    d = max_abs_diff(ref, raw_outputs(net, x))
    print(f"[1] C3k2 splits rewritten as two convs: max |output difference| = {d:.1e}")

    DG = build_graph(net)
    groups = list(DG.get_all_groups(ignored_layers=protected_layers(net), root_module_types=[nn.Conv2d]))
    print(f"[2] dependency graph: {len(groups)} prunable channel groups")

    m0 = prune_ratio(net, "magnitude", 0.0)
    print(f"[3] 0% prune: max |output difference| = {max_abs_diff(ref, raw_outputs(m0, x)):.1e}")

    m1 = copy.deepcopy(net)
    names = {mod: n for n, mod in m1.named_modules()}
    before = {n: tuple(p.shape) for n, p in m1.named_parameters()}
    DG1 = build_graph(m1)
    target = dict(m1.named_modules())["model.2.cv1.conv"]
    g = DG1.get_pruning_group(target, tp.prune_conv_out_channels, idxs=list(range(8)))
    g.prune()
    changed = sorted(n for n, p in m1.named_parameters() if tuple(p.shape) != before[n])
    out = raw_outputs(m1, x)
    print(f"[4] pruned 8 channels of model.2.cv1 by hand: forward OK, output shapes "
          f"{'unchanged' if [o.shape for o in out] == [o.shape for o in ref] else 'CHANGED'}; changed params: {changed}")

    yolo2, base = load_baseline()
    for method in ("magnitude", "random"):
        m, meta = prune_to_flops(base, method, 0.5)
        same = [o.shape for o in raw_outputs(m, x)] == [o.shape for o in ref]
        print(f"[5] {method} @ 50% FLOPs: channel ratio {meta['channel_ratio']}, {meta['gflops']} GFLOPs "
              f"(baseline {meta['gflops_baseline']}), params {meta['params']/1e6:.2f}M "
              f"(baseline {meta['params_baseline']/1e6:.2f}M), head outputs {'match' if same else 'DIFFER'}")
        path = save_checkpoint(m, f"check_{method}50", meta, yolo2)
        from common import make_detector

        det = make_detector(path, device="cpu")
        print(f"    saved {path.relative_to(paths.ROOT)} ({path.stat().st_size/1e6:.1f} MB); "
              f"reloaded via YoloDetector: imgsz={det.imgsz}, class names={det.model.names}")


def check_scores():
    """Phase F checks: activation stats, Wanda-sp / FLAP scores, and that FLAP compensation reduces the output
    error of a pruned model when nothing else corrects it (no BN recalibration)."""
    import torch_pruning as tp

    _, base = load_baseline()
    stats = activation_stats(base)
    print(f"[F1] activation stats for {len(stats)} convs (calib_prune, 256 images)")
    DG = build_graph(base)
    names = {mod: n for n, mod in base.named_modules()}
    groups = list(DG.get_all_groups(ignored_layers=protected_layers(base), root_module_types=[nn.Conv2d]))
    for method in ("wanda_sp", "flap"):
        imp = make_importance(method, base, stats)
        scores = [imp(g) for g in groups]
        ok = [s for s in scores if s is not None]
        bad = sum(int(torch.isnan(s).any()) for s in ok)
        print(f"[F2] {method}: scored {len(ok)}/{len(groups)} groups, NaN groups: {bad}")
    x = letterbox_tensor(__import__("common").load_rgb(__import__("common").load_list("heldout")[300]))
    ref = raw_outputs(base, x)
    for ratio in (0.02, 0.05):
        errs = {}
        for comp in (False, True):
            m = prune_ratio(base, "flap", ratio, stats, compensate=comp)
            out = raw_outputs(m, x)
            errs[comp] = sum(float((o - r).abs().mean()) for o, r in zip(out, ref)) / len(ref)
            cls = torch.cat([o[:, 64:].flatten() for o in out]).sigmoid().max()
            errs[str(comp)] = float(cls)
        print(f"[F3] flap ratio {ratio}: mean |output error| without compensation {errs[False]:.3f}, with "
              f"{errs[True]:.3f}; class max {errs['False']:.3f} -> {errs['True']:.3f} (no BN recalibration)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "check-scores", "run"])
    ap.add_argument("--method", default="magnitude", choices=METHODS)
    ap.add_argument("--flops-cut", type=float, default=0.5)
    ap.add_argument("--compensate", action="store_true", help="FLAP bias compensation (any activation method)")
    a = ap.parse_args()
    if a.cmd == "check":
        check()
    elif a.cmd == "check-scores":
        check_scores()
    else:
        yolo, base = load_baseline()
        stats = activation_stats(base) if (a.method in ("wanda_sp", "flap") or a.compensate) else None
        m, meta = prune_to_flops(base, a.method, a.flops_cut, stats, compensate=a.compensate)
        meta["kept_by_layer"] = kept_fraction_by_layer(m, base)
        name = f"{a.method}_{int(round(a.flops_cut * 100))}" + ("_comp" if a.compensate else "")
        print(meta, "->", save_checkpoint(m, name + "_raw", meta, yolo))
        m = recalibrate_bn(m)
        print("BN recalibrated ->", save_checkpoint(m, name, {**meta, "bn_recalibrated": True}, yolo))
