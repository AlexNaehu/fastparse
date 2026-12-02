"""Phase C: structured channel pruning of EasyOCR's CRAFT (PLAN.md §7). Adapted from YOLO-prune/prune.py.

    .venv/bin/python experiments/CRAFT-prune/prune.py check                    # pipeline checks
    .venv/bin/python experiments/CRAFT-prune/prune.py costs                    # ORT INT8 per-layer cost table
    .venv/bin/python experiments/CRAFT-prune/prune.py run --method wanda_sp --flops-cut 0.5

Pipeline: baseline CRAFT (FP32) wrapped as CraftMap (map output only) -> Torch-Pruning dependency graph -> channel
scores normalized per group by the group mean ("mean" normalizer, so scores stay positive) -> optionally divided by
the group's per-channel latency cost (measured ONNX Runtime INT8 time per conv, PLAN §3; greedy importance-per-ms,
as in HALP, Shen et al. 2022) -> global ranking with a per-layer floor -> channel ratio found by bisection to hit a
FLOP target -> FLAP bias compensation (all methods; matters for the BN-free fc6, fc7 and conv_cls) -> BatchNorm
recalibration on calib_prune -> whole module saved to weights/craft_prune/<name>/model.pt.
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
from common import RESULTS, WEIGHTS, load_craft, load_list, load_rgb, preprocess  # noqa: E402

from fastparse import paths  # noqa: E402

EXAMPLE_HW = (256, 384)        # tracing input; channel structure does not depend on resolution
FLOPS_HW = (544, 960)          # FLOP counting during bisection (ratios equal those at full size)
REPORT_HW = (1088, 1920)       # reported GMACs
MAX_PRUNING_RATIO = 0.75       # per-layer floor: every layer keeps >= 25% of its channels
ROUND_TO = 8
METHODS = ("magnitude", "wanda_sp", "random")
ACT_STATS = paths.DATA / "screens" / "yolo_prune" / "_cache" / "craft_act_stats.pt"
COSTS = RESULTS / "layer_cost_ort_int8.json"


# --------------------------------------------------------------------------- model, graph, measurements

def load_base():
    from fastparse.components.craft_onnx import CraftMap

    return CraftMap(load_craft()).eval()


def example_input(hw=EXAMPLE_HW):
    return torch.rand(1, 3, *hw)


def protected_layers(net, head: bool = False):
    """Output channels never pruned: the final 2-channel conv (region, affinity); with head=True every conv_cls conv.
    The head has no BatchNorm, so recalibration can't repair it, and pruning it to the floor killed or squashed the
    map in every Phase C model (magnitude_50/75: all 8 channels after conv_cls.4 dead -> constant map) while saving
    only ~1.6% of MACs."""
    if head:
        return [m for m in net.net.conv_cls if isinstance(m, nn.Conv2d)]
    return [net.net.conv_cls[-1]]


def build_graph(net):
    import torch_pruning as tp

    return tp.DependencyGraph().build_dependency(net, example_inputs=example_input(), verbose=False)


def gmacs(net, hw=FLOPS_HW) -> float:
    import torch_pruning as tp

    macs, _ = tp.utils.count_ops_and_params(net, example_input(hw))
    return macs / 1e9


def n_params(net) -> int:
    return sum(p.numel() for p in net.parameters())


def module_key(name: str) -> str:
    """CraftMap module name -> CRAFT module name used in the cost table ('net.basenet.slice1.3' -> 'basenet.slice1.3')."""
    return name[4:] if name.startswith("net.") else name


def bn_after(net) -> dict:
    """conv module name -> the BatchNorm right after it in its Sequential (None for fc6, fc7, conv_cls)."""
    out = {}
    for pname, mod in net.named_modules():
        if isinstance(mod, nn.Sequential):
            kids = list(mod.named_children())
            for i, (cname, c) in enumerate(kids):
                if isinstance(c, nn.Conv2d):
                    nxt = kids[i + 1][1] if i + 1 < len(kids) else None
                    out[f"{pname}.{cname}" if pname else cname] = nxt if isinstance(nxt, nn.BatchNorm2d) else None
    return out


# --------------------------------------------------------------------------- latency cost table

def onnx_module(node: str) -> str | None:
    """'/net/basenet/slice1/slice1.3/Conv_token_9' -> 'basenet.slice1.3'."""
    segs = [s for s in node.split("/") if s]
    if len(segs) < 3 or segs[0] != "net":
        return None
    segs = segs[1:-1]
    name, last = segs[0], segs[0]
    for s in segs[1:]:
        name = name + s[len(last):] if s.startswith(last + ".") else name + "." + s
        last = s
    return name


def cost_table(model=WEIGHTS / "onnx" / "baseline" / "int8.onnx", refresh=False) -> dict:
    """Median ORT kernel time (ms) per CRAFT conv, summed over a 1440x2560 and a 1088x1920 held-out screen, including
    the conv's own quantize/dequantize nodes. This is what removing all of a conv's work would save."""
    import collections

    import onnxruntime as ort

    if COSTS.exists() and not refresh:
        return json.loads(COSTS.read_text())
    want, xs = {(1440, 2560), (1088, 1920)}, {}
    for r in load_list("heldout"):
        x, _ = preprocess(load_rgb(r))
        if tuple(x.shape[2:]) in want and tuple(x.shape[2:]) not in xs:
            xs[tuple(x.shape[2:])] = x
        if len(xs) == len(want):
            break
    per_conv = collections.defaultdict(float)
    other = 0.0
    for shape, x in xs.items():
        so = ort.SessionOptions()
        so.enable_profiling = True
        so.profile_file_prefix = str(RESULTS / "_ort_profile")
        s = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
        for _ in range(4):
            s.run(None, {"x": x})
        f = Path(s.end_profiling())
        acc = collections.defaultdict(list)
        for e in json.loads(f.read_text()):
            if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
                acc[e["name"][: -len("_kernel_time")]].append(e["dur"])
        f.unlink()
        for node, durs in acc.items():
            ms = sorted(durs)[len(durs) // 2] / 1000
            mod = onnx_module(node)
            if mod:
                per_conv[mod] += ms
            else:
                other += ms
    total = sum(per_conv.values()) + other
    res = {"model": str(model), "shapes": [list(s) for s in xs], "ms": dict(per_conv), "other_ms": other,
           "covered": sum(per_conv.values()) / total}
    COSTS.parent.mkdir(parents=True, exist_ok=True)
    COSTS.write_text(json.dumps(res, indent=1))
    return res


# --------------------------------------------------------------------------- scoring

@torch.no_grad()
def activation_stats(net, n_images: int = 256, device: str = "mps", cache=ACT_STATS) -> dict:
    """Per INPUT channel of every Conv2d: mean, RMS and variance of the activations it reads over all pixels of the
    calib_prune images at the deployed preprocessing (canvas 2560). Keyed by CraftMap module name."""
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
    rows = load_list("calib_prune")[:n_images]
    for i, r in enumerate(rows):
        m(torch.from_numpy(preprocess(load_rgb(r))[0]).to(device))
        if (i + 1) % 64 == 0:
            print(f"  activation stats {i + 1}/{len(rows)}", flush=True)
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
    import torch_pruning as tp

    if fn == tp.prune_conv_in_channels and layer.groups == 1:
        return layer.weight.data.transpose(0, 1).flatten(1)[idxs]
    return None


class ActivationImportance:
    """wanda_sp: S_j = sum over consumer convs c of RMS(X_j) * sum |W_c[:, j]| (FLAP paper Eq. 7), as in YOLO-prune;
    here normalized by the group mean so scores stay positive for latency weighting."""

    def __init__(self, stats: dict, names: dict):
        import torch_pruning as tp

        self.stats, self.names = stats, names
        self._helper = tp.importance.GroupMagnitudeImportance(group_reduction="sum", normalizer="mean")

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
            imps.append((st["rms"][idxs] * w.abs().sum(1).cpu()).float())
            root.append(group[i].root_idxs)
        if not imps:
            return None
        return self._helper._normalize(self._helper._reduce(imps, root), "mean")


class LatencyWeighted:
    """Divides a group's channel scores by the latency one of its channels costs: for every conv in the group,
    (that conv's measured ms) / (its channel count along the pruned dimension). Removing the lowest score per ms
    first is the greedy solution of 'keep the most importance within a latency budget' (HALP)."""

    def __init__(self, base, costs: dict, names: dict):
        self.base, self.costs, self.names = base, costs, names

    def group_cost(self, group) -> float:
        import torch_pruning as tp

        c = 0.0
        for dep, _ in group:
            layer, fn = dep.layer, dep.pruning_fn
            if not isinstance(layer, nn.Conv2d):
                continue
            ms = self.costs.get(module_key(self.names[layer]), 0.0)
            if fn == tp.prune_conv_out_channels:
                c += ms / layer.out_channels
            elif fn == tp.prune_conv_in_channels:
                c += ms / layer.in_channels
        return c

    def __call__(self, group):
        s = self.base(group)
        if s is None:
            return None
        return s / max(self.group_cost(group), 1e-9)


class FloorGuard:
    """Enforces the per-layer floor inside the scores. Torch-Pruning checks max_pruning_ratio only before a step,
    so one-shot global pruning can strip a layer far below it; and when every channel of a group falls under the
    global threshold, check_pruning_group refuses to empty the layer and the whole group is silently skipped
    (Phase C finding: latency weighting pushed whole conv1 groups under the threshold, so they were never pruned
    and the FLOP bisection went non-monotonic). The top ceil8(25%) channels of each group get a score that can't
    be under the threshold; a multiple of ROUND_TO so Torch-Pruning's rounding can't cut into them."""

    def __init__(self, base):
        self.base = base

    def __call__(self, group):
        import math

        s = self.base(group)
        if s is None:
            return None
        n = len(s)
        keep = min(n, max(ROUND_TO, math.ceil(n * (1 - MAX_PRUNING_RATIO) / ROUND_TO) * ROUND_TO))
        s = s.clone().float()
        s[torch.argsort(s, descending=True)[:keep]] = 1e9
        return s


def make_importance(method: str, net, stats=None, weighted: bool = True):
    return FloorGuard(_make_importance(method, net, stats, weighted))


def _make_importance(method: str, net, stats=None, weighted: bool = True):
    import torch_pruning as tp

    names = {m: n for n, m in net.named_modules()}
    if method == "random":
        return tp.importance.RandomImportance()
    if method == "magnitude":
        imp = tp.importance.GroupMagnitudeImportance(p=2, normalizer="mean")
    elif method == "wanda_sp":
        imp = ActivationImportance(stats, names)
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    return LatencyWeighted(imp, cost_table()["ms"], names) if weighted else imp


# --------------------------------------------------------------------------- pruning

@torch.no_grad()
def _compensate(group, names, stats, base_mods, bn_of, alive):
    """FLAP bias compensation (as YOLO-prune): each conv reading a removed channel j gets
    b_o += sum_j sum_kernel W[o, j] * mean(X_j). Folded into the following BatchNorm's running_mean when there is
    one (recalibration then resets it anyway), else into the conv's own bias (fc6, fc7, conv_cls, upconv convs
    feeding a BN are covered by recalibration)."""
    import torch_pruning as tp

    for dep, idxs in group:
        layer, fn = dep.layer, dep.pruning_fn
        if not (isinstance(layer, nn.Conv2d) and fn == tp.prune_conv_in_channels and layer.groups == 1):
            continue
        name = names[layer]
        pos = alive.setdefault(name, list(range(base_mods[name].in_channels)))
        orig = [pos[i] for i in idxs]
        mean = stats[name]["mean"][orig].to(layer.weight.dtype)
        b = (layer.weight.data[:, idxs].sum((2, 3)) * mean[None, :]).sum(1)
        bn = bn_of.get(name)
        if bn is not None:
            bn.running_mean.data -= b
        elif layer.bias is not None:
            layer.bias.data += b
        drop = set(idxs)
        alive[name] = [p for k, p in enumerate(pos) if k not in drop]


def prune_ratio(net, method: str, ratio: float, stats=None, weighted=True, compensate=False, protect_head=False):
    import torch_pruning as tp

    m = copy.deepcopy(net)
    if ratio <= 0:
        return m
    torch.manual_seed(0)
    pruner = tp.pruner.BasePruner(m, example_input(), importance=make_importance(method, m, stats, weighted),
                                  global_pruning=True, pruning_ratio=ratio, max_pruning_ratio=MAX_PRUNING_RATIO,
                                  ignored_layers=protected_layers(m, protect_head), round_to=ROUND_TO)
    if not compensate:
        pruner.step()
        return m
    names = {mod: n for n, mod in m.named_modules()}
    base_mods = dict(net.named_modules())
    bn_of = bn_after(m)
    alive = {}
    for g in pruner.step(interactive=True):
        _compensate(g, names, stats, base_mods, bn_of, alive)
        g.prune()
    return m


def prune_to_flops(net, method, flops_cut, stats=None, weighted=True, compensate=True, tol=0.01, protect_head=False):
    base = gmacs(net)
    target = base * (1 - flops_cut)
    lo, hi, best = 0.0, MAX_PRUNING_RATIO, None
    for _ in range(14):
        mid = (lo + hi) / 2
        m = prune_ratio(net, method, mid, stats, weighted, protect_head=protect_head)
        g = gmacs(m)
        if best is None or abs(g - target) < abs(best[2] - target):
            best = (m, mid, g)
        if abs(g - target) / base <= tol:
            break
        lo, hi = (mid, hi) if g > target else (lo, mid)
    m, ratio, g = best
    if compensate:
        m = prune_ratio(net, method, ratio, stats, weighted, compensate=True, protect_head=protect_head)
    return m, {"method": method, "latency_weighted": weighted, "compensated": compensate, "protect_head": protect_head,
               "flops_cut_target": flops_cut, "channel_ratio": round(ratio, 4),
               "gmacs_1088x1920": round(gmacs(m, REPORT_HW), 1), "gmacs_baseline_1088x1920": round(gmacs(net, REPORT_HW), 1),
               "flops_cut": round(1 - g / base, 4), "params": n_params(m), "params_baseline": n_params(net)}


@torch.no_grad()
def recalibrate_bn(net, n_images: int = 256, device: str = "mps"):
    """Re-estimate every BatchNorm's running statistics on calib_prune (no weights change), then restore momentum
    (YOLO-prune Phase H: leaving it at None leaks memory on MPS and breaks later training)."""
    m = copy.deepcopy(net).to(device)
    bns = [mod for mod in m.modules() if isinstance(mod, nn.BatchNorm2d)]
    momentum = {mod: mod.momentum for mod in bns}
    for mod in bns:
        mod.reset_running_stats()
        mod.momentum = None
    m.train()
    for r in load_list("calib_prune")[:n_images]:
        m(torch.from_numpy(preprocess(load_rgb(r))[0]).to(device))
    for mod in bns:
        mod.momentum = momentum[mod]
    return m.cpu().eval()


def kept_by_layer(pruned, base) -> dict:
    pm = dict(pruned.named_modules())
    return {module_key(n): f"{pm[n].out_channels}/{mod.out_channels}" for n, mod in base.named_modules()
            if isinstance(mod, nn.Conv2d)}


def save(net, name: str, meta: dict) -> Path:
    out = WEIGHTS / name / "model.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    m = copy.deepcopy(net).float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    torch.save(m, out)
    (out.parent / "pruning.json").write_text(json.dumps({**meta, "date": dt.datetime.now().isoformat()}, indent=1))
    return out


def build(name, method, cut, stats, weighted=True, compensate=True, recalibrate=True, protect_head=False):
    """Prune -> (compensate) -> recalibrate -> save. Returns (path, meta)."""
    out = WEIGHTS / name / "model.pt"
    if out.exists():
        return out, json.loads((out.parent / "pruning.json").read_text())
    base = load_base()
    m, meta = prune_to_flops(base, method, cut, stats, weighted, compensate, protect_head=protect_head)
    meta["kept_by_layer"] = kept_by_layer(m, base)
    if recalibrate:
        m = recalibrate_bn(m)
    meta["bn_recalibrated"] = recalibrate
    return save(m, name, meta), meta


# --------------------------------------------------------------------------- checks

def check():
    import torch_pruning as tp

    torch.manual_seed(0)
    net = load_base()
    x = torch.from_numpy(preprocess(load_rgb(load_list("heldout")[0]))[0])
    with torch.no_grad():
        ref = net(x)
    DG = build_graph(net)
    groups = list(DG.get_all_groups(ignored_layers=protected_layers(net), root_module_types=[nn.Conv2d]))
    print(f"[1] dependency graph: {len(groups)} prunable channel groups")
    names = {m: k for k, m in net.named_modules()}
    for g in groups:
        convs = [f"{module_key(names[dep.layer])}:{dep.pruning_fn.__name__.replace('prune_conv_', '')}"
                 for dep, _ in g if isinstance(dep.layer, nn.Conv2d)]
        print("    " + ", ".join(convs))
    m0 = prune_ratio(net, "magnitude", 0.0)
    with torch.no_grad():
        d0 = float((m0(x) - ref).abs().max())
    print(f"[2] 0% prune: max |map difference| = {d0:.1e}")
    c = cost_table()
    print(f"[3] cost table: {len(c['ms'])} convs, {c['covered']:.1%} of ORT INT8 kernel time attributed; "
          f"top: " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(c['ms'].items(), key=lambda t: -t[1])[:4]))
    for weighted in (False, True):
        m, meta = prune_to_flops(net, "magnitude", 0.5, weighted=weighted, compensate=False)
        with torch.no_grad():
            out = m(x)
        print(f"[4] magnitude 50% weighted={weighted}: ratio {meta['channel_ratio']}, GMACs {meta['gmacs_1088x1920']} "
              f"(base {meta['gmacs_baseline_1088x1920']}), params {meta['params']/1e6:.2f}M, map shape "
              f"{'OK' if out.shape == ref.shape else 'WRONG'}")
        kept = kept_by_layer(m, net)
        print("    kept: " + ", ".join(f"{k.split('.')[-1] if 'slice' in k else k}={v}" for k, v in kept.items()))
    p = save(m, "check_magnitude50", meta)
    from fastparse.components.craft_onnx import _TorchNet

    t = _TorchNet(p)
    with torch.no_grad():
        print(f"[5] saved {p.relative_to(paths.ROOT)} ({p.stat().st_size / 1e6:.1f} MB), reloaded: map "
              f"{tuple(t(x)[0].shape)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "costs", "stats", "run"])
    ap.add_argument("--method", default="wanda_sp", choices=METHODS)
    ap.add_argument("--flops-cut", type=float, default=0.5)
    ap.add_argument("--unweighted", action="store_true")
    a = ap.parse_args()
    if a.cmd == "check":
        check()
    elif a.cmd == "costs":
        print(json.dumps(cost_table(refresh=True), indent=1))
    elif a.cmd == "stats":
        s = activation_stats(load_base())
        print(f"activation stats for {len(s)} convs -> {ACT_STATS}")
    else:
        stats = activation_stats(load_base())
        name = f"{a.method}_{int(round(a.flops_cut * 100))}" + ("_unw" if a.unweighted else "")
        print(build(name, a.method, a.flops_cut, stats, weighted=not a.unweighted))
