"""Phase E: recover a pruned CRAFT by distilling the unpruned CRAFT's region/affinity maps (PLAN.md §7.3).

    .venv/bin/python experiments/CRAFT-prune/finetune.py --student weights/craft_prune/wanda_sp_50_unw/model.pt \
        --name wanda_sp_50_unw_ft [--epochs 10 --batch 8 --crop 768 --lr 1e-4]
    .venv/bin/python experiments/CRAFT-prune/finetune.py --sanity       # student = teacher: loss must be ~0
    .venv/bin/python experiments/CRAFT-prune/finetune.py --student ... --name smoke --max-steps 20

Teacher (frozen unpruned CRAFT) and student (pruned, compensated, BN-recalibrated) see the same augmented crop; the
teacher runs live (not cached maps as PLAN §0d first said), so augmentation needs no bookkeeping.
Data (train list, never held-out/test): each screenshot is resized exactly as EasyOCR does at deployment (long side
<= 2560), then scale-jittered x[0.5, 1.0] (so the student also works at smaller canvases), a random crop x crop px
(padded with black, like EasyOCR's own padding to a multiple of 32), mild brightness/contrast; no flips or rotation.
Loss, per image and per map (region, affinity): squared error, with every pixel where the teacher > 0.1 counted
("text") plus the 3x as many hardest other pixels (online hard-negative mining, as CRAFT's own training), averaged.
Each epoch: EMA weights saved whole (weights/craft_prune/<name>/epochNN/model.pt) and scored on 40 held-out and 40
train-slice screens at full resolution: map correlation with the teacher and box agreement with the baseline finder
(same EasyOCR post-processing and thresholds). Log: results/craft_prune/finetune_<name>.jsonl
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, WEIGHTS, group, load_list, load_rgb, postprocess, preprocess  # noqa: E402

from fastparse import paths  # noqa: E402

TEXT_T = 0.1      # teacher value above which a pixel counts as text
NEG_RATIO = 3     # hard negatives per text pixel
MIN_NEG = 1000    # hard negatives per image when it has no text


# --------------------------------------------------------------------------- data

class Crops(torch.utils.data.Dataset):
    def __init__(self, rows, crop=768, seed=0):
        self.rows, self.crop, self.seed = rows, crop, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import cv2
        from easyocr.imgproc import normalizeMeanVariance, resize_aspect_ratio

        rng = random.Random()
        rgb = np.asarray(load_rgb(self.rows[i]))
        img, _, _ = resize_aspect_ratio(rgb, 2560, interpolation=cv2.INTER_LINEAR, mag_ratio=1.0)
        s = rng.uniform(0.5, 1.0)
        if s < 0.999:
            img = cv2.resize(img, (max(32, int(img.shape[1] * s)), max(32, int(img.shape[0] * s))),
                             interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32)
        img = np.clip((img - img.mean()) * rng.uniform(0.85, 1.15) + img.mean() * rng.uniform(0.9, 1.1), 0, 255)
        x = normalizeMeanVariance(img)  # HWC float32
        c = self.crop
        out = np.broadcast_to(normalizeMeanVariance(np.zeros((1, 1, 3), np.float32)), (c, c, 3)).copy()  # black
        h, w = x.shape[:2]
        y0 = rng.randint(0, max(0, h - c)) // 2 * 2
        x0 = rng.randint(0, max(0, w - c)) // 2 * 2
        patch = x[y0:y0 + c, x0:x0 + c]
        out[: patch.shape[0], : patch.shape[1]] = patch
        return torch.from_numpy(out.transpose(2, 0, 1).copy())


# --------------------------------------------------------------------------- loss

def distill_loss(s_map, t_map):
    """s_map, t_map: [B, H, W, 2] (region, affinity). Mean over the batch and both maps of the per-image OHEM MSE."""
    err = (s_map - t_map) ** 2
    total, parts = 0.0, {}
    for c, name in ((0, "region"), (1, "affinity")):
        losses = []
        for b in range(err.shape[0]):
            e, t = err[b, ..., c].flatten(), t_map[b, ..., c].flatten()
            pos = t > TEXT_T
            n_pos = int(pos.sum())
            neg = e[~pos]
            k = min(neg.numel(), max(NEG_RATIO * n_pos, MIN_NEG))
            hard = torch.topk(neg, k).values.sum() if k else e.new_zeros(())
            losses.append((e[pos].sum() + hard) / max(n_pos + k, 1))
        lc = torch.stack(losses).mean()
        total = total + lc
        parts[name] = float(lc.detach())
    return total, parts


# --------------------------------------------------------------------------- model helpers

def load_student(path, device):
    m = torch.load(path, map_location="cpu", weights_only=False).float().to(device)
    for p in m.parameters():
        p.requires_grad_(True)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d) and mod.momentum is None:
            mod.momentum = 0.1
    return m


def load_teacher(device):
    import prune as P

    t = P.load_base().to(device).eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


class EMA:
    def __init__(self, model, decay=0.999):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = self.decay * (1 - math.exp(-self.n / 2000))
        for e, v in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                e.copy_(v)


# --------------------------------------------------------------------------- per-epoch check

def baseline_box_cache(rows):
    sys.path.insert(0, str(Path(__file__).parent))
    from export import baseline_boxes

    return baseline_boxes(rows)


@torch.no_grad()
def quick_eval(model, teacher, rows, ref_boxes, device) -> dict:
    """Full-resolution maps on MPS -> EasyOCR's post-processing with the baseline thresholds -> boxes; agreement with
    the baseline finder's boxes, and median map correlation with the teacher."""
    from export import agreement

    from fastparse.components.ocr_parts import quads_to_norm_xyxy, xyxy_to_quad

    model.eval()
    boxes, corr = [], {"region": [], "affinity": []}
    for r in rows:
        rgb = load_rgb(r)
        x, ratio = preprocess(rgb)
        xt = torch.from_numpy(x).to(device)
        s = model(xt)[0].float().cpu().numpy()
        t = teacher(xt)[0].float().cpu().numpy()
        for c, n in ((0, "region"), (1, "affinity")):
            corr[n].append(float(np.corrcoef(s[..., c].ravel(), t[..., c].ravel())[0, 1]))
        h, f = group(postprocess(s, ratio))
        quads = [xyxy_to_quad(b[0], b[2], b[1], b[3]) for b in h] + list(f)
        boxes.append(quads_to_norm_xyxy(quads, rgb.shape[1], rgb.shape[0]))
    model.train()
    return {**agreement(ref_boxes, boxes), **{f"map_r_{k}": float(np.nanmedian(v)) for k, v in corr.items()}}


def save_module(m, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    c = copy.deepcopy(m).cpu().float().eval()
    for p in c.parameters():
        p.requires_grad_(False)
    torch.save(c, path)
    (path.parent / "meta.json").write_text(json.dumps(meta, indent=1))


# --------------------------------------------------------------------------- train

def train(args):
    dev = torch.device("mps")
    torch.manual_seed(args.seed); random.seed(args.seed)
    teacher = load_teacher(dev)
    student = load_student(args.student, dev).train()
    ema = EMA(student)
    rows = load_list("train")
    dl = torch.utils.data.DataLoader(Crops(rows, args.crop), batch_size=args.batch, shuffle=True,
                                     num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    steps = args.epochs * len(dl)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = min(300, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: (k + 1) / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, steps - warm))))
    held = load_list("heldout")[:: max(1, len(load_list("heldout")) // args.eval_n)][: args.eval_n]
    tslice = load_list("train_slice")[: args.eval_n]
    log = RESULTS / f"finetune_{args.name}.jsonl"
    meta = {"student": str(args.student), **{k: v for k, v in vars(args).items() if k != "student"}}
    if not args.max_steps:
        ref_held, ref_tr = baseline_box_cache(held), baseline_box_cache(tslice)
        with open(log, "a") as fh:
            fh.write(json.dumps({"start": meta, "train_images": len(rows), "steps": steps}) + "\n")
        e0 = quick_eval(student, teacher, held, ref_held, dev)
        with open(log, "a") as fh:
            fh.write(json.dumps({"epoch": 0, "heldout": e0}) + "\n")
        print(f"[epoch 0] held-out box recall {e0['ref_recall@0.5']:.3f} precision {e0['ref_precision@0.5']:.3f} "
              f"map r {e0['map_r_region']:.3f}/{e0['map_r_affinity']:.3f}", flush=True)
    step, t0 = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        run = {"loss": 0.0, "region": 0.0, "affinity": 0.0, "n": 0}
        for x in dl:
            x = x.to(dev, non_blocking=True)
            with torch.no_grad():
                t_map = teacher(x)
            loss, parts = distill_loss(student(x), t_map)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 10.0)
            opt.step(); sched.step(); ema.update(student)
            step += 1
            run["loss"] += float(loss.detach()); run["region"] += parts["region"]; run["affinity"] += parts["affinity"]
            run["n"] += 1
            if args.max_steps and step >= args.max_steps:
                print(f"[smoke] {step} steps OK, {(time.time() - t0) / step:.2f} s/step, loss {run['loss'] / run['n']:.4f} "
                      f"| mps {torch.mps.driver_allocated_memory() / 2**30:.1f} GB", flush=True)
                return
            if step % args.log_every == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {run['loss'] / run['n']:.5f} (region "
                      f"{run['region'] / run['n']:.5f}, affinity {run['affinity'] / run['n']:.5f}) lr "
                      f"{sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.2f} s/step", flush=True)
        ck = WEIGHTS / args.name / f"epoch{epoch:02d}" / "model.pt"
        save_module(ema.m, ck, {**meta, "epoch": epoch})
        gc.collect(); torch.mps.empty_cache()
        eh = quick_eval(ema.m, teacher, held, ref_held, dev)
        et = quick_eval(ema.m, teacher, tslice, ref_tr, dev)
        entry = {"epoch": epoch, "step": step, "loss": run["loss"] / run["n"], "region": run["region"] / run["n"],
                 "affinity": run["affinity"] / run["n"], "heldout": eh, "train_slice": et,
                 "minutes": round((time.time() - t0) / 60, 1), "checkpoint": str(ck)}
        with open(log, "a") as fh:
            fh.write(json.dumps(entry) + "\n")
        print(f"[epoch {epoch}] held-out box recall {eh['ref_recall@0.5']:.3f} precision {eh['ref_precision@0.5']:.3f} "
              f"map r {eh['map_r_region']:.3f}/{eh['map_r_affinity']:.3f} | train-slice recall "
              f"{et['ref_recall@0.5']:.3f} | {entry['minutes']} min", flush=True)
        gc.collect(); torch.mps.empty_cache()


def sanity():
    dev = torch.device("mps")
    t = load_teacher(dev)
    s = copy.deepcopy(t)
    x = torch.stack([Crops(load_list("train")[:4])[i] for i in range(4)]).to(dev)
    with torch.no_grad():
        loss, parts = distill_loss(s(x), t(x))
    print(f"[sanity] student = teacher: loss {float(loss):.2e} {parts}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-n", type=int, default=40)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    a = ap.parse_args()
    sanity() if a.sanity else train(a)
