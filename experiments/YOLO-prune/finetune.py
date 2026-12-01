"""Phase H: recover a pruned detector by distilling the unpruned baseline's outputs (PLAN.md §8.1).

    .venv/bin/python experiments/YOLO-prune/finetune.py --student weights/yolo_prune/flap_50_comp/model.pt \
        --name flap_50_comp_ft [--epochs 10 --batch 8 --lr 1e-4]
    .venv/bin/python experiments/YOLO-prune/finetune.py --sanity      # student = teacher: loss must be ~0

Teacher (frozen baseline) and student (pruned, BN-recalibrated) see the same augmented 1280x800 image. Their Detect
heads have identical raw output layouts (pruning never touches the head's output convs), so the loss compares them
grid point by grid point:
  class: binary KL between the teacher's and the student's class probability (0 when they agree)
  box:   KL between the teacher's and the student's 16-bin DFL distribution of each box edge, weighted by the
         teacher's class probability (box shape matters where the teacher sees an element)
both normalized by the sum of teacher class probabilities. Augmentation (deployment-plausible only): scale jitter,
window-sized crops, mild brightness/contrast/saturation. No flips, no mosaic, no rotation.
Each epoch: EMA weights saved as an Ultralytics checkpoint and scored for fidelity on held-out (and a train slice,
the over-fitting check). Log: results/yolo_prune/finetune_<name>.jsonl
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance

sys.path.insert(0, str(Path(__file__).parent))
import prune as P  # noqa: E402
from common import BASELINE_WEIGHTS, RESULTS, load_list, load_rgb  # noqa: E402
from fastparse import paths  # noqa: E402

CANVAS_W, CANVAS_H = 1280, 800  # 16:10, multiple of 32; 16:9 screens are padded to it
PAD = 114                        # Ultralytics' letterbox grey
REG_MAX = 16


# --------------------------------------------------------------------------- data

class Screens(torch.utils.data.Dataset):
    def __init__(self, rows, augment=True):
        self.rows, self.augment = rows, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = Image.open(paths.DATA / self.rows[i]["path"]).convert("RGB")
        rng = random.Random() if self.augment else random.Random(i)
        if self.augment and rng.random() < 0.5:  # window-sized crop keeping >= 60% of the area
            w, h = img.size
            a = rng.uniform(0.6, 1.0)
            cw, ch = int(w * math.sqrt(a)), int(h * math.sqrt(a))
            x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
            img = img.crop((x0, y0, x0 + cw, y0 + ch))
        w, h = img.size
        s = min(CANVAS_W / w, CANVAS_H / h) * (rng.uniform(0.5, 1.0) if self.augment else 1.0)  # scale jitter
        img = img.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BILINEAR)
        if self.augment:
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.15))
            img = ImageEnhance.Color(img).enhance(rng.uniform(0.8, 1.2))
        canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (PAD, PAD, PAD))
        ox = rng.randint(0, CANVAS_W - img.size[0]) if self.augment else (CANVAS_W - img.size[0]) // 2
        oy = rng.randint(0, CANVAS_H - img.size[1]) if self.augment else (CANVAS_H - img.size[1]) // 2
        canvas.paste(img, (ox, oy))
        return torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float() / 255


# --------------------------------------------------------------------------- loss

def split_maps(maps):
    """Raw Detect maps [B, 64+nc, H, W] x 3 scales -> box logits [B, N, 4, 16], class logits [B, N]."""
    flat = torch.cat([m.flatten(2) for m in maps], 2)  # [B, 65, N]
    box = flat[:, : 4 * REG_MAX].transpose(1, 2).reshape(flat.shape[0], -1, 4, REG_MAX)
    return box, flat[:, 4 * REG_MAX]


def distill_loss(s_maps, t_maps, box_weight=1.0):
    s_box, s_cls = split_maps(s_maps)
    t_box, t_cls = split_maps(t_maps)
    t_p = t_cls.sigmoid()
    norm = t_p.sum().clamp(min=1.0)
    # binary KL(t || s) = BCE(s_logit, t) - H(t): zero when the probabilities agree
    ent = F.binary_cross_entropy_with_logits(t_cls, t_p, reduction="none")
    cls = (F.binary_cross_entropy_with_logits(s_cls, t_p, reduction="none") - ent).sum() / norm
    kl = (F.softmax(t_box, -1) * (F.log_softmax(t_box, -1) - F.log_softmax(s_box, -1))).sum(-1).mean(-1)  # [B, N]
    box = (kl * t_p).sum() / norm
    return cls + box_weight * box, {"cls": float(cls.detach()), "box": float(box.detach())}


# --------------------------------------------------------------------------- model helpers

def load_net(weights, device):
    from ultralytics import YOLO

    y = YOLO(str(weights))
    net = copy.deepcopy(y.model).float().to(device)
    for p in net.parameters():
        p.requires_grad_(True)
    for m in net.modules():  # checkpoints from before the recalibrate_bn fix carry momentum=None (see prune.py)
        if isinstance(m, nn.BatchNorm2d) and m.momentum is None:
            m.momentum = 0.03
    return y, net


def head_maps(net, x):
    out = net(x)
    return out[1] if isinstance(out, (tuple, list)) and len(out) == 2 else out


class EMA:
    def __init__(self, model, decay=0.999):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = self.decay * (1 - math.exp(-self.n / 2000))  # Ultralytics-style warm-up of the decay
        for e, v in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                e.copy_(v)


# --------------------------------------------------------------------------- train

def fidelity_subprocess(ck, name, list_name, stride=1):
    """Score a checkpoint in a separate process, so the evaluator's memory is returned to the OS when it exits
    (in-process evaluation grew the training process by several GB per epoch)."""
    import subprocess
    code = ("import sys; sys.path.insert(0, 'experiments/YOLO-prune'); from common import load_list; "
            "from evaluate import run_fidelity; "
            f"run_fidelity({str(ck)!r}, {name!r}, device='mps', rows=load_list({list_name!r})[::{stride}])")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=paths.ROOT, stdout=subprocess.DEVNULL)
    return json.loads((RESULTS / f"fidelity_{name}.json").read_text())["fidelity"]


def train(args):
    dev = torch.device("mps")
    torch.manual_seed(args.seed); random.seed(args.seed)
    _, teacher = load_net(BASELINE_WEIGHTS, dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    yolo, student = load_net(args.student, dev)
    student.train()
    if args.freeze_bn:
        for m in student.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    ema = EMA(student)
    rows = load_list("train")
    dl = torch.utils.data.DataLoader(Screens(rows), batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                     drop_last=True, persistent_workers=args.workers > 0)
    steps = args.epochs * len(dl)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = min(300, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: (k + 1) / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, steps - warm))))
    log = RESULTS / f"finetune_{args.name}.jsonl"
    RESULTS.mkdir(parents=True, exist_ok=True)
    meta = {"student": str(args.student), **{k: v for k, v in vars(args).items() if k != "student"}}
    with open(log, "a") as fh:
        fh.write(json.dumps({"start": meta, "train_images": len(rows), "steps": steps}) + "\n")
    step, t0, first = 0, time.time(), 1
    state_path = P.OUT_DIR / args.name / "train_state.pt"
    if args.resume and state_path.exists():  # continue after a crash (full state saved after every epoch)
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        student.load_state_dict(st["student"]); ema.m.load_state_dict(st["ema"]); ema.n = st["ema_n"]
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, first = st["step"], st["epoch"] + 1
        torch.manual_seed(args.seed + first); random.seed(args.seed + first)
        print(f"[resume] from epoch {st['epoch']} (step {step})", flush=True)
    for epoch in range(first, args.epochs + 1):
        run = {"loss": 0.0, "cls": 0.0, "box": 0.0, "n": 0}
        for x in dl:
            x = x.to(dev, non_blocking=True)
            with torch.no_grad():
                t_maps = head_maps(teacher, x)
            loss, parts = distill_loss(head_maps(student, x), t_maps, args.box_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 10.0)
            opt.step(); sched.step(); ema.update(student)
            step += 1
            run["loss"] += float(loss.detach()); run["cls"] += parts["cls"]; run["box"] += parts["box"]; run["n"] += 1
            if args.max_steps and step >= args.max_steps:
                print(f"[smoke] {step} steps OK, {(time.time()-t0)/step:.2f} s/step, loss {run['loss']/run['n']:.4f}")
                return
            if step % args.log_every == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {run['loss']/run['n']:.4f} "
                      f"(cls {run['cls']/run['n']:.4f}, box {run['box']/run['n']:.4f}) lr {sched.get_last_lr()[0]:.2e} "
                      f"{(time.time()-t0)/step:.2f} s/step | mps {torch.mps.current_allocated_memory()/2**30:.1f} GB, "
                      f"driver {torch.mps.driver_allocated_memory()/2**30:.1f} GB, "
                      f"rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30:.1f} GB", flush=True)
        ck = P.save_checkpoint(ema.m.cpu(), f"{args.name}/epoch{epoch:02d}", {**meta, "epoch": epoch}, yolo)
        ema.m.to(dev)
        torch.save({"student": student.state_dict(), "ema": ema.m.state_dict(), "ema_n": ema.n,
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "epoch": epoch},
                   str(state_path) + ".part")
        Path(str(state_path) + ".part").rename(state_path)
        gc.collect(); torch.mps.empty_cache()
        fh_ = fidelity_subprocess(ck, f"{args.name}_e{epoch:02d}", "heldout", args.eval_stride)
        fs = fidelity_subprocess(ck, f"{args.name}_e{epoch:02d}_trainslice", "train_slice")
        entry = {"epoch": epoch, "step": step, "loss": run["loss"] / run["n"], "cls": run["cls"] / run["n"],
                 "box": run["box"] / run["n"], "heldout": fh_["all"], "train_slice": fs["all"],
                 "minutes": round((time.time() - t0) / 60, 1), "checkpoint": str(ck)}
        with open(log, "a") as fh:
            fh.write(json.dumps(entry) + "\n")
        gc.collect(); torch.mps.empty_cache()
        print(f"[epoch {epoch}] held-out mAP50 {fh_['all']['mAP@0.5']:.4f} recall {fh_['all']['recall@0.5']:.4f} | "
              f"train-slice mAP50 {fs['all']['mAP@0.5']:.4f} | {entry['minutes']} min", flush=True)
        if args.epochs_per_process and epoch - first + 1 >= args.epochs_per_process and epoch < args.epochs:
            # the training process leaks host memory (~45 MB/step on MPS); exit so the caller restarts it with --resume
            print(f"[restart] exiting after epoch {epoch} to release memory", flush=True)
            sys.exit(3)


def sanity():
    """Student = teacher: both loss terms must be ~0 on real batches."""
    dev = torch.device("mps")
    _, t = load_net(BASELINE_WEIGHTS, dev)
    t.eval()
    s = copy.deepcopy(t).eval()
    x = torch.stack([Screens(load_list("train")[:4])[i] for i in range(4)]).to(dev)
    with torch.no_grad():
        loss, parts = distill_loss(head_maps(s, x), head_maps(t, x))
    print(f"[sanity] student = teacher: loss {float(loss):.2e} (cls {parts['cls']:.2e}, box {parts['box']:.2e})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--box-weight", type=float, default=1.0)
    ap.add_argument("--freeze-bn", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-stride", type=int, default=2, help="score every k-th held-out image each epoch")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs-per-process", type=int, default=0,
                    help="exit with code 3 after this many epochs (caller resumes); 0 = run to the end")
    ap.add_argument("--resume", action="store_true", help="continue from <name>/train_state.pt if present")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps, no eval (smoke test)")
    a = ap.parse_args()
    sanity() if a.sanity else train(a)
