"""Structured pruning + knowledge distillation of EasyOCR's english_g2 text reader.

    python experiments/ocr/build_line_dataset.py synth --n 60000   # training lines first
    python experiments/ocr/build_line_dataset.py desktop
    python experiments/ocr/train_reader.py --width 128 --name p50   # 50% of every layer's channels/units
    python experiments/ocr/train_reader.py --width 192 --name p25

The reader is easyocr.model.vgg_model.Model(1, oc, hidden, 97): a VGG with oc/8, oc/4, oc/2, oc channels
and two BiLSTMs of size `hidden` (baseline: oc = hidden = 256). The student is the same class with
oc = hidden = --width, initialized by **structured pruning** of the teacher: each layer keeps the conv
filters / LSTM hidden units / feature dims with the largest weight norms, and the next layer's inputs are
sliced to match. So export (export_reader_onnx.py --weights) and INT8 (quantize_reader_onnx.py) apply
unchanged, and the easyocr_onnx reader loads it by name.

Fine-tuning loss: CTC on the target text + KL distillation on the teacher's per-step distribution
(same number of steps: pooling is unchanged). Targets: synthetic lines use the rendered string; desktop
lines use the teacher's own reading (kept when its confidence >= --min-conf). Validation: the dev split's
lines (agreement with the teacher) and held-out synthetic lines (exact match with the rendered text).

Writes weights/ocr/reader/english_g2_<name>.pth (state_dict + {"oc", "hidden"}) and a JSON log next to it.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastparse import paths  # noqa: E402

DATA = paths.DATA / "reader_train"
OUT = paths.WEIGHTS / "ocr" / "reader"


# --------------------------------------------------------------------------- pruning

def _keep(scores: torch.Tensor, k: int) -> torch.Tensor:
    return torch.sort(torch.topk(scores, k).indices).values


def prune(teacher, oc: int, hidden: int):
    """A Model(1, oc, hidden, 97) holding the teacher's highest-norm channels and units."""
    from easyocr.model.vgg_model import Model

    t = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    s = Model(1, oc, hidden, t["Prediction.weight"].shape[0])
    new = {}
    c = [oc // 8, oc // 4, oc // 2, oc // 2, oc, oc, oc]  # outputs of convs 0, 3, 6, 8, 11, 14, 18
    convs = [0, 3, 6, 8, 11, 14, 18]
    bns = {11: 12, 14: 15}
    prev = torch.arange(1)  # input channel (grey)
    for idx, n in zip(convs, c):
        w = t[f"FeatureExtraction.ConvNet.{idx}.weight"]
        keep = _keep(w.abs().sum(dim=(1, 2, 3)), n)
        new[f"FeatureExtraction.ConvNet.{idx}.weight"] = w[keep][:, prev]
        if f"FeatureExtraction.ConvNet.{idx}.bias" in t:
            new[f"FeatureExtraction.ConvNet.{idx}.bias"] = t[f"FeatureExtraction.ConvNet.{idx}.bias"][keep]
        if idx in bns:
            for p in ("weight", "bias", "running_mean", "running_var"):
                new[f"FeatureExtraction.ConvNet.{bns[idx]}.{p}"] = t[f"FeatureExtraction.ConvNet.{bns[idx]}.{p}"][keep]
            new[f"FeatureExtraction.ConvNet.{bns[idx]}.num_batches_tracked"] = \
                t[f"FeatureExtraction.ConvNet.{bns[idx]}.num_batches_tracked"]
        prev = keep

    H = t["SequenceModeling.0.rnn.weight_hh_l0"].shape[1]
    for layer in (0, 1):
        pre = f"SequenceModeling.{layer}"
        lin_cols = []
        for sfx in ("", "_reverse"):
            wih, whh = t[f"{pre}.rnn.weight_ih_l0{sfx}"], t[f"{pre}.rnn.weight_hh_l0{sfx}"]
            unit = sum(wih[g * H:(g + 1) * H].abs().sum(1) + whh[g * H:(g + 1) * H].abs().sum(1) for g in range(4))
            off = 0 if sfx == "" else H
            unit = unit + t[f"{pre}.linear.weight"][:, off:off + H].abs().sum(0)  # how much the unit is used
            keep = _keep(unit, hidden)
            rows = torch.cat([g * H + keep for g in range(4)])
            new[f"{pre}.rnn.weight_ih_l0{sfx}"] = wih[rows][:, prev]
            new[f"{pre}.rnn.weight_hh_l0{sfx}"] = whh[rows][:, keep]
            new[f"{pre}.rnn.bias_ih_l0{sfx}"] = t[f"{pre}.rnn.bias_ih_l0{sfx}"][rows]
            new[f"{pre}.rnn.bias_hh_l0{sfx}"] = t[f"{pre}.rnn.bias_hh_l0{sfx}"][rows]
            lin_cols.append(off + keep)
        lw = t[f"{pre}.linear.weight"][:, torch.cat(lin_cols)]
        out_keep = _keep(lw.abs().sum(1), hidden)
        new[f"{pre}.linear.weight"] = lw[out_keep]
        new[f"{pre}.linear.bias"] = t[f"{pre}.linear.bias"][out_keep]
        prev = out_keep
    new["Prediction.weight"] = t["Prediction.weight"][:, prev]
    new["Prediction.bias"] = t["Prediction.bias"]
    s.load_state_dict(new)
    return s


# --------------------------------------------------------------------------- data

def load_records(min_conf: float) -> list[dict]:
    recs = []
    for src in ("synth", "desktop"):
        p = DATA / f"{src}.jsonl"
        if p.exists():
            recs += [json.loads(line) for line in open(p)]
    return [r for r in recs if r["text"] and (r["teacher_conf"] is None or r["teacher_conf"] >= min_conf)]


def to_tensor(crop: np.ndarray, width: int) -> torch.Tensor:
    """EasyOCR's NormalizePAD: [-1, 1], right-padded to `width` by repeating the last column."""
    x = torch.from_numpy(crop.astype(np.float32) / 255.0).sub_(0.5).div_(0.5)[None]
    if x.shape[-1] < width:
        x = torch.cat([x, x[..., -1:].expand(1, x.shape[1], width - x.shape[-1])], dim=-1)
    return x[..., :width]


class Lines:
    """Width-bucketed batches of (image tensor, target text)."""

    def __init__(self, recs: list[dict], batch: int, max_width: int = 1024, seed: int = 0):
        from PIL import Image

        self.items = []
        for r in recs:
            im = Image.open(DATA / r["path"])
            if im.height != 64:  # narrow crops come out taller; AlignCollate resizes them to 64 high (bicubic)
                im = im.resize((max(1, math.ceil(64 * im.width / im.height)), 64), Image.BICUBIC)
            a = np.asarray(im)
            if a.shape[1] > max_width:
                continue
            self.items.append((a, r["text"]))
        self.batch, self.rng = batch, random.Random(seed)

    def __len__(self):
        return len(self.items)

    def batches(self, shuffle=True):
        order = sorted(range(len(self.items)), key=lambda i: self.items[i][0].shape[1])
        chunks = [order[i:i + self.batch] for i in range(0, len(order), self.batch)]
        if shuffle:
            self.rng.shuffle(chunks)
        for ch in chunks:
            w = max(64, math.ceil(max(self.items[i][0].shape[1] for i in ch) / 64) * 64)
            yield torch.stack([to_tensor(self.items[i][0], w) for i in ch]), [self.items[i][1] for i in ch]


def greedy_decode(logits: torch.Tensor, converter, ignore_idx) -> list[str]:
    p = logits.softmax(-1).cpu().numpy()
    p[:, :, ignore_idx] = 0
    idx = p.argmax(-1)
    return converter.decode_greedy(idx.reshape(-1), np.full(idx.shape[0], idx.shape[1]))


# --------------------------------------------------------------------------- train

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=128, help="student oc = hidden (baseline 256)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--kd", type=float, default=1.0, help="weight of the distillation term")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--min-conf", type=float, default=0.5, help="desktop lines: teacher confidence to keep")
    ap.add_argument("--desktop-repeat", type=int, default=1,
                    help="repeat each real (desktop) training line this many times per epoch")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="training lines (smoke tests)")
    args = ap.parse_args()
    name = args.name or f"w{args.width}"

    import easyocr

    reader = easyocr.Reader(["en"], gpu=False, detector=False, quantize=False, verbose=False)
    conv = reader.converter
    ignore_idx = [reader.character.index(c) + 1 for c in set(reader.character) - set(reader.lang_char)]
    teacher = reader.recognizer.eval()
    student = prune(teacher, args.width, args.width)
    dev = torch.device(args.device)
    teacher.to(dev)
    student.to(dev)

    recs = load_records(args.min_conf)
    rng = random.Random(0)
    rng.shuffle(recs)
    val_dev = [r for r in recs if r["split"] == "dev"]
    synth = [r for r in recs if r["source"] == "synth"]
    val_synth = synth[:1000]
    held = {r["path"] for r in val_dev + val_synth}
    train = [r for r in recs if r["path"] not in held][:args.limit]
    train += [r for r in train if r["source"] == "desktop"] * (args.desktop_repeat - 1)
    print(f"train {len(train)} lines ({sum(r['source'] == 'desktop' for r in train)} desktop), "
          f"val: {len(val_dev)} dev lines (vs teacher), {len(val_synth)} synthetic (vs rendered text)", flush=True)
    tr = Lines(train, args.batch)
    vd, vs = Lines(val_dev, 64), Lines(val_synth, 64)

    def evaluate(model) -> dict:
        model.eval()
        res = {}
        with torch.no_grad():
            for key, data in (("dev_vs_teacher", vd), ("synth_exact", vs)):
                same = n = 0
                for x, texts in data.batches(shuffle=False):
                    x = x.to(dev)
                    pred = greedy_decode(model(x, None), conv, ignore_idx)
                    ref = greedy_decode(teacher(x, None), conv, ignore_idx) if key == "dev_vs_teacher" else texts
                    same += sum(a == b for a, b in zip(pred, ref))
                    n += len(pred)
                res[key] = same / max(1, n)
        model.train()
        return res

    params = sum(p.numel() for p in student.parameters())
    log = {"name": name, "width": args.width, "params": params, "args": vars(args), "evals": []}
    e0 = evaluate(student)
    print(f"pruned to width {args.width}: {params / 1e6:.2f}M params (teacher 3.78M); before fine-tuning {e0}",
          flush=True)
    log["evals"].append({"epoch": 0, **e0})
    print(f"teacher: {evaluate(teacher)}", flush=True)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(tr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    student.train()
    best, step = -1.0, 0
    for ep in range(1, args.epochs + 1):
        t0, tot = time.time(), 0.0
        for x, texts in tr.batches():
            x = x.to(dev)
            with torch.no_grad():
                tl = teacher(x, None)
            sl = student(x, None)
            logp = sl.log_softmax(-1)
            tgt, lens = conv.encode(texts)
            ctc = F.ctc_loss(logp.permute(1, 0, 2).float().cpu(), tgt, torch.full((x.shape[0],), sl.shape[1], dtype=torch.long),
                             lens, blank=0, reduction="mean", zero_infinity=True)
            kd = F.kl_div((sl / args.tau).log_softmax(-1), (tl / args.tau).softmax(-1), reduction="batchmean") \
                * args.tau ** 2 / sl.shape[1]
            loss = ctc + args.kd * kd.cpu()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
            if step % 200 == 0:
                print(f"  epoch {ep} step {step}/{steps} loss {tot / 200:.3f}", flush=True)
                tot = 0.0
        ev = evaluate(student)
        print(f"epoch {ep} ({time.time() - t0:.0f}s): {ev}", flush=True)
        log["evals"].append({"epoch": ep, **ev})
        score = ev["dev_vs_teacher"] + ev["synth_exact"]
        if score > best:
            best = score
            OUT.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": {k: v.cpu() for k, v in student.state_dict().items()},
                        "oc": args.width, "hidden": args.width}, OUT / f"english_g2_{name}.pth")
    (OUT / f"english_g2_{name}.json").write_text(json.dumps(log, indent=1))
    print(f"best checkpoint -> {OUT / f'english_g2_{name}.pth'}")


if __name__ == "__main__":
    main()
