"""Retraining, structured pruning + knowledge distillation of EasyOCR's english_g2 text reader.

    python experiments/ocr/build_line_dataset.py synth --n 60000   # training lines first
    python experiments/ocr/build_line_dataset.py synth2 --n 60000
    python experiments/ocr/build_line_dataset.py desktop
    # v2: a better full-size reader first (exact labels, extra characters), then prune *that* one
    python experiments/ocr/train_reader.py --width 256 --name full_v2 --epochs 10 --lr 2e-4
    python experiments/ocr/train_reader.py --width 128 --name p50_v2 --teacher weights/ocr/reader/english_g2_full_v2.pth
    # v1 (pseudo-labels from the baseline, 97 classes, KD everywhere)
    python experiments/ocr/train_reader.py --width 128 --name p50 --extra-chars 0 --kd-on all --sources synth,desktop

The reader is easyocr.model.vgg_model.Model(1, oc, hidden, 97): a VGG with oc/8, oc/4, oc/2, oc channels
and two BiLSTMs of size `hidden` (baseline: oc = hidden = 256). The student is the same class with
oc = hidden = --width, initialized by **structured pruning** of the teacher: each layer keeps the conv
filters / LSTM hidden units / feature dims with the largest weight norms, and the next layer's inputs are
sliced to match. So export (export_reader_onnx.py --weights) and INT8 (quantize_reader_onnx.py) apply
unchanged, and the easyocr_onnx reader loads it by name.

Extra characters (--extra-chars k): the output layer grows from 97 to 97 + k classes, the first k of
easyocr_lines.EXTRA_CHARS (degree sign, curly quotes, dashes...), each new row initialized from its
closest ASCII character's row (° from o, ’ from ', – from -) with a lower bias. The readers decode any
class count (easyocr_lines.characters(n_classes)).

Loss: CTC on the target text + KL distillation on the teacher's per-step distribution (same number of
steps: pooling is unchanged). --kd-on agree (default) applies the KD term only to lines whose target the
teacher already reads exactly, so the student isn't pulled toward the teacher's mistakes; --kd-on all is
v1's behaviour. Teacher: EasyOCR's english_g2, or --teacher <checkpoint> (e.g. the retrained full-size
reader, to prune from it).

Data (--sources, data/reader_train/):
- synth, synth2: rendered lines, target = the rendered string (exact).
- real: web lines with the page's own DOM text (exact), experiments/ocr/build_real_lines.py:
  real/train.jsonl for training, real/val.jsonl for validation (apps whose names hash to val).
- desktop: OS-Atlas lines, target = the baseline reader's reading (kept when confidence >= --min-conf).
Validation: real val (CER and exact match vs the true text; picks the checkpoint when present), the dev
split's lines (agreement with EasyOCR's english_g2) and held-out synth / synth2 lines (exact match).

Writes <out>/english_g2_<name>.pth (state_dict + {"oc", "hidden", "n_classes"}) and a JSON log next to it.
Runs on CUDA (ORCD, Colab), MPS or CPU: experiments/ocr/README_training.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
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
# new output rows start from these characters' rows (easyocr_lines.EXTRA_CHARS order)
ANALOG = {"°": "o", "’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "•": ".", "…": ".", "×": "x",
          "©": "C", "®": "R", "™": "T", "→": "-"}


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


# --------------------------------------------------------------------------- models

def load_reader(path: Path | None):
    """EasyOCR's english_g2 recognizer, or a checkpoint from this script."""
    import easyocr
    from easyocr.model.vgg_model import Model

    if path is None:
        return easyocr.Reader(["en"], gpu=False, detector=False, quantize=False, verbose=False).recognizer
    ck = torch.load(path, map_location="cpu")
    m = Model(1, ck["oc"], ck["hidden"], ck["state_dict"]["Prediction.weight"].shape[0])
    m.load_state_dict(ck["state_dict"])
    return m


def grow_classes(model, n_classes: int):
    """Extend the output layer to n_classes; each new row copies its ANALOG character's row, bias - 2."""
    from fastparse.components.ocr.easyocr_lines import characters

    old = model.Prediction
    if old.out_features >= n_classes:
        return model
    chars = characters(n_classes)
    new = torch.nn.Linear(old.in_features, n_classes)
    with torch.no_grad():
        new.weight[:old.out_features] = old.weight
        new.bias[:old.out_features] = old.bias
        for c in range(old.out_features, n_classes):
            src = chars.index(ANALOG.get(chars[c - 1], "o")) + 1
            new.weight[c] = old.weight[src]
            new.bias[c] = old.bias[src] - 2.0
    model.Prediction = new
    return model


# --------------------------------------------------------------------------- data

def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8")] if p.exists() else []


def load_records(sources: list[str], min_conf: float, n_classes: int) -> tuple[list[dict], list[dict]]:
    """(training records, real validation records). Targets are mapped to the model's character set
    (to_charset); training lines that still can't be written are dropped."""
    from fastparse.components.ocr.easyocr_lines import to_charset

    recs, val_real = [], []
    for src in sources:
        if src == "real":
            rows = _read_jsonl(DATA / "real" / "train.jsonl")
            val_real = [dict(r, source="real") for r in _read_jsonl(DATA / "real" / "val.jsonl")]
        else:
            rows = _read_jsonl(DATA / f"{src}.jsonl")
        for r in rows:
            r.setdefault("source", src)
            r.setdefault("teacher_conf", None)
            if r.get("split") in ("test", "val") and src == "real":
                continue  # real val lines are validation only; test never appears here
            if r["teacher_conf"] is not None and r["teacher_conf"] < min_conf:
                continue
            t = to_charset(r["text"] or "", n_classes)
            if t:
                recs.append(dict(r, target=t))
    for r in val_real:
        r["target"] = r["text"]  # scored against the true text as is
    return recs, val_real


def _to_reader_crop(a: np.ndarray) -> np.ndarray:
    """A stored crop as the reader sees it: grey (RGB treated as BGR, like reformat_input) at 64 px high."""
    if a.ndim == 3:
        from easyocr.utils import reformat_input

        a = reformat_input(np.ascontiguousarray(a[:, :, :3]))[1]
    if a.shape[0] != 64:
        from easyocr.utils import compute_ratio_and_resize

        a = compute_ratio_and_resize(a, a.shape[1], a.shape[0], 64)[0]
    return a


class Lines:
    """Width-bucketed batches of (input tensor, target text). Tensors come from the readers' own
    preprocessing (easyocr_lines.batch_tensor = EasyOCR's AlignCollate), so training sees what inference sees."""

    def __init__(self, recs: list[dict], batch: int, max_width: int = 1024, seed: int = 0):
        from PIL import Image

        self.items = []  # (grey crop 64 px high, width, target text)
        for r in recs:
            a = _to_reader_crop(np.asarray(Image.open(DATA / r["path"])))
            w = math.ceil(64 * a.shape[1] / a.shape[0])
            if w <= max_width:
                self.items.append((a, w, r["target"]))
        self.batch, self.rng = batch, random.Random(seed)

    def __len__(self):
        return len(self.items)

    def batches(self, shuffle=True):
        from fastparse.components.ocr.easyocr_lines import batch_tensor

        order = sorted(range(len(self.items)), key=lambda i: self.items[i][1])
        chunks = [order[i:i + self.batch] for i in range(0, len(order), self.batch)]
        if shuffle:
            self.rng.shuffle(chunks)
        for ch in chunks:
            w = max(64, math.ceil(max(self.items[i][1] for i in ch) / 64) * 64)
            yield batch_tensor([self.items[i][0] for i in ch], w), [self.items[i][2] for i in ch]


def prefetch(it, depth: int = 4):
    """Build the next batches in a background thread while the GPU trains on the current one."""
    import queue
    import threading

    q: queue.Queue = queue.Queue(depth)
    done = object()

    err: list[BaseException] = []

    def work():
        try:
            for item in it:
                q.put(item)
        except BaseException as e:  # re-raised in the training loop, not lost in the thread
            err.append(e)
        finally:
            q.put(done)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not done:
        yield item
    if err:
        raise err[0]


# --------------------------------------------------------------------------- train

def main() -> None:
    from fastparse.components.ocr.easyocr_lines import BASE_CLASSES, EXTRA_CHARS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=128, help="student oc = hidden (baseline 256 = no pruning)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--teacher", type=Path, default=None, help="teacher checkpoint (default: EasyOCR english_g2)")
    ap.add_argument("--extra-chars", type=int, default=len(EXTRA_CHARS),
                    help=f"extra output characters, the first k of {EXTRA_CHARS!r}")
    ap.add_argument("--sources", default="synth,synth2,real,desktop")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--kd", type=float, default=1.0, help="weight of the distillation term")
    ap.add_argument("--kd-on", choices=["agree", "all", "none"], default="agree")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--min-conf", type=float, default=0.5, help="desktop lines: teacher confidence to keep")
    ap.add_argument("--real-repeat", type=int, default=3, help="repeat each real training line per epoch")
    ap.add_argument("--desktop-repeat", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=None, help="training lines (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep", choices=["latest", "best"], default="latest",
                    help="english_g2_<name>.pth = the newest epoch (default) or the lowest real-val CER epoch")
    ap.add_argument("--save-every", action=argparse.BooleanOptionalAction, default=True,
                    help="also save english_g2_<name>_ep<N>.pth after every epoch")
    args = ap.parse_args()
    name = args.name or f"w{args.width}"
    torch.manual_seed(args.seed)
    from rapidfuzz.distance import Levenshtein

    from fastparse.components.ocr.easyocr_lines import converter, greedy_texts

    n_classes = BASE_CLASSES + args.extra_chars
    conv = converter(n_classes)
    base = load_reader(None).eval()  # english_g2: the reference for dev agreement and the real-val baseline
    teacher = load_reader(args.teacher).eval() if args.teacher else base
    student = grow_classes(prune(teacher, args.width, args.width), n_classes)
    dev = torch.device(args.device)
    for m in {id(base): base, id(teacher): teacher, id(student): student}.values():
        m.to(dev)

    recs, val_real = load_records(args.sources.split(","), args.min_conf, n_classes)
    rng = random.Random(args.seed)
    rng.shuffle(recs)
    val_dev = [r for r in recs if r["split"] == "dev"]
    val_syn = {s: [r for r in recs if r["source"] == s][:1000] for s in ("synth", "synth2")}
    held = {r["path"] for r in val_dev + val_syn["synth"] + val_syn["synth2"]}
    train = [r for r in recs if r["path"] not in held][:args.limit]
    train += [r for r in train if r["source"] == "real"] * (args.real_repeat - 1)
    train += [r for r in train if r["source"] == "desktop"] * (args.desktop_repeat - 1)
    counts = {s: sum(r["source"] == s for r in train) for s in ("synth", "synth2", "real", "desktop")}
    print(f"train {len(train)} lines {counts}; {n_classes} classes; device {dev}; val: {len(val_real)} real "
          f"(true text), {len(val_dev)} dev (vs english_g2), {len(val_syn['synth'])}+{len(val_syn['synth2'])} synthetic",
          flush=True)
    tr = Lines(train, args.batch, seed=args.seed)
    vsets = {"real": Lines(val_real, 64), "dev": Lines(val_dev, 64), "synth": Lines(val_syn["synth"], 64),
             "synth2": Lines(val_syn["synth2"], 64)}

    def evaluate(model) -> dict:
        was_training = model.training  # the teacher must stay in eval mode (BatchNorm running stats)
        model.eval()
        res = {}
        with torch.no_grad():
            for key, data in vsets.items():
                if not len(data):
                    continue
                same = n = edits = chars = 0
                for x, texts in data.batches(shuffle=False):
                    x = x.to(dev)
                    pred = greedy_texts(model(x, None).cpu())
                    ref = greedy_texts(base(x, None).cpu()) if key == "dev" else texts
                    same += sum(a == b for a, b in zip(pred, ref))
                    edits += sum(Levenshtein.distance(a, b) for a, b in zip(ref, pred))
                    chars += sum(len(b) for b in ref)
                    n += len(pred)
                res[f"{key}_exact"] = round(same / max(1, n), 4)
                if key == "real":
                    res["real_cer"] = round(edits / max(1, chars), 4)
        model.train(was_training)
        return res

    params = sum(p.numel() for p in student.parameters())
    log = {"name": name, "width": args.width, "params": params, "n_classes": n_classes, "args": vars(args) | {
        "teacher": str(args.teacher), "out": str(args.out)}, "train_counts": counts, "evals": []}
    log["english_g2"] = evaluate(base)
    print(f"english_g2 (baseline): {log['english_g2']}", flush=True)
    if args.teacher:
        log["teacher"] = evaluate(teacher)
        print(f"teacher {args.teacher.name}: {log['teacher']}", flush=True)
    e0 = evaluate(student)
    print(f"student width {args.width}: {params / 1e6:.2f}M params (english_g2 3.78M); before training {e0}", flush=True)
    log["evals"].append({"epoch": 0, **e0})

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(tr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    ctc_dev = dev if dev.type == "cuda" else torch.device("cpu")  # MPS has no CTC loss
    student.train()
    best, step, t_start = None, 0, time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        t0, tot, kd_share = time.time(), 0.0, []
        for x, texts in prefetch(tr.batches()):
            x = x.to(dev)
            sl = student(x, None)
            logp = sl.log_softmax(-1)
            tgt, lens = conv.encode(texts)
            ctc = F.ctc_loss(logp.permute(1, 0, 2).float().to(ctc_dev), tgt.to(ctc_dev),
                             torch.full((x.shape[0],), sl.shape[1], dtype=torch.long, device=ctc_dev),
                             lens.to(ctc_dev), blank=0, reduction="mean", zero_infinity=True).to(dev)
            loss = ctc
            if args.kd_on != "none" and args.kd > 0:
                with torch.no_grad():
                    tl = teacher(x, None)
                    if tl.shape[-1] < n_classes:  # the teacher never predicts characters it doesn't have
                        tl = torch.cat([tl, tl.new_full((*tl.shape[:2], n_classes - tl.shape[-1]), -1e4)], -1)
                    if args.kd_on == "agree":
                        mask = torch.tensor([a == b for a, b in zip(greedy_texts(tl[..., :teacher.Prediction.out_features].cpu()), texts)],
                                            dtype=torch.float32, device=dev)
                    else:
                        mask = torch.ones(x.shape[0], device=dev)
                kl = F.kl_div((sl / args.tau).log_softmax(-1), (tl / args.tau).softmax(-1), reduction="none").sum((1, 2))
                kd = (kl * mask).sum() / max(1.0, float(mask.sum())) * args.tau ** 2 / sl.shape[1]
                loss = loss + args.kd * kd
                kd_share.append(float(mask.mean()))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
            if step % 200 == 0:
                print(f"  epoch {ep} step {step}/{steps} loss {tot / 200:.3f}"
                      + (f" kd on {np.mean(kd_share[-200:]):.0%} of lines" if kd_share else ""), flush=True)
                tot = 0.0
        ev = evaluate(student)
        print(f"epoch {ep} ({time.time() - t0:.0f}s): {ev}", flush=True)
        log["evals"].append({"epoch": ep, "sec": round(time.time() - t0), **ev})
        # checkpoint choice: lowest real-val CER when there is a real val set, else dev agreement + synthetic
        score = -ev["real_cer"] if "real_cer" in ev else ev.get("dev_exact", 0) + ev.get("synth_exact", 0) + ev.get("synth2_exact", 0)
        ck = {"state_dict": {k: v.cpu() for k, v in student.state_dict().items()},
              "oc": args.width, "hidden": args.width, "n_classes": n_classes, "epoch": ep}
        if args.save_every:  # every epoch kept, so a later epoch can be chosen over the CER pick
            torch.save(ck, args.out / f"english_g2_{name}_ep{ep}.pth")
        if best is None or score > best:
            best = score
            log["best_epoch"] = ep  # lowest real-val CER, recorded for reference
            if args.keep == "best":
                torch.save(ck, args.out / f"english_g2_{name}.pth")
        if args.keep == "latest":
            log["kept_epoch"] = ep
            torch.save(ck, args.out / f"english_g2_{name}.pth")
        (args.out / f"english_g2_{name}.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    log["train_minutes"] = round((time.time() - t_start) / 60, 1)
    (args.out / f"english_g2_{name}.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print(f"kept epoch {log.get('kept_epoch', log['best_epoch'])} (lowest real-val CER: epoch {log['best_epoch']}) "
          f"-> {args.out / f'english_g2_{name}.pth'}")
    if os.environ.get("CB_AGENT"):  # Compute Balancer: report the result
        import subprocess

        best_ev = log["evals"][log["best_epoch"]]
        subprocess.run([sys.executable, os.environ["CB_AGENT"], "result", json.dumps({"name": name, **best_ev})])


if __name__ == "__main__":
    main()
