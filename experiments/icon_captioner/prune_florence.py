"""Prune the baseline Florence-2 icon captioner to a named level, fine-tune it on teacher captions, export it.

Fine-tunes every parameter with teacher-forced cross-entropy on (64x64 crop, teacher caption) pairs
from the train split, keeps the epoch with the best exact caption match on val icons, and writes the
runtime files of fastparse/components/florence2_compressed.py plus finetune.json into --out (default
weights/icon_captioner/florence2/<level>, where the pipelines look). Level "none" is only exported, never trained.

    .venv/bin/python -I experiments/icon_captioner/prune_florence.py --level medium --icons data/icons --device mps
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fastparse import paths
from fastparse.components.florence2_compressed import LEVELS, PROMPT, export_compressed, kept_token_ids, prune_florence
from fastparse.components.omniparser_v2 import Florence2Captioner

BATCH = 128
MAX_TRAIN = 100_000
N_VAL = 2_000


def param_counts(model) -> dict[str, int]:
    lm = model.language_model.model
    n = lambda m: sum(p.numel() for p in m.parameters())
    embeddings = lm.shared.weight.numel()  # tied into the encoder and decoder, counted once here
    return {"vision_tower": n(model.vision_tower), "text_encoder": n(lm.encoder) - embeddings,
            "decoder": n(lm.decoder) - embeddings, "output_layer": n(model.language_model.lm_head),
            "token_embeddings": embeddings, "total": n(model)}


def pixels(processor, crops: np.ndarray) -> torch.Tensor:
    return processor(images=[Image.fromarray(c) for c in crops], text=[PROMPT] * len(crops), return_tensors="pt",
                     do_resize=False)["pixel_values"]


def exact_match(model, processor, prompt_ids, crops, captions, device) -> float:
    model.eval()
    hits = 0
    with torch.inference_mode():
        for i in range(0, len(crops), BATCH):
            pv = pixels(processor, crops[i:i + BATCH]).to(device)
            ids = model.generate(input_ids=prompt_ids[:len(pv)], pixel_values=pv, max_new_tokens=20, num_beams=1,
                                 do_sample=False)
            out = [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
            hits += sum(a == b for a, b in zip(out, captions[i:i + BATCH]))
    return hits / len(crops)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=list(LEVELS), required=True)
    ap.add_argument("--epochs", type=int, default=5, help="ignored for level none, which is not trained")
    ap.add_argument("--out", type=Path, help="default: weights/icon_captioner/florence2/<level>")
    ap.add_argument("--icons", type=Path, default=Path("data/icons"))
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    if args.level == "none":
        args.epochs = 0
    args.out = args.out or paths.WEIGHTS / "icon_captioner" / "florence2" / args.level

    crops = np.load(args.icons / "crops.npy", mmap_mode="r")
    meta = [json.loads(line) for line in open(args.icons / "meta.jsonl")]
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    train = [i for i, m in enumerate(meta) if m["split"] == "train"]
    val = [i for i, m in enumerate(meta) if m["split"] == "val"]
    train = np.sort(rng.permutation(train)[:MAX_TRAIN])
    val = np.sort(rng.permutation(val)[:N_VAL])
    captions = [m["caption"] for m in meta]

    cap = Florence2Captioner(device="cpu", resize_crops=False)
    model, processor, tok = cap.model, cap.processor, cap.processor.tokenizer
    before = param_counts(model)
    config = dict(LEVELS[args.level])
    if args.level != "none":
        config["kept_token_ids"] = kept_token_ids(tok, [captions[i] for i in train])
    prune_florence(model, config)
    after = param_counts(model)
    print(f"params {before['total'] / 1e6:.1f}M -> {after['total'] / 1e6:.1f}M", flush=True)

    history = []
    if args.epochs > 0:
        model.to(args.device)
        prompt_ids = processor(images=Image.fromarray(crops[0]), text=PROMPT, return_tensors="pt",
                               do_resize=False)["input_ids"].repeat(BATCH, 1).to(args.device)
        val_crops, val_caps = crops[val], [captions[i] for i in val]
        best = (exact_match(model, processor, prompt_ids, val_crops, val_caps, args.device), 0)
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": 0, "val_exact_match": best[0]})
        print(f"epoch 0: val exact {best[0]:.1%} on {len(val)} icons", flush=True)
        steps_per_epoch = math.ceil(len(train) / BATCH)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
        for epoch in range(1, args.epochs + 1):
            model.train()
            order, losses, t0 = rng.permutation(train), [], time.time()
            for step in range(steps_per_epoch):
                idx = np.sort(order[step * BATCH:(step + 1) * BATCH])
                # At most 20 label tokens, the generation limit, so no target is longer than generate can emit.
                labels = tok([captions[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                             max_length=20)["input_ids"]
                labels[labels == tok.pad_token_id] = -100
                loss = model(input_ids=prompt_ids[:len(idx)], pixel_values=pixels(processor, crops[idx]).to(args.device),
                             labels=labels.to(args.device)).loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                losses.append(loss.item())
                if (step + 1) % 50 == 0 or step + 1 == steps_per_epoch:
                    print(f"epoch {epoch} step {step + 1}/{steps_per_epoch} loss {np.mean(losses[-50:]):.4f} "
                          f"({(time.time() - t0) / (step + 1):.2f} s/step)", flush=True)
                    if args.device == "mps":
                        torch.mps.empty_cache()  # label lengths vary per batch; the per-shape buffer cache grows to 20+ GB otherwise
            acc = exact_match(model, processor, prompt_ids, val_crops, val_caps, args.device)
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_exact_match": acc,
                            "train_seconds": time.time() - t0})
            print(f"epoch {epoch}: loss {np.mean(losses):.4f}, val exact {acc:.1%}", flush=True)
            if acc > best[0]:
                best = (acc, epoch)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        print(f"keeping epoch {best[1]} (val exact {best[0]:.1%})", flush=True)

    export_compressed(model, args.out, pixels(processor, crops[train[:256]]))
    kept = config["kept_token_ids"]
    (args.out / "finetune.json").write_text(json.dumps({
        "level": args.level, "config": config, "epochs": args.epochs, "train_icons": len(train), "val_icons": len(val),
        "history": history, "best_epoch": best[1] if args.epochs > 0 else None,
        "kept_vocab_size": len(kept) if kept is not None else model.config.vocab_size,
        "params_before": before, "params_after": after, "device": args.device}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
