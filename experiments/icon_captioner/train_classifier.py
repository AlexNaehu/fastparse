"""Train the icon classifier: an ImageNet-pretrained timm backbone with a new head over the fixed label list.

Reads data/icons (crops.npy, meta.jsonl) and data/icon_labels (labels.json, label_map.json); writes model.pt
(state_dict, arch, labels), labels.json and metrics.json into --out. Crops stay in memory as uint8 on the
device and are augmented in batches there (random affine + brightness/contrast/saturation, no flips).

    python -I experiments/icon_captioner/train_classifier.py --arch efficientnet_lite0 \
        --icons data/icons --labels data/icon_labels --out weights/icon_captioner/classifier_runs/<arch>
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import nn

from fastparse.icon_labels import OTHER, to_label


class Net(nn.Module):
    """float (N, 3, 64, 64) in [0, 255] -> logits; ImageNet normalization lives here for train, checkpoint and export."""

    def __init__(self, arch: str, num_classes: int, pretrained: bool = False):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, x):
        return self.backbone((x - self.mean) / self.std)


def load_data(icons: Path, labels_dir: Path):
    """Returns crops uint8 (N, 64, 64, 3), class ids (N,), split names (N,) and the label list."""
    labels = json.loads((labels_dir / "labels.json").read_text())
    label_map = json.loads((labels_dir / "label_map.json").read_text())
    meta = [json.loads(line) for line in (icons / "meta.jsonl").read_text().splitlines()]
    index = {label: i for i, label in enumerate(labels)}
    y = np.array([index[to_label(m["caption"], label_map)] for m in meta])
    return np.load(icons / "crops.npy"), y, np.array([m["split"] for m in meta]), labels


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """x float (B, 3, H, W) in [0, 255]. Per-sample translate +-6%, scale 0.9-1.1, brightness/contrast/saturation +-20%."""
    u = lambda lo, hi, *shape: torch.rand(*shape, generator=g, device=x.device) * (hi - lo) + lo  # noqa: E731
    b = x.shape[0]
    s, tx, ty = u(0.9, 1.1, b), u(-0.12, 0.12, b), u(-0.12, 0.12, b)
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1 / s
    theta[:, 0, 2], theta[:, 1, 2] = tx, ty
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)
    x = (x * u(0.8, 1.2, b, 1, 1, 1)).clamp(0, 255)
    lum = lambda v: (0.299 * v[:, 0] + 0.587 * v[:, 1] + 0.114 * v[:, 2]).unsqueeze(1)  # noqa: E731
    mean = lum(x).mean((1, 2, 3), keepdim=True)
    x = ((x - mean) * u(0.8, 1.2, b, 1, 1, 1) + mean).clamp(0, 255)
    gray = lum(x)
    return ((x - gray) * u(0.8, 1.2, b, 1, 1, 1) + gray).clamp(0, 255)


@torch.no_grad()
def predict(model: nn.Module, crops: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.cat([model(crops[i:i + 512].permute(0, 3, 1, 2).float()).argmax(1) for i in range(0, len(crops), 512)])


def val_metrics(pred: np.ndarray, y: np.ndarray, other: int) -> dict:
    not_other = y != other
    return {"val_top1": float((pred == y).mean()),
            "macro_accuracy": float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])),
            "top1_not_other": float((pred[not_other] == y[not_other]).mean()),
            "pred_other_rate": float((pred == other).mean()), "teacher_other_rate": float((y == other).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="efficientnet_lite0")
    ap.add_argument("--icons", type=Path, default=Path("data/icons"))
    ap.add_argument("--labels", type=Path, default=Path("data/icon_labels"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    torch.manual_seed(0)
    crops, y, split, labels = load_data(args.icons, args.labels)
    other = labels.index(OTHER)
    dev = args.device
    x_train, y_train = torch.from_numpy(crops[split == "train"]).to(dev), torch.from_numpy(y[split == "train"]).to(dev)
    x_val, y_val = torch.from_numpy(crops[split == "val"]).to(dev), y[split == "val"]
    n, bs = len(x_train), 256
    steps = n // bs

    model = Net(args.arch, len(labels), pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    g = torch.Generator(device=dev).manual_seed(0)
    gcpu = torch.Generator().manual_seed(0)

    history, best, t0, train_time = [], None, time.time(), 0.0
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, generator=gcpu).to(dev)
        total, t_epoch = 0.0, time.time()
        for i in range(steps):
            idx = perm[i * bs:(i + 1) * bs]
            loss = loss_fn(model(augment(x_train[idx].permute(0, 3, 1, 2).float(), g)), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        dt = time.time() - t_epoch
        train_time += dt
        m = val_metrics(predict(model, x_val).cpu().numpy(), y_val, other)
        history.append({"epoch": epoch + 1, "train_loss": total / steps, "val_top1": m["val_top1"]})
        if best is None or m["val_top1"] > best["val_top1"]:
            best = {"epoch": epoch + 1, **m, "state": {k: v.cpu().clone() for k, v in model.state_dict().items()}}
        print(f"epoch {epoch + 1}/{args.epochs} loss {total / steps:.4f} val_top1 {m['val_top1']:.4f} "
              f"{steps * bs / dt:.0f} train samples/s elapsed {time.time() - t0:.0f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best.pop("state"), "arch": args.arch, "labels": labels}, args.out / "model.pt")
    shutil.copy(args.labels / "labels.json", args.out / "labels.json")
    (args.out / "metrics.json").write_text(json.dumps(
        {"arch": args.arch, "history": history, "best": best, "train_samples_per_sec": args.epochs * steps * bs / train_time}, indent=1))


if __name__ == "__main__":
    main()
