"""Support for channel-pruned YOLO detectors (experiments/YOLO-prune).

Pruned checkpoints contain ``SplitFreeC2f`` blocks, so this module must be importable wherever they are loaded;
they otherwise load through ``YoloDetector`` like any Ultralytics checkpoint.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SplitFreeC2f(nn.Module):
    """Ultralytics C2f / C3k2 with its first conv's ``.chunk(2)`` replaced by two convs.

    The original block computes one conv and splits its output channels in half; ``cv0`` and ``cv1`` hold those
    two halves (same weights, identical outputs). Channel pruning can then shrink each half independently, which
    a split of one tensor cannot express.
    """

    def __init__(self, old):
        super().__init__()
        from ultralytics.nn.modules import Conv

        c = old.c
        w, bn = old.cv1.conv, old.cv1.bn
        self.cv0 = Conv(w.in_channels, c, w.kernel_size[0], w.stride[0])
        self.cv1 = Conv(w.in_channels, c, w.kernel_size[0], w.stride[0])
        for dst, sl in ((self.cv0, slice(0, c)), (self.cv1, slice(c, 2 * c))):
            dst.conv.weight.data = w.weight.data[sl].clone()
            for name in ("weight", "bias", "running_mean", "running_var"):
                getattr(dst.bn, name).data = getattr(bn, name).data[sl].clone()
            dst.bn.eps, dst.bn.momentum = bn.eps, bn.momentum
            dst.act = old.cv1.act
        self.cv2, self.m = old.cv2, old.m
        for attr in ("i", "f", "type", "np"):  # bookkeeping DetectionModel.forward relies on
            if hasattr(old, attr):
                setattr(self, attr, getattr(old, attr))

    def forward(self, x):
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


def remove_splits(net) -> int:
    """Replace every C2f-family block (C3k2 in YOLO11) of an Ultralytics DetectionModel in place."""
    from ultralytics.nn.modules.block import C2f

    n = 0
    for i, layer in enumerate(net.model):
        if isinstance(layer, C2f):
            net.model[i] = SplitFreeC2f(layer)
            n += 1
    return n
