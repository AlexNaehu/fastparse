"""Per-stage wall-clock timing shared by every pipeline.

Stage names are dotted so they roll up: "ocr.det" and "ocr.rec" are both part
of "ocr". Every pipeline records a "total" stage around the whole parse.
"""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterator

import numpy as np


class StageTimer:
    def __init__(self, sync_cuda: bool = False):
        self.sync_cuda = sync_cuda
        self.ms: dict[str, float] = defaultdict(float)

    def _sync(self) -> None:
        if self.sync_cuda:
            import torch

            torch.cuda.synchronize()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self._sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.ms[name] += (time.perf_counter() - t0) * 1e3

    def add(self, name: str, ms: float) -> None:
        """Record a time measured elsewhere (e.g. a library's own timer)."""
        self.ms[name] += ms

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 3) for k, v in self.ms.items()}


def summarize(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Median and 90th percentile per stage across runs (missing stage = 0 ms)."""
    stages = sorted({k for r in runs for k in r})
    out = {}
    for s in stages:
        v = np.array([r.get(s, 0.0) for r in runs])
        out[s] = {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "n": len(v)}
    return out
