"""Helpers shared by the icon captioner evaluation scripts in experiments/icon_captioner/."""
import json

import numpy as np

from fastparse import paths

BATCH = 128


def rate(flags: list[bool]) -> float | None:
    return round(float(np.mean(flags)), 4) if flags else None


def save(filename: str, result: dict) -> None:
    out_dir = paths.RESULTS / "icon_captioner"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / filename).write_text(json.dumps(result, indent=1) + "\n")
