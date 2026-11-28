"""Test data manifest.

``data/manifest.json`` lists every screenshot once:

    {"images": [{"id": "excel_01", "image": "screens/excel_01.png",
                 "label": "labels/excel_01.json",   # ParseResult JSON, or null if unlabeled
                 "split": "test",                    # test | val | train | dev
                 "app": "Excel", "complexity": "busy", "scale": 1,
                 "source": "gold"}],                 # gold (hand-checked) | ax (accessibility tree) | ...
     "sequences": [{"id": "slack_typing_01", "dir": "sequences/slack_typing_01",
                    "split": "test", "app": "Slack", "kind": "typing"}]}

Paths are relative to data/. The test split is frozen: nobody trains on it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from fastparse import paths
from fastparse.schema import ParseResult


@dataclass
class Sample:
    id: str
    image_path: Path
    label_path: Path | None
    split: str
    app: str
    complexity: str
    scale: float
    source: str

    def load_image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")

    def load_label(self) -> ParseResult | None:
        return ParseResult.load(self.label_path) if self.label_path else None


def load_manifest(path: Path = paths.DATA / "manifest.json") -> dict:
    return json.loads(Path(path).read_text())


def load_samples(split: str | None = None, manifest: Path = paths.DATA / "manifest.json",
                 labeled_only: bool = False) -> list[Sample]:
    root = Path(manifest).parent
    out = []
    for e in load_manifest(manifest)["images"]:
        if split and e["split"] != split:
            continue
        if labeled_only and not e.get("label"):
            continue
        out.append(Sample(id=e["id"], image_path=root / e["image"],
                          label_path=root / e["label"] if e.get("label") else None,
                          split=e["split"], app=e.get("app", "?"), complexity=e.get("complexity", "?"),
                          scale=float(e.get("scale", 1)), source=e.get("source", "?")))
    return out
