"""Shared output format for every FastParse component and for the test labels.

One format is used everywhere: a pipeline's output and a hand-labeled ground
truth file are both a ``ParseResult`` saved as JSON. That way the evaluation
script compares like with like, and nobody writes format converters.

Boxes are normalized ``[x1, y1, x2, y2]`` in ``[0, 1]`` relative to the full
screenshot, so results do not depend on screen resolution.

Example (matches the proposal)::

    {"id": 0, "type": "button", "bbox": [0.71, 0.18, 0.78, 0.23],
     "text": "Send", "interactable": true}
    {"id": 2, "type": "icon", "bbox": [0.02, 0.02, 0.05, 0.06],
     "caption": "hamburger menu", "interactable": true}
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Recommended vocabulary for ``Element.type``. OmniParser itself only emits
# "text" and "icon"; hand labels and accessibility-tree labels may be finer.
ELEMENT_TYPES = ("text", "icon", "button", "input", "checkbox", "link", "image", "menu", "other")


@dataclass
class Element:
    id: int
    type: str
    bbox: list[float]  # normalized [x1, y1, x2, y2]
    interactable: bool
    text: str | None = None  # text read inside the element (OCR or label)
    caption: str | None = None  # icon description or class label
    score: float | None = None  # model confidence, if any
    source: str | None = None  # which stage produced it, e.g. "ocr", "detector"

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Element":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def validate(self) -> None:
        x1, y1, x2, y2 = self.bbox
        if not (0.0 <= x1 <= x2 <= 1.0 and 0.0 <= y1 <= y2 <= 1.0):
            raise ValueError(f"element {self.id}: bbox {self.bbox} is not normalized xyxy")
        if self.type not in ELEMENT_TYPES:
            raise ValueError(f"element {self.id}: unknown type {self.type!r}; use one of {ELEMENT_TYPES}")


@dataclass
class ParseResult:
    elements: list[Element]
    width: int  # screenshot size in pixels
    height: int
    timings_ms: dict[str, float] = field(default_factory=dict)
    image: str | None = None
    # Free-form metadata. For labels: app, complexity, scale (2 for Retina), label_source.
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "width": self.width,
            "height": self.height,
            "meta": self.meta,
            "timings_ms": self.timings_ms,
            "elements": [e.to_dict() for e in self.elements],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ParseResult":
        return cls(
            elements=[Element.from_dict(e) for e in d.get("elements", [])],
            width=d["width"],
            height=d["height"],
            timings_ms=d.get("timings_ms", {}),
            image=d.get("image"),
            meta=d.get("meta", {}),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "ParseResult":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def validate(self) -> None:
        ids = [e.id for e in self.elements]
        if len(ids) != len(set(ids)):
            raise ValueError("element ids are not unique")
        for e in self.elements:
            e.validate()
