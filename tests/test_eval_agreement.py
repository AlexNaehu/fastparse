import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "icon_captioner"))

from eval_agreement import group_metrics, list_screens, agreement  # noqa: E402


def test_group_metrics_tiny_example():
    teacher, variant, groups = ["a", "b", "c"], ["a", "x", "c"], ["desktop", "desktop", "web"]
    label_map = {"a": "A", "b": "B", "c": "C"}
    overall = agreement(teacher, variant, label_map)
    assert overall["exact_match"] == 0.6667 and overall["label_agreement"] == 0.6667
    by_group = group_metrics(teacher, variant, groups, label_map)
    assert list(by_group) == ["desktop", "web"]
    assert by_group["desktop"]["n"] == 2 and by_group["desktop"]["exact_match"] == 0.5
    assert by_group["desktop"]["label_agreement"] == 0.5
    assert by_group["web"]["n"] == 1 and by_group["web"]["exact_match"] == 1.0
    assert "unseen" not in by_group["web"]


def test_list_screens_groups_and_exclude(tmp_path):
    for rel in ["desktop/a.png", "desktop/b.png", "web/c.png", "top.png"]:
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        Image.fromarray(np.zeros((2, 2, 3), np.uint8)).save(tmp_path / rel)
    rows, skipped = list_screens(tmp_path)
    assert [(i, g) for i, g, _ in rows] == [("desktop/a", "desktop"), ("desktop/b", "desktop"), ("top", "."), ("web/c", "web")]
    assert skipped == 0
    rows, skipped = list_screens(tmp_path, frozenset({"desktop/b", "missing"}))
    assert [i for i, _, _ in rows] == ["desktop/a", "top", "web/c"] and skipped == 1
