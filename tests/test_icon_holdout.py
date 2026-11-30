import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "icon_captioner"))

# build_icon_dataset imports torch and the pipeline at module level, which is fine offline (no weights loaded).
from build_icon_dataset import merge_parts, split_of  # noqa: E402
from build_labels import read_captions  # noqa: E402


def test_held_out_prefix_is_held_out():
    assert split_of("os_atlas/linux_desktop_0001") == "held_out"


def test_other_ids_get_a_deterministic_ordinary_split():
    ids = [f"os_atlas/windows_{i}" for i in range(200)] + ["os_atlas/linux", "ui_vision/linux_1"]
    splits = [split_of(i) for i in ids]
    assert set(splits) == {"train", "val", "test"}
    assert splits == [split_of(i) for i in ids]


def test_read_captions_skips_held_out_rows(tmp_path):
    rows = [{"split": "train", "caption": "Gear!"}, {"split": "held_out", "caption": "secret"},
            {"split": "test", "caption": "Cog"}]
    path = tmp_path / "meta.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert read_captions(path) == [("train", "gear"), ("test", "cog")]


def test_merge_parts_drops_icons_of_screens_not_in_the_index():
    def part(*ids):
        meta = [{"screen_id": i} for i in ids]
        return np.array([[[[ord(i[-1])]]] for i in ids], np.uint8), meta, list(ids)

    crops, meta = merge_parts([part("a", "b"), part("c", "b")], {"a", "c"})
    assert [m["screen_id"] for m in meta] == ["a", "c"]
    assert crops.ravel().tolist() == [ord("a"), ord("c")]
