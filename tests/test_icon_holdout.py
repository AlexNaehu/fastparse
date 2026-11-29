import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "icon_captioner"))

# build_icon_dataset imports torch and the pipeline at module level, which is fine offline (no weights loaded).
from build_icon_dataset import split_of  # noqa: E402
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
