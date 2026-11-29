import numpy as np
import pytest

from fastparse.eval.metrics import _norm_label
from fastparse.icon_labels import OTHER, build_label_map, normalize_caption, to_label

VECS = {
    "gear": [1.0, 0.0, 0.0],
    "cog": [0.99, 0.1, 0.0],
    "settings": [0.98, 0.15, 0.0],
    "wrench": [0.0, 1.0, 0.0],
    "tool": [0.1, 0.99, 0.0],
    "banana": [0.0, 0.0, 1.0],
    "cogs": [0.995, 0.05, 0.0],
}


def embed(texts):
    m = np.array([VECS[t] for t in texts], dtype=float)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


KW = dict(min_caption_count=5, min_label_count=1)


def test_similar_captions_merge_under_most_frequent_name():
    m = build_label_map({"cog": 10, "gear": 50, "settings": 20}, embed, **KW)
    assert m == {"gear": "gear", "cog": "gear", "settings": "gear"}


def test_rare_caption_within_threshold_joins_cluster_far_one_is_other():
    m = build_label_map({"gear": 50, "cog": 10, "wrench": 30, "cogs": 2, "banana": 2}, embed, **KW)
    assert m["cogs"] == "gear"
    assert m["banana"] == OTHER


def test_extra_captions_are_mapped_and_far_one_is_other():
    m = build_label_map({"gear": 50, "wrench": 30}, embed, extra_captions=["cog", "banana"], **KW)
    assert m["cog"] == "gear" and m["banana"] == OTHER


def test_override_merges_two_clusters():
    counts = {"gear": 50, "wrench": 30, "tool": 6, "cogs": 3}
    m = build_label_map(counts, embed, overrides={"wrench": "gear"}, **KW)
    assert m["wrench"] == m["tool"] == m["gear"] == m["cogs"] == "gear"


def test_override_renames_and_drops():
    m = build_label_map({"gear": 50, "wrench": 30, "banana": 20}, embed, overrides={"gear": "cog", "banana": "other"}, **KW)
    assert m["gear"] == "cog" and m["wrench"] == "wrench" and m["banana"] == OTHER


def _assert_labels_are_fixed_points(m):
    for label in set(m.values()):
        assert to_label(label, m) == label


def test_renamed_label_maps_to_itself():
    m = build_label_map({"gear": 50, "wrench": 30}, embed, overrides={"gear": "cog"}, **KW)
    assert m["gear"] == "cog" and m["cog"] == "cog"
    _assert_labels_are_fixed_points(m)


def test_override_chain_collapses_to_one_class():
    m = build_label_map({"gear": 50, "wrench": 30, "banana": 20}, embed, overrides={"wrench": "gear", "gear": "cog"}, **KW)
    assert m["gear"] == m["wrench"] == "cog"
    assert set(m.values()) == {"cog", "banana"}
    _assert_labels_are_fixed_points(m)


def test_override_cycle_raises():
    with pytest.raises(ValueError, match="gear"):
        build_label_map({"gear": 50, "wrench": 30}, embed, overrides={"gear": "wrench", "wrench": "gear"}, **KW)


def test_caption_exactly_at_threshold_is_other():
    m = build_label_map({"gear": 50}, embed, distance_threshold=1.0, extra_captions=["banana"], **KW)
    assert m["banana"] == OTHER


def test_cluster_under_min_label_count_becomes_other():
    m = build_label_map({"gear": 50, "cog": 10, "wrench": 8}, embed, min_caption_count=5, min_label_count=20)
    assert m == {"gear": "gear", "cog": "gear", "wrench": OTHER}


def test_max_labels_keeps_the_largest():
    m = build_label_map({"gear": 50, "wrench": 30, "banana": 20}, embed, max_labels=2, **KW)
    assert m == {"gear": "gear", "wrench": "wrench", "banana": OTHER}


def test_empty_caption_is_other_and_no_frequent_captions_is_fine():
    assert build_label_map({"": 100, "gear": 1}, embed, extra_captions=["cog"], **KW) == {"": OTHER, "gear": OTHER, "cog": OTHER}


def test_to_label_unseen_caption_is_other():
    assert to_label("never seen", {"gear": "gear"}) == OTHER
    assert to_label("gear", {"gear": "gear"}) == "gear"


def test_normalize_caption_agrees_with_eval_norm_label():
    for s in ["Gear Icon!", "  a-b_c 12 ", "", "Wi-Fi (on)", "ÉCLAIR"]:
        assert normalize_caption(s) == _norm_label(s)


def test_caption_override_splits_a_merged_cluster():
    m = build_label_map({"gear": 50, "cog": 20, "settings": 10}, embed, caption_overrides={"cog": "cog"}, **KW)
    assert m["gear"] == m["settings"] == "gear" and m["cog"] == "cog"
    _assert_labels_are_fixed_points(m)


def test_caption_override_to_existing_label_joins_it():
    m = build_label_map({"gear": 50, "wrench": 30, "banana": 20}, embed, caption_overrides={"banana": "wrench"}, **KW)
    assert m["banana"] == m["wrench"] == "wrench"


def test_caption_override_target_follows_cluster_overrides():
    m = build_label_map({"gear": 50, "wrench": 30, "banana": 20}, embed, overrides={"wrench": "gear"},
                        caption_overrides={"banana": "wrench"}, **KW)
    assert m["banana"] == "gear"


def test_pinned_label_under_min_label_count_is_other():
    m = build_label_map({"gear": 50, "cog": 8}, embed, min_caption_count=5, min_label_count=20, caption_overrides={"cog": "cog"})
    assert m == {"gear": "gear", "cog": OTHER}


def test_unknown_override_keys_raise():
    with pytest.raises(ValueError, match="nope"):
        build_label_map({"gear": 50}, embed, overrides={"nope": "other"}, **KW)
    with pytest.raises(ValueError, match="nope"):
        build_label_map({"gear": 50}, embed, caption_overrides={"nope": "gear"}, **KW)
