import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "icon_captioner"))

from analyze_errors import analyze  # noqa: E402


def test_analyze_tiny_example():
    teacher = ["a", "a", "b", "other", "other", "c"]
    variant = ["a", "other", "a", "b", "other", "c"]
    datasets = ["x", "x", "y", "y", "y", "x"]
    r = analyze(teacher, variant, datasets, {"a": 50, "b": 500, "c": 2000})
    assert r["n"] == 6 and r["label_agreement"] == 0.5
    assert r["error_types"] == {"label_to_other": 0.1667, "other_to_label": 0.1667, "label_to_different_label": 0.1667}
    assert r["by_dataset"] == {"x": {"n": 3, "label_agreement": 0.6667}, "y": {"n": 3, "label_agreement": 0.3333}}
    assert r["by_teacher_label_frequency"] == {
        "under_100": {"n": 2, "label_agreement": 0.5}, "300_to_999": {"n": 1, "label_agreement": 0.0},
        "1000_plus": {"n": 1, "label_agreement": 1.0}, "other": {"n": 2, "label_agreement": 0.5}}
    assert r["top_confusions"][0]["count"] == 1 and len(r["top_confusions"]) == 3
    assert r["worst_labels"] == []
