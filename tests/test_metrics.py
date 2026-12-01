"""Sanity checks for the shared metrics: perfect predictions score perfectly,
missing things are penalized, and the small-element rule uses logical pixels."""
import numpy as np
import pytest

from fastparse.components.base import Detections
from fastparse.eval import metrics
from fastparse.schema import Element, ParseResult


def _label(elements, w=1000, h=500):
    return ParseResult(elements=elements, width=w, height=h)


def _det(boxes, scores=None):
    boxes = np.array(boxes, dtype=np.float64).reshape(-1, 4)
    return Detections(boxes=boxes, scores=np.ones(len(boxes)) if scores is None else np.array(scores),
                      labels=["icon"] * len(boxes))


BIG = [0.10, 0.10, 0.30, 0.40]  # 200 x 150 px
SMALL = [0.50, 0.50, 0.52, 0.54]  # 20 x 20 px at scale 1


def test_iou_and_greedy_match():
    a = np.array([[0, 0, 1, 1], [2, 2, 3, 3]], dtype=float)
    b = np.array([[0, 0, 1, 1], [0.5, 0, 1.5, 1]], dtype=float)
    ious = metrics.iou_matrix(a, b)
    assert ious[0, 0] == pytest.approx(1.0)
    assert ious[0, 1] == pytest.approx(1 / 3)
    assert ious[1].max() == 0
    # The higher-scoring prediction claims the GT box first.
    m = metrics.greedy_match(a, b, scores=np.array([0.2, 0.9]), thr=0.3)
    assert list(m) == [1, -1]


def test_detector_perfect_and_missed_small():
    label = _label([Element(0, "icon", BIG, True), Element(1, "icon", SMALL, True),
                    Element(2, "text", [0.6, 0.6, 0.9, 0.7], False)])  # not interactable: not a target
    perfect = _det([BIG, SMALL])
    r = metrics.detector_metrics([(label, perfect, perfect, 1.0)])
    assert r["gt_boxes"] == 2 and r["gt_small"] == 1
    assert r["recall@0.5"] == 1 and r["recall_small@0.5"] == 1 and r["precision@0.5"] == 1
    assert r["mAP@0.5"] == pytest.approx(1.0)

    missed_small = _det([BIG])
    r = metrics.detector_metrics([(label, missed_small, missed_small, 1.0)])
    assert r["recall@0.5"] == 0.5 and r["recall_small@0.5"] == 0


def test_map_counts_more_than_100_boxes_per_screen():
    # 150 non-overlapping boxes on one screen, predicted perfectly: every mAP must be 1.0. pycocotools'
    # stats[0] caps detections at 100 per image, which used to report mAP@0.5:0.95 = 100/150.
    boxes = [[0.01 + 0.066 * (i % 15), 0.01 + 0.099 * (i // 15),
              0.06 + 0.066 * (i % 15), 0.09 + 0.099 * (i // 15)] for i in range(150)]
    label = _label([Element(i, "icon", b, True) for i, b in enumerate(boxes)], w=2000, h=1000)
    d = _det(boxes, scores=np.linspace(1.0, 0.5, 150))
    r = metrics.detector_metrics([(label, d, d, 1.0)])
    assert r["gt_boxes"] == 150
    assert r["mAP@0.5"] == pytest.approx(1.0)
    assert r["mAP@0.5:0.95"] == pytest.approx(1.0)


def test_small_uses_logical_pixels():
    # 40 x 40 px at scale 2 is 20 x 20 logical px: small. At scale 1 it is not.
    box = [0.0, 0.0, 0.04, 0.08]
    label = _label([Element(0, "icon", box, True)])
    d = _det([box])
    assert metrics.detector_metrics([(label, d, d, 2.0)])["gt_small"] == 1
    assert metrics.detector_metrics([(label, d, d, 1.0)])["gt_small"] == 0


def test_ocr_cer_counts_missing_text():
    label = _label([Element(0, "button", [0.1, 0.1, 0.3, 0.2], True, text="Send"),
                    Element(1, "text", [0.5, 0.5, 0.9, 0.6], False, text="Hello world")])
    exact = _label([Element(0, "text", [0.12, 0.12, 0.28, 0.18], False, text="Send"),
                    Element(1, "text", [0.5, 0.5, 0.7, 0.6], False, text="Hello"),
                    Element(2, "text", [0.7, 0.5, 0.9, 0.6], False, text="world")])
    r = metrics.ocr_metrics([(label, exact)])
    assert r["CER"] == 0 and r["text_recall"] == 1  # split words are joined in reading order

    only_send = _label([Element(0, "text", [0.12, 0.12, 0.28, 0.18], False, text="Sand")])
    r = metrics.ocr_metrics([(label, only_send)])
    assert r["text_recall"] == 0.5
    assert r["CER"] == pytest.approx((1 + 11) / (4 + 11))  # 1 substitution + all of "Hello world" deleted


def test_contained_match_credits_a_padded_box_but_not_a_group():
    gt = np.array([[0.10, 0.10, 0.20, 0.14],    # a pill tab's text
                   [0.50, 0.50, 0.52, 0.53],    # a toolbar glyph
                   [0.70, 0.10, 0.75, 0.14],    # two links one box covers
                   [0.70, 0.20, 0.75, 0.24]])
    pred = np.array([[0.08, 0.06, 0.22, 0.18],  # the whole pill: IoU 0.24
                     [0.49, 0.49, 0.53, 0.54],  # the button around the glyph: IoU 0.3
                     [0.68, 0.08, 0.77, 0.26]])  # the group
    assert list(metrics.greedy_match(gt, pred, None)) == [-1, -1, -1, -1]
    assert list(metrics.contained_match(gt, pred, None)) == [0, 1, -1, -1]
    # Click center: the group box's center (0.725, 0.17) falls between the two links, so it hits neither.
    assert list(metrics.click_match(gt, pred)) == [0, 1, -1, -1]


def test_contained_match_keeps_iou_matches_and_uses_each_box_once():
    gt = np.array([[0.1, 0.1, 0.3, 0.3], [0.12, 0.12, 0.18, 0.18]])
    pred = np.array([[0.1, 0.1, 0.3, 0.3]])
    # The box IoU-matches the big element; it also holds the small one, but it is used.
    assert list(metrics.contained_match(gt, pred, None)) == [0, -1]


def test_click_match_one_element_per_box():
    gt = np.array([[0.1, 0.1, 0.3, 0.3], [0.15, 0.15, 0.25, 0.25]])  # a card and a button inside it
    pred = np.array([[0.14, 0.14, 0.26, 0.26]])
    assert list(metrics.click_match(gt, pred)) == [-1, 0]  # the smallest element under the center


def test_detector_metrics_reports_contained_and_click_recall():
    label = _label([Element(0, "button", [0.10, 0.10, 0.20, 0.14], True, text="All Models")])
    d = _det([[0.08, 0.06, 0.22, 0.18]])
    r = metrics.detector_metrics([(label, d, d, 1.0)])
    assert r["recall@0.5"] == 0 and r["recall_contained"] == 1 and r["recall_click"] == 1


def test_best_substring_matches_brute_force():
    from rapidfuzz.distance import Levenshtein

    rng = np.random.default_rng(0)
    for _ in range(300):
        ref = "".join(rng.choice(list("abc "), rng.integers(1, 7)))
        hyp = "".join(rng.choice(list("abc "), rng.integers(0, 12)))
        d, s, e = metrics.best_substring(ref, hyp)
        brute = min(Levenshtein.distance(ref, hyp[i:j]) for i in range(len(hyp) + 1) for j in range(i, len(hyp) + 1))
        assert d == brute == Levenshtein.distance(ref, hyp[s:e])
    assert metrics.best_substring("heading", "List group item heading Tues") == (0, 16, 23)
    assert metrics.best_substring("date.", "below the heading and date_")[0] == 1
    assert metrics.best_substring("abc", "") == (3, 0, 0)


# A list row as OmniParser's merge returns it: four labeled lines, one detector box holding all their text.
ROW = [Element(0, "text", [0.10, 0.10, 0.40, 0.14], False, text="List group item heading"),
       Element(1, "text", [0.80, 0.10, 0.86, 0.14], False, text="Tues"),
       Element(2, "text", [0.10, 0.15, 0.60, 0.19], False, text="Some placeholder content in a paragraph"),
       Element(3, "text", [0.10, 0.20, 0.40, 0.24], False, text="below the heading and date.")]
ROW_BOX = [0.08, 0.08, 0.90, 0.26]  # its center (0.49, 0.17) falls in line 2 only


def test_contained_credits_a_merged_row():
    text = "List group item heading Tues Some placeholder content in a paragraph below the heading and date."
    r = metrics.ocr_metrics([(_label(ROW), _label([Element(0, "icon", ROW_BOX, True, text=text)]))])
    assert r["text_recall"] == 0.25 and r["CER"] > 1  # strict: line 2 gets the whole row, the rest missed
    assert r["CER_contained"] == 0 and r["text_recall_contained"] == 1
    assert r["pred_chars_unused"] == 0


def test_contained_credits_a_wide_box_with_one_word():
    label = _label([Element(0, "text", [0.10, 0.10, 0.20, 0.14], False, text="Dashboard")])
    wide = _label([Element(0, "icon", [0.05, 0.08, 0.40, 0.16], True, text="Dashboard")])  # center x 0.225: outside
    r = metrics.ocr_metrics([(label, wide)])
    assert r["text_recall"] == 0 and r["CER"] == 1
    assert r["text_recall_contained"] == 1 and r["CER_contained"] == 0


def test_contained_still_penalizes_wrong_text():
    label = _label([Element(0, "text", [0.10, 0.10, 0.20, 0.14], False, text="Dashboard")])
    misread = _label([Element(0, "icon", [0.05, 0.08, 0.40, 0.16], True, text="Dashbored")])
    assert metrics.ocr_metrics([(label, misread)])["CER_contained"] == pytest.approx(2 / 9)
    # Unlabeled text beside the line on the same wide box (a logo's name) is unused, not charged to the line.
    logo = _label([Element(0, "icon", [0.05, 0.08, 0.40, 0.16], True, text="docker Dashboard")])
    r = metrics.ocr_metrics([(label, logo)])
    assert r["CER_contained"] == 0 and r["pred_chars_unused"] == len("docker")
    # A box holding two lines whose text is neither: both missed, as all deletions, and the text is unused.
    label = _label(ROW[:2])
    junk = _label([Element(0, "icon", ROW_BOX, True, text="Settings")])
    r = metrics.ocr_metrics([(label, junk)])
    assert r["text_recall_contained"] == 0 and r["CER_contained"] == 1
    assert r["pred_chars_unused"] == len("Settings")
    # One line read badly inside the row: that line pays its own edits, the others still match exactly.
    text = "List group item heading Tues Some placeholdr contnt in a paragraph below the heading and date."
    r = metrics.ocr_metrics([(_label(ROW), _label([Element(0, "icon", ROW_BOX, True, text=text)]))])
    chars = sum(len(e.text) for e in ROW)
    assert r["CER_contained"] == pytest.approx(2 / chars) and r["text_recall_contained"] == 1


def test_contained_never_counts_one_reading_twice():
    label = _label([Element(0, "button", [0.10, 0.10, 0.20, 0.14], True, text="Edit"),
                    Element(1, "button", [0.10, 0.20, 0.20, 0.24], True, text="Edit")])
    once = _label([Element(0, "icon", [0.05, 0.05, 0.30, 0.30], True, text="Edit")])
    r = metrics.ocr_metrics([(label, once)])
    assert r["text_recall_contained"] == 0.5 and r["CER_contained"] == 0.5
    twice = _label([Element(0, "icon", [0.05, 0.05, 0.30, 0.30], True, text="Edit Edit")])
    assert metrics.ocr_metrics([(label, twice)])["CER_contained"] == 0


def test_contained_equals_strict_for_tight_boxes():
    label = _label([Element(0, "button", [0.1, 0.1, 0.3, 0.2], True, text="Send"),
                    Element(1, "text", [0.5, 0.5, 0.9, 0.6], False, text="Hello world")])
    split_words = _label([Element(0, "text", [0.12, 0.12, 0.28, 0.18], False, text="Sand"),
                          Element(1, "text", [0.5, 0.5, 0.7, 0.6], False, text="Hello"),
                          Element(2, "text", [0.7, 0.5, 0.9, 0.6], False, text="world"),
                          Element(3, "text", [0.0, 0.9, 0.1, 1.0], False, text="extra")])
    r = metrics.ocr_metrics([(label, split_words)])
    assert r["CER_contained"] == r["CER"] == pytest.approx(1 / 15)
    assert r["text_recall_contained"] == r["text_recall"] == 1
    assert r["pred_chars_unused"] == len("extra")


def test_icon_accuracy_with_label_map():
    label = _label([Element(0, "icon", BIG, True, caption="settings")])
    pred = _label([Element(0, "icon", BIG, True, caption="A gear icon.")])
    assert metrics.icon_metrics([(label, pred)])["label_accuracy"] == 0
    assert metrics.icon_metrics([(label, pred)], {"a gear icon": "settings"})["label_accuracy"] == 1


def test_schema_roundtrip(tmp_path):
    r = ParseResult(elements=[Element(0, "icon", BIG, True, caption="menu")], width=10, height=10)
    r.validate()
    r.save(tmp_path / "x.json")
    assert ParseResult.load(tmp_path / "x.json").to_dict() == r.to_dict()
    with pytest.raises(ValueError):
        Element(1, "icon", [0.5, 0.5, 0.4, 0.6], True).validate()
