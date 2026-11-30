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
