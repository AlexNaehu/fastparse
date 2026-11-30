"""Finder/reader split, finder metrics, and the OCR benchmark CLI (with fake models, so no weights needed)."""
import json

import numpy as np
import pytest
from PIL import Image

from fastparse.components import ocr_parts
from fastparse.components.base import TextItem
from fastparse.eval import metrics, ocr_bench
from fastparse.schema import Element, ParseResult
from fastparse.timing import StageTimer


def test_parse_spec():
    assert ocr_parts.parse_spec("craft") == ("craft", {})
    assert ocr_parts.parse_spec("craft:canvas_size=1280, mag_ratio=0.5,quantize=False") == (
        "craft", {"canvas_size": 1280, "mag_ratio": 0.5, "quantize": False})
    assert ocr_parts.parse_spec("craft:weights=weights/craft_p50.pth") == ("craft", {"weights": "weights/craft_p50.pth"})
    with pytest.raises(ValueError):
        ocr_parts.parse_spec("craft:oops")
    with pytest.raises(KeyError):
        ocr_parts.build_finder("no_such_finder")


def test_quad_helpers():
    q = ocr_parts.xyxy_to_quad(10, 20, 110, 40)
    assert ocr_parts.is_axis_aligned(q)
    assert not ocr_parts.is_axis_aligned([[10, 20], [110, 25], [110, 45], [10, 40]])
    np.testing.assert_allclose(ocr_parts.quads_to_norm_xyxy([q], 200, 100), [[0.05, 0.2, 0.55, 0.4]])
    assert ocr_parts.quads_to_norm_xyxy([], 200, 100).shape == (0, 4)


class FakeFinder:
    name = "fake"

    def __init__(self, device="cpu", boxes=((10, 10, 90, 30),)):
        self.boxes = boxes

    def find(self, image):
        return [ocr_parts.xyxy_to_quad(*b) for b in self.boxes]

    def model_files(self):
        return []


class FakeReader:
    name = "fake"

    def __init__(self, device="cpu", text="Send"):
        self.text = text

    def read(self, image, quads):
        h, w = image.shape[:2]
        return [TextItem(bbox=[q[0][0] / w, q[0][1] / h, q[2][0] / w, q[2][1] / h], text=self.text, score=1.0)
                for q in quads]

    def model_files(self):
        return []


def test_split_ocr_times_both_halves():
    ocr = ocr_parts.SplitOCR(FakeFinder(), FakeReader())
    timer = StageTimer()
    items = ocr.read(np.zeros((100, 200, 3), np.uint8), timer)
    assert [t.text for t in items] == ["Send"]
    assert {"ocr", "ocr.det", "ocr.rec"} <= set(timer.ms)
    assert ocr.name == "fake+fake"


def _label(elements, w=200, h=100):
    return ParseResult(elements=elements, width=w, height=h)


def test_finder_metrics():
    label = _label([Element(0, "text", [0.0, 0.0, 0.5, 0.5], False, text="a"),
                    Element(1, "text", [0.5, 0.5, 1.0, 1.0], False, text="b"),
                    Element(2, "icon", [0.0, 0.5, 0.5, 1.0], True)])  # no text: not a target
    pred = np.array([[0.1, 0.1, 0.4, 0.4], [0.1, 0.6, 0.4, 0.9]])  # finds "a"; second box is off-text
    m = metrics.finder_metrics([(label, pred, pred[:1])])
    assert m["gt_text_elements"] == 2 and m["text_recall"] == 0.5 and m["on_text_precision"] == 0.5
    assert m["ref_recall@0.5"] == 1.0 and m["ref_precision@0.5"] == 0.5
    assert "ref_recall@0.5" not in metrics.finder_metrics([(label, pred, None)])
    empty = metrics.finder_metrics([(label, np.zeros((0, 4)), None)])
    assert empty["text_recall"] == 0 and empty["boxes"] == 0


def test_gt_quads_round_outward():
    label = _label([Element(0, "text", [0.101, 0.101, 0.499, 0.499], False, text="hi"),
                    Element(1, "icon", [0, 0, 1, 1], True)])
    assert ocr_bench.gt_quads(label) == [ocr_parts.xyxy_to_quad(20, 10, 100, 50)]


@pytest.fixture
def tiny_split(tmp_path, monkeypatch):
    """A one-screenshot labeled split and fake finder/reader in the registries."""
    (tmp_path / "screens").mkdir()
    Image.new("RGB", (200, 100), "white").save(tmp_path / "screens" / "s1.png")
    _label([Element(0, "text", [0.0, 0.0, 0.5, 0.5], False, text="Send")]).save(tmp_path / "s1.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": [{"id": "s1", "image": "screens/s1.png", "label": "s1.json",
                                                "split": "test", "complexity": "simple"}], "sequences": []}))
    monkeypatch.setitem(ocr_parts.FINDERS, "fake", FakeFinder)
    monkeypatch.setitem(ocr_parts.FINDERS, "craft", FakeFinder)  # the default --reference
    monkeypatch.setitem(ocr_parts.READERS, "fake", FakeReader)
    monkeypatch.setattr(ocr_bench, "CACHE", tmp_path / "cache")
    return tmp_path, manifest


def _bench(tmp_path, manifest, *extra):
    out = tmp_path / "out"
    ocr_bench.main(["--manifest", str(manifest), "--reader", "fake", "--warmup", "0", "--repeats", "1",
                    "--out", str(out), *extra])
    (res,) = out.glob("*.json")
    res.rename(res.with_suffix(".done"))  # so the next run in the same test finds only its own file
    return json.loads(res.with_suffix(".done").read_text())


def test_bench_run_cache_gt(tiny_split):
    tmp_path, manifest = tiny_split
    run = _bench(tmp_path, manifest, "--finder", "fake", "--boxes", "run")
    assert set(run["speed"]["overall"]) == {"ocr", "ocr.det", "ocr.rec"}
    assert run["reader_metrics"]["CER"] == 0 and run["finder_metrics"]["text_recall"] == 1.0
    assert run["finder_metrics"]["ref_recall@0.5"] == 1.0

    cached = _bench(tmp_path, manifest, "--finder", "fake", "--boxes", "cache")
    assert "ocr.det" not in cached["speed"]["overall"]
    assert cached["reader_metrics"] == run["reader_metrics"]

    gt = _bench(tmp_path, manifest, "--boxes", "gt")
    assert gt["finder"] is None and "finder_metrics" not in gt and gt["reader_metrics"]["CER"] == 0


def test_aligned_scoring_ignores_overlapping_labels():
    # Two duplicated label boxes: the center rule would join both readings into each one.
    box = [0.1, 0.1, 0.5, 0.5]
    label = _label([Element(0, "link", box, True, text="Send"), Element(1, "text", box, False, text="Send"),
                    Element(2, "text", [0.6, 0.6, 0.9, 0.9], False, text="Cancel")])
    quads = ocr_bench.gt_quads(label)
    items = FakeReader().read(np.zeros((100, 200, 3), np.uint8), quads[:2])  # reader drops the third box
    pairs = ocr_bench.aligned_pairs(label, quads, items)
    assert pairs == [("Send", "Send"), ("Send", "Send"), ("Cancel", None)]
    m = metrics.cer_aligned(pairs)
    assert m["CER"] == pytest.approx(6 / 14) and m["read_rate"] == pytest.approx(2 / 3)
    assert metrics.ocr_metrics([(label, ocr_bench.as_parse(items, 200, 100))])["CER"] > m["CER"]


def test_detector_box_finder_converts_and_sorts():
    from fastparse.components.base import Detections

    class FakeDetector:
        def detect(self, image, timer, conf=None):
            boxes = np.array([[0.5, 0.5, 0.9, 0.8], [0.1, 0.1, 0.4, 0.3], [0.2, 0.2, 0.2, 0.4]], np.float32)
            return Detections(boxes=boxes, scores=np.ones(3), labels=["icon"] * 3)

        def model_files(self):
            return []

    finder = object.__new__(ocr_parts.DetectorBoxFinder)
    finder.detector = FakeDetector()
    quads = finder.find(np.zeros((100, 200, 3), np.uint8))
    # pixels, top-to-bottom; the zero-width box is dropped
    assert [q[0] + q[2] for q in quads] == [[20, 10, 80, 30], [100, 50, 180, 80]]
    assert "yolo" in ocr_parts.FINDERS


def test_bench_against_baseline_on_unlabeled_split(tiny_split, monkeypatch):
    tmp_path, manifest = tiny_split
    m = json.loads(manifest.read_text())
    m["images"][0].update(label=None, split="dev")
    manifest.write_text(json.dumps(m))
    monkeypatch.setattr(ocr_bench, "BASELINE_READER", "fake")
    base = _bench(tmp_path, manifest, "--split", "dev", "--labels", "baseline", "--finder", "craft")
    assert base["labels"] == "baseline" and base["run"].startswith("dev-vs-baseline__")
    assert base["reader_metrics"]["CER"] == 0 and base["finder_metrics"]["text_recall"] == 1.0
    monkeypatch.setitem(ocr_parts.FINDERS, "far", lambda device="cpu": FakeFinder(boxes=((120, 60, 190, 90),)))
    other = _bench(tmp_path, manifest, "--split", "dev", "--labels", "baseline", "--finder", "far")
    assert other["finder_metrics"]["text_recall"] == 0.0 and other["reader_metrics"]["CER"] == 1.0
