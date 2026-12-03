"""Finder/reader split, finder metrics, and the OCR benchmark CLI (with fake models, so no weights needed)."""
import json

import numpy as np
import pytest
from PIL import Image

from fastparse.components import ocr as ocr_pkg
from fastparse.components.base import TextItem
from fastparse.eval import metrics, ocr_bench
from fastparse.schema import Element, ParseResult
from fastparse.timing import StageTimer


def test_parse_spec():
    assert ocr_pkg.parse_spec("craft") == ("craft", {})
    assert ocr_pkg.parse_spec("craft:canvas_size=1280, mag_ratio=0.5,quantize=False") == (
        "craft", {"canvas_size": 1280, "mag_ratio": 0.5, "quantize": False})
    assert ocr_pkg.parse_spec("craft:weights=weights/craft_p50.pth") == ("craft", {"weights": "weights/craft_p50.pth"})
    with pytest.raises(ValueError):
        ocr_pkg.parse_spec("craft:oops")
    with pytest.raises(KeyError):
        ocr_pkg.build_finder("no_such_finder")


def test_quad_helpers():
    q = ocr_pkg.xyxy_to_quad(10, 20, 110, 40)
    assert ocr_pkg.is_axis_aligned(q)
    assert not ocr_pkg.is_axis_aligned([[10, 20], [110, 25], [110, 45], [10, 40]])
    np.testing.assert_allclose(ocr_pkg.quads_to_norm_xyxy([q], 200, 100), [[0.05, 0.2, 0.55, 0.4]])
    assert ocr_pkg.quads_to_norm_xyxy([], 200, 100).shape == (0, 4)


class FakeFinder:
    name = "fake"

    def __init__(self, device="cpu", boxes=((10, 10, 90, 30),)):
        self.boxes = boxes

    def find(self, image):
        return [ocr_pkg.xyxy_to_quad(*b) for b in self.boxes]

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
    ocr = ocr_pkg.SplitOCR(FakeFinder(), FakeReader())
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
    assert ocr_bench.gt_quads(label) == [ocr_pkg.xyxy_to_quad(20, 10, 100, 50)]


@pytest.fixture
def tiny_split(tmp_path, monkeypatch):
    """A one-screenshot labeled split and fake finder/reader in the registries."""
    (tmp_path / "screens").mkdir()
    Image.new("RGB", (200, 100), "white").save(tmp_path / "screens" / "s1.png")
    _label([Element(0, "text", [0.0, 0.0, 0.5, 0.5], False, text="Send")]).save(tmp_path / "s1.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": [{"id": "s1", "image": "screens/s1.png", "label": "s1.json",
                                                "split": "test", "complexity": "simple"}], "sequences": []}))
    monkeypatch.setitem(ocr_pkg.FINDERS, "fake", FakeFinder)
    monkeypatch.setitem(ocr_pkg.FINDERS, "craft", FakeFinder)  # the default --reference
    monkeypatch.setitem(ocr_pkg.READERS, "fake", FakeReader)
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

    finder = object.__new__(ocr_pkg.DetectorBoxFinder)
    finder.detector = FakeDetector()
    quads = finder.find(np.zeros((100, 200, 3), np.uint8))
    # pixels, top-to-bottom; the zero-width box is dropped
    assert [q[0] + q[2] for q in quads] == [[20, 10, 80, 30], [100, 50, 180, 80]]
    assert "yolo" in ocr_pkg.FINDERS


def test_bench_against_baseline_on_unlabeled_split(tiny_split, monkeypatch):
    tmp_path, manifest = tiny_split
    m = json.loads(manifest.read_text())
    m["images"][0].update(label=None, split="dev")
    manifest.write_text(json.dumps(m))
    monkeypatch.setattr(ocr_bench, "BASELINE_READER", "fake")
    base = _bench(tmp_path, manifest, "--split", "dev", "--labels", "baseline", "--finder", "craft")
    assert base["labels"] == "baseline" and base["run"].startswith("dev-vs-baseline__")
    assert base["reader_metrics"]["CER"] == 0 and base["finder_metrics"]["text_recall"] == 1.0
    monkeypatch.setitem(ocr_pkg.FINDERS, "far", lambda device="cpu": FakeFinder(boxes=((120, 60, 190, 90),)))
    other = _bench(tmp_path, manifest, "--split", "dev", "--labels", "baseline", "--finder", "far")
    assert other["finder_metrics"]["text_recall"] == 0.0 and other["reader_metrics"]["CER"] == 1.0


# --------------------------------------------------------------------------- real reader weights (skipped without them)

def _text_screen():
    """A synthetic screen with lines of several widths (so several padded-width groups) and their quads."""
    from PIL import ImageDraw, ImageFont

    img = Image.new("RGB", (900, 400), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    words = ["File", "Edit view", "Send message", "Settings and privacy", "The quick brown fox jumps over",
             "Q4 revenue 1,234.56", "OK", "Search the documentation for answers"]
    quads = []
    for i, w in enumerate(words):
        x, y = 20 + (i % 2) * 430, 15 + (i // 2) * 90
        x0, y0, x1, y1 = d.textbbox((x, y), w, font=font)
        d.text((x, y), w, fill="black", font=font)
        quads.append(ocr_pkg.xyxy_to_quad(x0 - 4, y0 - 4, x1 + 4, y1 + 4))
    quads.append([[600, 330], [800, 340], [798, 380], [598, 370]])  # a tilted (free) box, read last
    d.text((605, 340), "tilted", fill="black", font=font)
    return np.asarray(img), quads


def _needs_easyocr():
    pytest.importorskip("easyocr")
    if not (ocr_pkg._easyocr_dir() / "english_g2.pth").exists():
        pytest.skip("EasyOCR english_g2 weights not downloaded")


def test_fast_reader_matches_baseline_reader():
    """Batching lines by padded width must not change any line's text, score or box."""
    _needs_easyocr()
    img, quads = _text_screen()
    # quantize=False: what the baseline runs on a Mac. With "easyocr" the reader turns INT8 if anything earlier in
    # the process set torch's quantized engine (tests/test_florence2_compressed.py does), and scores would differ.
    base = ocr_pkg.build_reader("easyocr:quantize=False").read(img, quads)
    for spec in ("easyocr_fast", "easyocr_fast:batch_size=3", "easyocr_fast:batch_size=1"):
        fast = ocr_pkg.build_reader(spec).read(img, quads)
        assert [t.text for t in fast] == [t.text for t in base], spec
        assert [t.bbox for t in fast] == [t.bbox for t in base], spec
        np.testing.assert_allclose([t.score for t in fast], [t.score for t in base], atol=1e-4)
    assert any(t.text for t in base)


def test_onnx_fp32_reader_matches_fast_reader():
    _needs_easyocr()
    pytest.importorskip("onnxruntime")
    from fastparse import paths

    if not (paths.WEIGHTS / "ocr" / "reader" / "english_g2_fp32.onnx").exists():
        pytest.skip("run experiments/ocr/export_reader_onnx.py first")
    img, quads = _text_screen()
    fast = ocr_pkg.build_reader("easyocr_fast").read(img, quads)
    onnx = ocr_pkg.build_reader("easyocr_onnx:model=fp32").read(img, quads)
    assert [t.text for t in onnx] == [t.text for t in fast]
    np.testing.assert_allclose([t.score for t in onnx], [t.score for t in fast], atol=1e-3)
    with pytest.raises(FileNotFoundError):
        ocr_pkg.build_reader("easyocr_onnx:model=no_such_export")


def test_old_module_name_still_works():
    from fastparse.components import ocr_parts

    assert ocr_parts.build_reader is ocr_pkg.build_reader
    assert ocr_parts.READERS is ocr_pkg.READERS  # one registry, whichever name registers into it
    assert {"easyocr", "easyocr_fast", "easyocr_onnx"} <= set(ocr_pkg.READERS)
    assert {"craft", "paddle_db", "yolo"} <= set(ocr_pkg.FINDERS)


def test_onnx_reader_needs_no_pytorch_weights(monkeypatch):
    """The ONNX reader runs from its .onnx file alone: building an EasyOCR Reader (which loads english_g2.pth)
    would fail here."""
    pytest.importorskip("easyocr")
    pytest.importorskip("onnxruntime")
    from fastparse import paths

    if not (paths.WEIGHTS / "ocr" / "reader" / "english_g2_fp32.onnx").exists():
        pytest.skip("no ONNX reader in weights/ocr/reader/")
    import easyocr

    def no_reader(*a, **k):
        raise AssertionError("easyocr_onnx built an easyocr.Reader")

    monkeypatch.setattr(easyocr, "Reader", no_reader)
    img, quads = _text_screen()
    items = ocr_pkg.build_reader("easyocr_onnx:model=fp32").read(img, quads)
    assert any(t.text for t in items)


def test_training_batches_match_reader_preprocessing():
    """experiments/ocr/train_reader.py builds batches with the readers' own batch_tensor (EasyOCR's AlignCollate)."""
    pytest.importorskip("easyocr")
    from fastparse.components.ocr import easyocr_lines as L

    img, quads = _text_screen()
    lines = L.line_crops(img, quads)
    assert lines and all(c.ndim == 2 and c.shape[0] == L.IMG_H for _, c, _ in lines[:-1])
    _, crop, width = lines[0]
    x = L.batch_tensor([crop, crop], width)
    assert tuple(x.shape) == (2, 1, L.IMG_H, width) and float(x.min()) >= -1 and float(x.max()) <= 1


def test_reader_charset_with_extra_classes():
    from fastparse.components.ocr.easyocr_lines import (BASE_CLASSES, EXTRA_CHARS, characters, converter,
                                                       greedy_texts, to_charset)

    assert len(characters()) == BASE_CLASSES - 1
    chars = characters(BASE_CLASSES + 1)
    assert chars[:-1] == characters() and chars[-1] == EXTRA_CHARS[0] == "°"
    # a target the base model can't write falls back to ASCII; the extended one keeps it
    assert to_charset("43° / 52°") == "43o / 52o"
    assert to_charset("43° / 52°", BASE_CLASSES + 1) == "43° / 52°"
    assert to_charset("Don’t — café") == "Don't - cafe"
    assert to_charset("日本") is None
    # greedy decoding picks the character list from the logits' class count
    logits = np.full((1, 3, BASE_CLASSES + 1), -10.0, dtype=np.float32)
    logits[0, 0, characters().index("4") + 1] = logits[0, 1, BASE_CLASSES] = logits[0, 2, 0] = 10.0
    assert greedy_texts(logits) == ["4°"]
    assert converter(BASE_CLASSES + 1).dict["°"] == BASE_CLASSES
