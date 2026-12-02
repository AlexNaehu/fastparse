import importlib.util
from pathlib import Path

import pytest

from fastparse import paths
from fastparse.pipeline import PIPELINES, Pipeline, build_pipeline

LEVELS = ["none", "light", "medium", "heavy"]
FLORENCE = {f"florence2_{lvl}{suffix}": (lvl, suffix == "_int8") for lvl in LEVELS for suffix in ("", "_int8")}
CLASSIFIER_DIR = paths.WEIGHTS / "icon_captioner" / "classifier"


class Stub:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


@pytest.fixture
def stubs(monkeypatch):
    class Detector(Stub): pass
    class OCR(Stub): pass
    class Baseline(Stub): pass
    class Compressed(Stub): pass
    class Classifier(Stub): pass

    monkeypatch.setattr("fastparse.components.omniparser_v2.YoloDetector", Detector)
    monkeypatch.setattr("fastparse.components.omniparser_v2.EasyOCRFullScreen", OCR)
    monkeypatch.setattr("fastparse.components.omniparser_v2.Florence2Captioner", Baseline)
    monkeypatch.setattr("fastparse.components.florence2_compressed.CompressedFlorence2Captioner", Compressed)
    monkeypatch.setattr("fastparse.components.icon_classifier.IconClassifierCaptioner", Classifier)
    return Compressed, Classifier


def test_every_name_is_registered():
    assert set(FLORENCE) | {"icon_classifier", "icon_classifier_fp32"} <= set(PIPELINES)


@pytest.mark.parametrize("name", [*FLORENCE, "icon_classifier", "icon_classifier_fp32"])
@pytest.mark.parametrize("device", ["cpu", "mps", "cuda:0"])
def test_same_detector_ocr_and_merge_as_baseline(stubs, name, device):
    base, p = build_pipeline("omniparser_v2", device=device), build_pipeline(name, device=device)
    assert isinstance(p, Pipeline) and p.name == name and p.device == device and p.merge_iou == base.merge_iou == 0.7
    for part in ("detector", "ocr"):
        a, b = getattr(base, part), getattr(p, part)
        assert type(a) is type(b) and (a.args, a.kwargs) == (b.args, b.kwargs)


@pytest.mark.parametrize("name", FLORENCE)
def test_florence_levels_get_their_weights_dir(stubs, name):
    level, int8 = FLORENCE[name]
    cap = build_pipeline(name, device="cpu").captioner
    assert isinstance(cap, stubs[0])
    assert cap.args == (paths.WEIGHTS / "icon_captioner" / "florence2" / level,)
    assert cap.kwargs == {"device": "cpu", "int8": int8}


@pytest.mark.parametrize("device,precision", [("cpu", "int8"), ("mps", "int8"), ("cuda:0", "fp32")])
def test_icon_classifier_precision_follows_device(stubs, device, precision):
    cap = build_pipeline("icon_classifier", device=device).captioner
    assert isinstance(cap, stubs[1])
    assert cap.args == (CLASSIFIER_DIR,) and cap.kwargs == {"device": device, "precision": precision}


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_icon_classifier_fp32_is_always_fp32(stubs, device):
    cap = build_pipeline("icon_classifier_fp32", device=device).captioner
    assert cap.args == (CLASSIFIER_DIR,) and cap.kwargs == {"device": device, "precision": "fp32"}


def load_script():
    path = Path(__file__).resolve().parents[1] / "experiments" / "icon_captioner" / "eval_agreement.py"
    spec = importlib.util.spec_from_file_location("eval_agreement", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_agreement_on_a_hand_made_example():
    label_map = {"home": "home", "house": "home", "search": "search", "magnifier": "search"}
    teacher = ["Home", "House", "Search", "weird thing"]  # labels: home, home, search, other
    variant = ["home.", "blah", "magnifier", "search"]  # labels: home, other, search, search
    unseen = [True, True, False, True]
    m = load_script().agreement(teacher, variant, label_map, unseen)
    assert m.pop("unseen") == pytest.approx({
        "n": 3, "exact_match": 1 / 3, "label_agreement": 1 / 3,
        "teacher_other_rate": 1 / 3, "variant_other_rate": 1 / 3,
        "label_agreement_excl_teacher_other": 1 / 2,  # rows 0 and 1
    }, abs=1e-4)
    assert m == pytest.approx({
        "n": 4, "exact_match": 1 / 4, "label_agreement": 2 / 4,
        "teacher_other_rate": 1 / 4, "variant_other_rate": 1 / 4,
        "label_agreement_excl_teacher_other": 2 / 3,  # rows 0-2; row 3 has an `other` teacher
    }, abs=1e-4)


def test_agreement_without_unseen_mask_has_no_unseen_block():
    m = load_script().agreement(["a"], ["a"], {"a": "a"})
    assert m["exact_match"] == 1.0 and "unseen" not in m
