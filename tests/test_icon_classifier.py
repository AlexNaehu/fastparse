import json

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper

from fastparse.components.base import Captioner
from fastparse.components.icon_classifier import IconClassifierCaptioner, crop_icons
from fastparse.timing import StageTimer

LABELS = ["red", "green", "blue"]


@pytest.fixture
def weights(tmp_path):
    """Dominant-color model: mean over H and W gives one logit per channel."""
    node = helper.make_node("ReduceMean", ["crops"], ["logits"], axes=[2, 3], keepdims=0)
    graph = helper.make_graph(
        [node], "dominant_color",
        [helper.make_tensor_value_info("crops", TensorProto.FLOAT, ["N", 3, 64, 64])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", 3])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, tmp_path / "model_int8.onnx")
    (tmp_path / "labels.json").write_text(json.dumps(LABELS))
    return tmp_path


@pytest.fixture
def image():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, :, 0][:, :30] = 255  # red band
    img[:, :, 1][:, 30:60] = 255  # green band
    img[:, :, 2][:, 60:] = 255  # blue band
    return img


class CountingSession:
    def __init__(self, session):
        self.session, self.calls = session, 0

    def run(self, *args, **kwargs):
        self.calls += 1
        return self.session.run(*args, **kwargs)


def test_crop_matches_direct_resize(image):
    boxes = np.array([[0.1, 0.2, 0.55, 0.9]])
    crop = crop_icons(image, boxes)
    assert crop.shape == (1, 64, 64, 3) and crop.dtype == np.uint8
    np.testing.assert_array_equal(crop[0], cv2.resize(image[20:90, 10:55], (64, 64)))


def test_empty_box_is_zeros_and_keeps_alignment(image):
    boxes = np.array([[0.0, 0.0, 0.2, 1.0], [0.5, 0.5, 0.5, 0.9], [0.7, 0.0, 1.0, 1.0]])
    crops = crop_icons(image, boxes)
    assert crops.shape[0] == 3 and not crops[1].any() and crops[0].any() and crops[2].any()


def test_dominant_color_in_box_order(weights, image):
    cap = IconClassifierCaptioner(weights)
    boxes = np.array([[0.0, 0, 0.25, 1], [0.35, 0, 0.55, 1], [0.7, 0, 1, 1]])
    assert cap.caption(image, boxes, StageTimer()) == ["red", "green", "blue"]


def test_zero_boxes_never_touches_session(weights, image):
    cap = IconClassifierCaptioner(weights)
    cap.session = CountingSession(cap.session)
    assert cap.caption(image, np.zeros((0, 4)), StageTimer()) == []
    assert cap.session.calls == 0


def test_300_boxes_one_session_run(weights, image):
    cap = IconClassifierCaptioner(weights)
    cap.session = CountingSession(cap.session)
    boxes = np.tile([0.7, 0, 1, 1], (300, 1))
    assert cap.caption(image, boxes, StageTimer()) == ["blue"] * 300
    assert cap.session.calls == 1


def test_stages_recorded(weights, image):
    timer = StageTimer()
    IconClassifierCaptioner(weights).caption(image, np.array([[0, 0, 1, 1]]), timer)
    assert {"caption", "caption.crop", "caption.inference"} <= set(timer.ms)


def test_model_files_exist_and_protocol(weights):
    cap = IconClassifierCaptioner(weights)
    assert isinstance(cap, Captioner) and cap.name == "icon_classifier_int8"
    assert sorted(p.name for p in cap.model_files()) == ["labels.json", "model_int8.onnx"]
    assert all(p.exists() for p in cap.model_files())


def test_degenerate_box_keeps_caption_alignment(weights, image):
    boxes = np.array([[0.0, 0, 0.25, 1], [0.5, 0.2, 0.5, 0.8], [0.7, 0, 1, 1]])
    result = IconClassifierCaptioner(weights).caption(image, boxes, StageTimer())
    assert len(result) == 3 and result[0] == "red" and result[2] == "blue"


def test_session_threads_follow_torch(weights):
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        cap = IconClassifierCaptioner(weights)
    finally:
        torch.set_num_threads(before)
    assert cap.session.get_session_options().intra_op_num_threads == 2


def test_cuda_without_the_cuda_provider_raises(weights, monkeypatch):
    class CpuOnlySession:
        def __init__(self, *args, **kwargs):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(ort, "InferenceSession", CpuOnlySession)
    with pytest.raises(RuntimeError, match="onnxruntime-gpu"):
        IconClassifierCaptioner(weights, device="cuda")
