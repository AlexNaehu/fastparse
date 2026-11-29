import importlib.util
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, numpy_helper
from torch import nn

from fastparse.components.icon_classifier import IconClassifierCaptioner

SPEC = importlib.util.spec_from_file_location(
    "export_classifier", Path(__file__).parents[1] / "experiments" / "icon_captioner" / "export_classifier.py")
export_classifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(export_classifier)

TRAIN_SPEC = importlib.util.spec_from_file_location(
    "train_classifier", Path(__file__).parents[1] / "experiments" / "icon_captioner" / "train_classifier.py")
train_classifier = importlib.util.module_from_spec(TRAIN_SPEC)
TRAIN_SPEC.loader.exec_module(train_classifier)

LABELS = ["red", "green", "blue"]


def dominant_color_inputs(n: int, seed: int) -> np.ndarray:
    """float32 (n, 3, 64, 64) in [0, 255]: noise plus a clearly dominant channel."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, (n, 3, 64, 64)).astype(np.float32)
    x[np.arange(n), np.arange(n) % 3] += 150
    return x


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 3)).eval()
    with torch.no_grad():  # first conv passes channel c to filter c, so the logits follow the dominant color
        model[0].weight.zero_()
        for c in range(3):
            model[0].weight[c, c] = 1 / 255
        model[0].bias.zero_()
        model[2].weight.copy_(0.01 * torch.randn(8, 8, 3, 3))
        model[2].weight[range(8), range(8), 1, 1] += 1
        model[2].bias.zero_()
        model[6].weight.zero_()
        for c in range(3):
            model[6].weight[c, c] = 1.0
        model[6].bias.zero_()
    out = tmp_path_factory.mktemp("export")
    export_classifier.export(model, dominant_color_inputs(48, seed=1), out)
    (out / "labels.json").write_text(json.dumps(LABELS))
    return out


def test_both_files_satisfy_onnx_contract(exported):
    for name in ("model_fp32.onnx", "model_int8.onnx"):
        m = onnx.load(exported / name)
        (inp,), (out,) = m.graph.input, m.graph.output
        assert (inp.name, out.name) == ("crops", "logits")
        assert inp.type.tensor_type.elem_type == TensorProto.FLOAT
        dims = inp.type.tensor_type.shape.dim
        assert dims[0].dim_param and [d.dim_value for d in dims[1:]] == [3, 64, 64]
        assert out.type.tensor_type.shape.dim[0].dim_param
        assert next(o.version for o in m.opset_import if o.domain == "") == 17


def test_int8_file_contains_quantized_ops(exported):
    m = onnx.load(exported / "model_int8.onnx")
    ops = [n.op_type for n in m.graph.node]
    assert "QuantizeLinear" in ops and "DequantizeLinear" in ops
    assert any(numpy_helper.to_array(t).dtype == np.int8 for t in m.graph.initializer)
    fp32_ops = [n.op_type for n in onnx.load(exported / "model_fp32.onnx").graph.node]
    assert "QuantizeLinear" not in fp32_ops


def test_int8_matches_fp32_argmax(exported):
    x = dominant_color_inputs(60, seed=2)
    preds = [ort.InferenceSession(str(exported / f"model_{p}.onnx"), providers=["CPUExecutionProvider"])
             .run(["logits"], {"crops": x})[0].argmax(1) for p in ("fp32", "int8")]
    assert (preds[0] == np.arange(60) % 3).all()
    assert (preds[0] == preds[1]).mean() >= 0.9


def test_icon_classifier_captioner_loads_int8(exported):
    crops = dominant_color_inputs(6, seed=3).transpose(0, 2, 3, 1)
    assert IconClassifierCaptioner(exported, precision="int8").caption_crops(crops) == LABELS * 2


def test_net_normalization_is_inside_the_exported_graph(tmp_path):
    torch.manual_seed(0)
    net = train_classifier.Net("mobilenetv2_035", 3).eval()  # random init: no weights download
    x = dominant_color_inputs(8, seed=4)
    export_classifier.export(net, x, tmp_path)
    with torch.no_grad():
        expected = net(torch.from_numpy(x)).numpy()
    got = ort.InferenceSession(str(tmp_path / "model_fp32.onnx"), providers=["CPUExecutionProvider"]).run(["logits"], {"crops": x})[0]
    assert np.abs(got - expected).max() < 1e-3
