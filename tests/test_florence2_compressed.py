import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from PIL import Image

from fastparse import paths
from fastparse.components.florence2_compressed import (LEVELS, PROMPT, CompressedFlorence2Captioner, ImagePath,
                                                       RestrictedLMHead, export_compressed, kept_token_ids,
                                                       prune_florence)
from fastparse.components.icon_classifier import crop_icons
from fastparse.timing import StageTimer

FLORENCE = paths.WEIGHTS / "icon_caption_florence"
real_weights = pytest.mark.skipif(not FLORENCE.exists(), reason="needs weights/icon_caption_florence")


def test_restricted_head_matches_full_head_on_kept_ids():
    torch.manual_seed(0)
    weight, x, kept = torch.randn(50, 16), torch.randn(2, 3, 16), [0, 2, 7, 31, 49]
    out = RestrictedLMHead(kept, weight)(x)
    full = x @ weight.T
    assert out.shape == full.shape
    torch.testing.assert_close(out[..., kept], full[..., kept])
    others = [i for i in range(50) if i not in kept]
    assert torch.isneginf(out[..., others]).all()


def test_zero_boxes_returns_empty_without_a_model():
    cap = object.__new__(CompressedFlorence2Captioner)  # no processor, session or model to run
    timer = StageTimer()
    assert cap.caption(np.zeros((100, 100, 3), np.uint8), np.zeros((0, 4), np.float32), timer) == []
    assert "caption" not in timer.ms


def load_florence():
    from fastparse.components.omniparser_v2 import Florence2Captioner

    return Florence2Captioner(device="cpu", resize_crops=False)


def generate(cap, crops, decode=True):
    inputs = cap.processor(images=[Image.fromarray(c) for c in crops], text=[PROMPT] * len(crops),
                           return_tensors="pt", do_resize=False)
    with torch.inference_mode():
        ids = cap.model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                 max_new_tokens=20, num_beams=1, do_sample=False)
    return cap.processor.batch_decode(ids, skip_special_tokens=True) if decode else ids


@pytest.fixture(scope="module")
def screen():
    """First dev screenshot and its detected icon boxes."""
    from fastparse.components.omniparser_v2 import YoloDetector
    from fastparse.eval.data import load_samples

    samples = load_samples("dev") if (paths.DATA / "manifest.json").exists() else []
    if not samples or not samples[0].image_path.exists() or not (paths.WEIGHTS / "icon_detect" / "model.pt").exists():
        pytest.skip("needs a dev screenshot and weights/icon_detect/model.pt")
    image = np.asarray(samples[0].load_image())
    return image, YoloDetector(device="cpu").detect(image, StageTimer()).boxes


@pytest.fixture(scope="module")
def baseline(screen):
    return load_florence().caption(*screen, StageTimer())


@pytest.fixture(scope="module")
def none_export(screen, tmp_path_factory):
    cap = load_florence()
    prune_florence(cap.model, LEVELS["none"])
    crops = crop_icons(*screen)[:4]
    pv = cap.processor(images=[Image.fromarray(c) for c in crops], text=[PROMPT] * len(crops),
                       return_tensors="pt", do_resize=False)["pixel_values"]
    out = tmp_path_factory.mktemp("florence2_none")
    export_compressed(cap.model, out, pv)
    return out


@real_weights
def test_heavy_prune_shapes_and_generates():
    cap = load_florence()
    tok = cap.processor.tokenizer
    config = {**LEVELS["heavy"], "kept_token_ids": kept_token_ids(tok, ["Search", "Close"])}
    prune_florence(cap.model, config)
    tower, lm = cap.model.vision_tower, cap.model.language_model
    assert len(tower.blocks[2]) == 3
    assert len(lm.model.encoder.layers) == 2 and len(lm.model.decoder.layers) == 2
    assert [s[0].spatial_block.window_attn.fn.window_size for s in tower.blocks] == [8, 8, 4, 2]
    crops = np.random.default_rng(0).integers(0, 256, (4, 64, 64, 3), dtype=np.uint8)
    captions = generate(cap, crops)
    assert len(captions) == 4 and all(isinstance(c, str) for c in captions)


@real_weights
def test_none_export_reproduces_baseline(screen, baseline, none_export):
    cap = CompressedFlorence2Captioner(none_export, int8=False)
    timer = StageTimer()
    assert cap.caption(*screen, timer) == baseline
    assert {"caption", "caption.crop", "caption.preprocess", "caption.vision", "caption.generate"} <= set(timer.ms)
    assert cap.model_files() == [none_export / "vision_fp32.onnx", none_export / "lm_fp32.pt"]


@real_weights
def test_vocab_trim_alone_reproduces_baseline(screen, baseline):
    """Kept rows are the tokens the baseline generated. Re-tokenizing its caption text is not enough:
    on the first dev screen the baseline writes 'Alfilters' as Al|fil|ters, not the canonical A|lf|il|ters."""
    cap = load_florence()
    ids = generate(cap, crop_icons(*screen), decode=False)
    kept = set(kept_token_ids(cap.processor.tokenizer, [])) | set(ids.flatten().tolist())
    config = {**LEVELS["none"], "kept_token_ids": sorted(kept)}
    prune_florence(cap.model, config)
    assert len(config["kept_token_ids"]) < cap.model.language_model.lm_head.vocab_size
    assert cap.caption(*screen, StageTimer()) == baseline


@real_weights
def test_int8_is_really_int8(screen, none_export):
    cap = CompressedFlorence2Captioner(none_export, int8=True)
    assert torch.backends.quantized.engine == "qnnpack"
    assert any(isinstance(m, torch.ao.nn.quantized.dynamic.Linear) for m in cap.model.language_model.modules())
    ops = {n.op_type for n in onnx.load(str(none_export / "vision_int8.onnx")).graph.node}
    assert "MatMulInteger" in ops
    assert cap.model_files() == [none_export / "vision_int8.onnx", none_export / "lm_int8.pt"]
    assert len(cap.caption(*screen, StageTimer())) == len(screen[1])


@real_weights
def test_pruned_export_through_runtime(screen, tmp_path):
    """medium structure + trimmed vocabulary, exported untrained: the runtime must match the pruned PyTorch model."""
    cap = load_florence()
    prune_florence(cap.model, {**LEVELS["medium"],
                               "kept_token_ids": kept_token_ids(cap.processor.tokenizer, ["Search", "Close", "Settings"])})
    icons = crop_icons(*screen)
    crops = np.concatenate([icons] * (130 // len(icons) + 1))[:130]  # a full batch of 128 plus a tail of 2
    pv = cap.processor(images=[Image.fromarray(c) for c in crops[:8]], text=[PROMPT] * 8, return_tensors="pt",
                       do_resize=False)["pixel_values"]
    export_compressed(cap.model, tmp_path, pv)

    session = ort.InferenceSession(str(tmp_path / "vision_fp32.onnx"), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = ImagePath(cap.model)(pv).numpy()
    np.testing.assert_allclose(session.run(None, {"pixel_values": pv.numpy()})[0], expected, rtol=1e-3, atol=1e-3)

    reference = [c.strip() for c in generate(cap, crops[:128]) + generate(cap, crops[128:])]
    runtime = CompressedFlorence2Captioner(tmp_path, int8=False)
    assert runtime.caption_crops(crops) == reference
    assert runtime.caption_crops(crops[:1]) == [generate(cap, crops[:1])[0].strip()]

    int8 = CompressedFlorence2Captioner(tmp_path, int8=True)
    assert len(int8.caption_crops(crops)) == len(crops)
