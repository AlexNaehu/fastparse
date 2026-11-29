"""Compressed Florence-2 icon captioner: structural pruning, export, and the runtime.

A prune config (``prune_config.json``) sets the DaViT window size per stage, the kept blocks of
the third DaViT stage, the kept text encoder / decoder layers, and the kept output-layer rows.
Kept indices refer to the original order and keep their trained weights. On ``cpu`` and ``mps``
the image path runs in ONNX Runtime and the language side in PyTorch on CPU; on ``cuda``
everything runs in PyTorch FP16.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fastparse import paths
from fastparse.components.icon_classifier import crop_icons
from fastparse.timing import StageTimer

PROMPT = "<CAPTION>"
# Structural part of each named level; every level but "none" also trims the vocabulary (kept_token_ids).
LEVELS = {
    "none": {"window_sizes": None, "stage2_blocks": None, "encoder_layers": None, "decoder_layers": None,
             "kept_token_ids": None},
    "light": {"window_sizes": [8, 8, 4, 2], "stage2_blocks": None, "encoder_layers": None, "decoder_layers": None,
              "kept_token_ids": None},
    "medium": {"window_sizes": [8, 8, 4, 2], "stage2_blocks": [0, 2, 4, 6, 8], "encoder_layers": [0, 2, 5],
               "decoder_layers": [0, 2, 5], "kept_token_ids": None},
    "heavy": {"window_sizes": [8, 8, 4, 2], "stage2_blocks": [0, 4, 8], "encoder_layers": [0, 5],
              "decoder_layers": [0, 5], "kept_token_ids": None},
}


class RestrictedLMHead(nn.Module):
    """Output layer over the kept vocabulary rows; returns full-vocabulary logits, -inf off the kept ids."""

    def __init__(self, kept_token_ids: list[int], weight: torch.Tensor):
        super().__init__()
        self.vocab_size = weight.shape[0]
        self.register_buffer("kept", torch.tensor(kept_token_ids))
        self.linear = nn.Linear(weight.shape[1], len(kept_token_ids), bias=False)
        self.linear.weight.data = weight[self.kept].clone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.new_full((*x.shape[:-1], self.vocab_size), float("-inf"))
        out[..., self.kept] = self.linear(x)
        return out


def kept_token_ids(tokenizer, captions: list[str]) -> list[int]:
    """Special tokens, prompt tokens, and every token of each caption with and without a leading space.

    Captions are stored stripped, but the teacher sometimes emitted a leading-space first token.
    """
    prompt = tokenizer("What does the image describe?")["input_ids"]  # the processor's expansion of PROMPT
    kept = set(tokenizer.all_special_ids) | set(prompt)
    for c in captions:
        kept |= set(tokenizer(c)["input_ids"]) | set(tokenizer(" " + c)["input_ids"])
    return sorted(kept)


def prune_florence(model, config: dict) -> None:
    """Apply a prune config in place to a Florence-2 model; the config is kept as ``model.prune_config``."""
    tower, lm = model.vision_tower, model.language_model
    if config["window_sizes"] is not None:
        for stage, window in zip(tower.blocks, config["window_sizes"]):
            for block in stage:
                block.spatial_block.window_attn.fn.window_size = window
    if config["stage2_blocks"] is not None:
        tower.blocks[2] = type(tower.blocks[2])(*[tower.blocks[2][i] for i in config["stage2_blocks"]])
    for stack, key in [(lm.model.encoder, "encoder_layers"), (lm.model.decoder, "decoder_layers")]:
        if config[key] is not None:
            stack.layers = nn.ModuleList([stack.layers[i] for i in config[key]])
    if config["kept_token_ids"] is not None:
        lm.lm_head = RestrictedLMHead(config["kept_token_ids"], lm.lm_head.weight.detach())
    model.prune_config = config


class ImagePath(nn.Module):
    """pixel_values (N, 3, 64, 64) -> image features (N, 5, 768) that generate() puts before the prompt."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model._encode_image(pixel_values)


def quantize_language_model(lm: nn.Module) -> nn.Module:
    torch.backends.quantized.engine = "qnnpack"  # process-global: every quantized op in this process uses it
    return torch.ao.quantization.quantize_dynamic(lm, {nn.Linear}, dtype=torch.qint8)


def export_compressed(model, out_dir, calib_pixel_values: torch.Tensor) -> None:
    """Write the runtime files. Dynamic quantization needs no calibration, so the pixels only drive the ONNX trace.

    ``config.json`` is the original architecture config; ``prune_config.json`` plus ``build_pruned`` define the real shapes.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from safetensors.torch import save_model

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = model.float().cpu().eval()
    (out / "prune_config.json").write_text(json.dumps(model.prune_config))
    # Not save_pretrained: it copies the remote code next to the config. The remote config holds vision_config
    # as a plain PretrainedConfig, whose to_dict blanks its model_type.
    config = model.config.to_dict()
    config["vision_config"]["model_type"] = "davit"
    del config["_name_or_path"]  # the local path the model was loaded from; meaningless on another machine
    (out / "config.json").write_text(json.dumps(config, indent=1))
    save_model(model, str(out / "model.safetensors"))
    with torch.no_grad():
        # eval() on the wrapper: export restores the wrapper's training flag afterwards, recursively into the model.
        torch.onnx.export(ImagePath(model).eval(), (calib_pixel_values,), str(out / "vision_fp32.onnx"),
                          input_names=["pixel_values"], output_names=["image_features"], opset_version=17,
                          dynamo=False, dynamic_axes={"pixel_values": {0: "n"}, "image_features": {0: "n"}})
    quantize_dynamic(str(out / "vision_fp32.onnx"), str(out / "vision_int8.onnx"),
                     op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
    torch.save(model.language_model.state_dict(), out / "lm_fp32.pt")
    torch.save(quantize_language_model(model.language_model).state_dict(), out / "lm_int8.pt")


def build_pruned(weights_dir: Path):
    """Florence-2 skeleton from the saved config with the saved prune config applied (weights not loaded)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(weights_dir, trust_remote_code=True, code_revision=paths.FLORENCE_CODE_REV)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, code_revision=paths.FLORENCE_CODE_REV)
    prune_florence(model, json.loads((weights_dir / "prune_config.json").read_text()))
    return model.eval()


class CompressedFlorence2Captioner:
    def __init__(self, weights_dir: str | Path, device: str = "cpu", int8: bool = False, batch_size: int = 128):
        from transformers import AutoProcessor

        self.weights, self.batch_size = Path(weights_dir), batch_size
        self.cuda = device.startswith("cuda")
        self.int8 = int8 and not self.cuda
        self.name = f"florence2_compressed_{self.weights.name}" + ("_int8" if self.int8 else "")
        self.processor = AutoProcessor.from_pretrained(paths.FLORENCE_PROCESSOR_REPO, trust_remote_code=True,
                                                       revision=paths.FLORENCE_PROCESSOR_REV)
        self.model = build_pruned(self.weights)
        if self.cuda:
            from safetensors.torch import load_model

            load_model(self.model, str(self.weights / "model.safetensors"))
            self.model.half().to(device)
            self.device, self.dtype, self.vision = device, torch.float16, self.model._encode_image
        else:
            import onnxruntime as ort

            del self.model.vision_tower  # the image path runs in ONNX Runtime
            if self.int8:
                self.model.language_model = quantize_language_model(self.model.language_model)
            vision_file, lm_file = self.model_files()
            self.model.language_model.load_state_dict(torch.load(lm_file))
            options = ort.SessionOptions()
            options.intra_op_num_threads = torch.get_num_threads()  # so fastparse-eval --threads governs it like the baseline
            session = ort.InferenceSession(str(vision_file), options, providers=["CPUExecutionProvider"])
            self.device, self.dtype = "cpu", torch.float32
            self.vision = lambda pv: torch.from_numpy(session.run(None, {"pixel_values": pv.numpy()})[0])

    def caption_crops(self, crops: np.ndarray) -> list[str]:
        return self._caption(crops, StageTimer())

    def caption(self, image: np.ndarray, boxes: np.ndarray, timer: StageTimer) -> list[str]:
        if len(boxes) == 0:
            return []
        with timer.stage("caption"):
            with timer.stage("caption.crop"):
                crops = crop_icons(image, boxes)
            return self._caption(crops, timer)

    def _caption(self, crops: np.ndarray, timer: StageTimer) -> list[str]:
        from PIL import Image

        out: list[str] = []
        for i in range(0, len(crops), self.batch_size):
            batch = crops[i:i + self.batch_size]
            with timer.stage("caption.preprocess"):
                inputs = self.processor(images=[Image.fromarray(c) for c in batch], text=[PROMPT] * len(batch),
                                        return_tensors="pt", do_resize=False).to(device=self.device, dtype=self.dtype)
            with timer.stage("caption.vision"), torch.inference_mode():
                features = self.vision(inputs["pixel_values"])
            with timer.stage("caption.generate"), torch.inference_mode():
                ids = inputs["input_ids"]
                embeds, _ = self.model._merge_input_ids_with_image_features(
                    features, self.model.get_input_embeddings()(ids))
                ids = self.model.generate(input_ids=ids, inputs_embeds=embeds, max_new_tokens=20, num_beams=1,
                                          do_sample=False)
                out.extend(t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True))
        return out

    def model_files(self) -> list[Path]:
        if self.cuda:
            return [self.weights / "model.safetensors"]
        precision = "int8" if self.int8 else "fp32"
        return [self.weights / f"vision_{precision}.onnx", self.weights / f"lm_{precision}.pt"]
