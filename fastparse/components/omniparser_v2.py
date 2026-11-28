"""OmniParser V2 baseline, split into timed components.

This mirrors third_party/OmniParser/util/utils.py (pinned commit in paths.py)
with the gradio-demo defaults: PaddleOCR (text threshold 0.9), YOLO box
threshold 0.05, overlap IoU 0.1, Florence-2 captions in batches of 128.
experiments/phase1/check_baseline_equivalence.py checks that the outputs match upstream.

We re-implement instead of calling upstream because upstream's util.utils
builds EasyOCR *and* PaddleOCR at import time and times nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fastparse import paths
from fastparse.components.base import Detections, TextItem
from fastparse.timing import StageTimer


def _quad_to_xyxy(quad) -> tuple[int, int, int, int]:
    # Same as upstream get_xyxy(): top-left and bottom-right corners, truncated to int.
    return int(quad[0][0]), int(quad[0][1]), int(quad[2][0]), int(quad[2][1])


class YoloDetector:
    """Ultralytics YOLO detector (OmniParser V2 ships YOLO11-m, one class: "icon")."""

    def __init__(self, weights: str | Path = paths.WEIGHTS / "icon_detect" / "model.pt",
                 device: str = "cpu", conf: float = 0.05, iou: float = 0.1, imgsz: int | None = None,
                 half: bool = False, name: str = "yolo11m_v2"):
        from ultralytics import YOLO

        self.weights = Path(weights)
        self.model = YOLO(str(self.weights))
        # Upstream never sets imgsz, so Ultralytics uses the size saved in the checkpoint
        # (1280 for OmniParser V2, not the 640 shown in the gradio demo's unused slider).
        self.imgsz = imgsz or self.model.overrides.get("imgsz", 640)
        self.device, self.conf, self.iou, self.half = device, conf, iou, half
        self.name = name

    def detect(self, image: np.ndarray, timer: StageTimer, conf: float | None = None) -> Detections:
        h, w = image.shape[:2]
        with timer.stage("detector"):
            # Upstream passes a PIL image; Ultralytics treats raw arrays as BGR, so do the same.
            res = self.model.predict(source=Image.fromarray(image), conf=self.conf if conf is None else conf,
                                     iou=self.iou, imgsz=self.imgsz, device=self.device, half=self.half,
                                     verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32) / np.array([w, h, w, h], dtype=np.float32)
            scores = res.boxes.conf.cpu().numpy()
            labels = [self.model.names[int(c)] for c in res.boxes.cls.cpu().numpy()]
        for k, v in res.speed.items():  # Ultralytics' own split, in ms
            timer.add(f"detector.{k}", v)
        return Detections(boxes=boxes, scores=scores, labels=labels)

    def model_files(self) -> list[Path]:
        return [self.weights]


class PaddleFullScreenOCR:
    """Upstream OCR: PaddleOCR (PP-OCR det + rec) over the whole screenshot.

    Upstream forces use_gpu=False ("cuda will conflict with pytorch"), so this
    stage runs on CPU even in GPU runs. We keep that for a faithful baseline.
    """

    name = "paddle_fullscreen"

    def __init__(self, text_threshold: float = 0.9, use_gpu: bool = False):
        from paddleocr import PaddleOCR

        self.text_threshold = text_threshold
        self.engine = PaddleOCR(lang="en", use_angle_cls=False, use_gpu=use_gpu, show_log=False,
                                max_batch_size=1024, use_dilation=True, det_db_score_mode="slow",
                                rec_batch_num=1024)

    def read(self, image: np.ndarray, timer: StageTimer, boxes: np.ndarray | None = None) -> list[TextItem]:
        h, w = image.shape[:2]
        with timer.stage("ocr"):
            # PaddleOCR.ocr(img, cls=False)[0] for a 3-channel array is exactly this call,
            # but this one also returns PaddleOCR's internal det/rec timings.
            dt_boxes, rec_res, td = self.engine.__call__(image, cls=False)
            items = []
            for quad, (text, score) in zip(dt_boxes or [], rec_res or []):
                if score > self.text_threshold:
                    xyxy = np.asarray(_quad_to_xyxy(quad.tolist()), dtype=np.float32)
                    items.append(TextItem(bbox=(xyxy / np.array([w, h, w, h], dtype=np.float32)).tolist(),
                                          text=text, score=float(score)))
        timer.add("ocr.det", td["det"] * 1e3)
        timer.add("ocr.rec", td["rec"] * 1e3)
        return items

    def model_files(self) -> list[Path]:
        args = self.engine.args
        return [Path(args.det_model_dir), Path(args.rec_model_dir)]


class EasyOCRFullScreen:
    """Upstream's agent-server OCR (util/omniparser.py): EasyOCR over the whole screenshot.

    Text finding is CRAFT, text reading is a CRNN (VGG + BiLSTM + CTC). On CPU,
    EasyOCR applies torch dynamic INT8 quantization to Linear/LSTM layers by
    default (quantize=True); ``self.quantized`` records whether that succeeded.
    """

    name = "easyocr_fullscreen"

    def __init__(self, device: str = "cpu", text_threshold: float = 0.8, quantize: bool = True):
        import easyocr

        self.text_threshold = text_threshold  # CRAFT region threshold, as upstream passes it
        self.reader = easyocr.Reader(["en"], gpu=False if device == "cpu" else device, quantize=quantize,
                                     verbose=False)
        self.quantized = any("quantized" in type(m).__module__ for m in self.reader.recognizer.modules())

    def read(self, image: np.ndarray, timer: StageTimer, boxes: np.ndarray | None = None) -> list[TextItem]:
        from easyocr.utils import reformat_input

        h, w = image.shape[:2]
        with timer.stage("ocr"):
            # Same two calls Reader.readtext() makes, with its defaults, timed separately.
            with timer.stage("ocr.det"):
                img, img_grey = reformat_input(image)
                horizontal, free = self.reader.detect(img, text_threshold=self.text_threshold, reformat=False)
            with timer.stage("ocr.rec"):
                result = self.reader.recognize(img_grey, horizontal[0], free[0], reformat=False)
            items = []
            for quad, text, score in result:
                xyxy = np.asarray(_quad_to_xyxy(quad), dtype=np.float32)
                items.append(TextItem(bbox=(xyxy / np.array([w, h, w, h], dtype=np.float32)).tolist(),
                                      text=text, score=float(score)))
        return items

    def model_files(self) -> list[Path]:
        d = Path(self.reader.model_storage_directory)
        return [d / "craft_mlt_25k.pth", d / "english_g2.pth"]


class Florence2Captioner:
    """OmniParser's fine-tuned Florence-2-base icon captioner.

    ``resize_crops``: upstream crops each icon to 64x64, then on GPU passes
    do_resize=False but on CPU lets the processor upsample every crop to
    768x768. None reproduces that; True/False forces one behavior.
    """

    name = "florence2_v2"

    def __init__(self, weights: str | Path = paths.WEIGHTS / "icon_caption_florence", device: str = "cpu",
                 batch_size: int = 128, resize_crops: bool | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.weights, self.device, self.batch_size = Path(weights), device, batch_size
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.resize_crops = (not device.startswith("cuda")) if resize_crops is None else resize_crops
        self.processor = AutoProcessor.from_pretrained(paths.FLORENCE_PROCESSOR_REPO, trust_remote_code=True,
                                                       revision=paths.FLORENCE_PROCESSOR_REV)
        self.model = AutoModelForCausalLM.from_pretrained(str(self.weights), torch_dtype=self.dtype,
                                                          trust_remote_code=True,
                                                          code_revision=paths.FLORENCE_CODE_REV).to(device).eval()

    def caption(self, image: np.ndarray, boxes: np.ndarray, timer: StageTimer) -> list[str]:
        import torch

        h, w = image.shape[:2]
        out: list[str] = []
        with timer.stage("caption"):
            with timer.stage("caption.crop"):
                crops = []
                for x1, y1, x2, y2 in boxes:
                    crop = image[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w), :]
                    # Upstream silently skips a failed crop, which shifts every later caption
                    # onto the wrong box. A blank crop keeps captions aligned instead.
                    crop = cv2.resize(crop, (64, 64)) if crop.size else np.zeros((64, 64, 3), np.uint8)
                    crops.append(Image.fromarray(crop))
            for i in range(0, len(crops), self.batch_size):
                batch = crops[i:i + self.batch_size]
                with timer.stage("caption.preprocess"):
                    inputs = self.processor(images=batch, text=["<CAPTION>"] * len(batch), return_tensors="pt",
                                            do_resize=self.resize_crops)
                    inputs = inputs.to(device=self.device, dtype=self.dtype)
                with timer.stage("caption.generate"), torch.inference_mode():
                    ids = self.model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                              max_new_tokens=20, num_beams=1, do_sample=False)
                    out.extend(t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True))
        return out

    def model_files(self) -> list[Path]:
        return [self.weights / "model.safetensors"]


def remove_overlap_new(boxes, iou_threshold, ocr_bbox=None):
    """Verbatim copy of upstream util.utils.remove_overlap_new (pinned commit).

    OCR boxes come first. A detector box is dropped if it sits inside an OCR box;
    OCR text that sits inside a detector box becomes that box's content.
    """

    def box_area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    def intersection_area(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        return max(0, x2 - x1) * max(0, y2 - y1)

    def IoU(box1, box2):
        intersection = intersection_area(box1, box2)
        union = box_area(box1) + box_area(box2) - intersection + 1e-6
        if box_area(box1) > 0 and box_area(box2) > 0:
            ratio1 = intersection / box_area(box1)
            ratio2 = intersection / box_area(box2)
        else:
            ratio1, ratio2 = 0, 0
        return max(intersection / union, ratio1, ratio2)

    def is_inside(box1, box2):
        intersection = intersection_area(box1, box2)
        ratio1 = intersection / box_area(box1)
        return ratio1 > 0.80

    filtered_boxes = []
    if ocr_bbox:
        filtered_boxes.extend(ocr_bbox)
    for i, box1_elem in enumerate(boxes):
        box1 = box1_elem['bbox']
        is_valid_box = True
        for j, box2_elem in enumerate(boxes):
            box2 = box2_elem['bbox']
            if i != j and IoU(box1, box2) > iou_threshold and box_area(box1) > box_area(box2):
                is_valid_box = False
                break
        if is_valid_box:
            if ocr_bbox:
                box_added = False
                ocr_labels = ''
                for box3_elem in ocr_bbox:
                    if not box_added:
                        box3 = box3_elem['bbox']
                        if is_inside(box3, box1):
                            try:
                                ocr_labels += box3_elem['content'] + ' '
                                filtered_boxes.remove(box3_elem)
                            except Exception:
                                continue
                        elif is_inside(box1, box3):
                            box_added = True
                            break
                        else:
                            continue
                if not box_added:
                    if ocr_labels:
                        filtered_boxes.append({'type': 'icon', 'bbox': box1_elem['bbox'], 'interactivity': True, 'content': ocr_labels, 'source': 'box_yolo_content_ocr'})
                    else:
                        filtered_boxes.append({'type': 'icon', 'bbox': box1_elem['bbox'], 'interactivity': True, 'content': None, 'source': 'box_yolo_content_yolo'})
            else:
                filtered_boxes.append(box1)
    return filtered_boxes


def annotate_som(image: np.ndarray, boxes_xyxy: np.ndarray) -> bytes:
    """Draw OmniParser's numbered set-of-marks overlay and PNG-encode it (upstream returns it as base64)."""
    import io

    import supervision as sv

    if str(paths.OMNIPARSER_REPO) not in sys.path:
        sys.path.insert(0, str(paths.OMNIPARSER_REPO))
    from util.box_annotator import BoxAnnotator  # light import; does not load util.utils

    h, w = image.shape[:2]
    ratio = max(w, h) / 3200
    annotator = BoxAnnotator(text_scale=0.8 * ratio, text_padding=max(int(3 * ratio), 1),
                             text_thickness=max(int(2 * ratio), 1), thickness=max(int(3 * ratio), 1))
    xyxy = boxes_xyxy * np.array([w, h, w, h], dtype=np.float32)
    frame = annotator.annotate(scene=image.copy(), detections=sv.Detections(xyxy=xyxy),
                               labels=[str(i) for i in range(len(xyxy))], image_size=(w, h))
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return buf.getvalue()
