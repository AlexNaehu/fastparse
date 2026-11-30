# FastParse shared spec: baseline, output format, interfaces, evaluation

Everything here is frozen for the project unless the team agrees to change it,
so all five parts produce comparable numbers.

## 1. Setup

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python scripts/setup_third_party.py   # OmniParser @ a2551142 + V2 weights @ f55d0750 (~1.1 GB)
```

On a Linux GPU machine, `bash scripts/gpu_profile.sh` does all of this and runs the GPU speed profile.

Python 3.12 is required (PaddlePaddle and EasyOCR have no 3.13+/3.14 wheels).
All pins and the reasons for them are in `requirements.txt`.

## 2. The baseline ("OmniParser V2")

Registered as `omniparser_v2` in `fastparse/pipeline.py`. It is upstream's
**agent-server configuration** (`util/omniparser.py`, the one OmniTool uses),
which matches our use case:

| Stage | Model | Settings |
|---|---|---|
| Detector | **YOLO11-m** (20.1M params, 1 class: `icon`) | 1280 px input, score ≥ 0.05, NMS IoU 0.1 |
| OCR | EasyOCR: CRAFT (text finding) + CRNN (text reading) | CRAFT threshold 0.8 |
| Merge | upstream `remove_overlap_new` | IoU 0.7 |
| Captioner | Florence-2-base fine-tuned (271M params, 90M of them vision; FP32, 1.08 GB) | 64×64 crops, batch 128, greedy, ≤ 20 tokens |

`experiments/phase1/check_baseline_equivalence.py` confirms our timed re-implementation
gives **identical** output to upstream (same boxes, types, text, captions).

Facts that differ from what the proposal assumed:

- **The detector is YOLO11-m, not YOLO11-L**, and it has **no text class**.
  OCR text boxes come from the OCR engine, not the detector. The `model.yaml`
  on Hugging Face is stale (it describes a YOLOv8); the checkpoint itself
  says `yolo11m.yaml`. Run `scripts/check_detector.py` on any checkpoint.
- **The detector runs at 1280 px**, the size stored in the checkpoint. The
  gradio demo's 640 slider is never applied (`scale_img=False`).
- **One deliberate change from upstream:** upstream upsamples icon crops to
  768×768 before Florence-2 on CPU only (on GPU it keeps 64×64). That is ~7×
  slower per icon *and* gives worse captions (the fine-tune expects 64×64), so
  we use 64×64 on every device. The upstream behavior is kept as
  `omniparser_v2_upstream_cpu` for reference.
- Upstream's gradio demo uses PaddleOCR instead (registered as
  `omniparser_v2_gradio`, also verified identical). We don't use it as the
  baseline: on Apple Silicon, Paddle's text reader takes ~105 ms per line, and
  with the demo's batch of 1024 it takes 5–132 s per screen and ~11 GB.
- Microsoft released a newer YOLOv9-E detector (`icon_detect_v3`, July 2026).
  We keep the V2 detector, which is what the proposal and Options A and B start from.

## 3. Output format

`fastparse/schema.py`. A pipeline returns a `ParseResult`; ground-truth labels
are the **same format**. Boxes are normalized `[x1, y1, x2, y2]` in [0, 1].

```json
{"width": 1919, "height": 1079, "meta": {}, "timings_ms": {"ocr": 10162, "total": 13078},
 "elements": [
  {"id": 0, "type": "text", "bbox": [0.71, 0.18, 0.78, 0.23], "interactable": false, "text": "Send", "source": "ocr"},
  {"id": 1, "type": "icon", "bbox": [0.02, 0.02, 0.05, 0.06], "interactable": true, "caption": "hamburger menu"}
 ]}
```

`type` is one of `text icon button input checkbox link image menu other`
(OmniParser emits only `text` and `icon`). `text` is text read inside the
element; `caption` is an icon description or class label.

## 4. Plugging in your component

Implement one interface from `fastparse/components/base.py`. Each method takes
a `StageTimer`; wrap your work in `timer.stage("detector")` (or `"ocr"`,
`"caption"`) and optionally record sub-stages like `"detector.inference"`.

| Who | Interface | Method |
|---|---|---|
| Hunter, Landon | `Detector` | `detect(image, timer, conf=None) -> Detections` (normalized xyxy, scores, labels) |
| Ayman | `OCR` | `read(image, timer, boxes=None) -> list[TextItem]` |
| Alex | `Captioner` | `caption(image, boxes, timer) -> list[str]` |
| Regan | `Pipeline` | composes the three + merge; `parse(image) -> ParseResult` |

Images are RGB `uint8` arrays. Also implement `model_files()` so model size is
reported. Then register a configuration at the bottom of `fastparse/pipeline.py`:

```python
@register("prune50_int8")
def _prune50_int8(device="cpu", **kw):
    from fastparse.components.omniparser_v2 import EasyOCRFullScreen, Florence2Captioner, YoloDetector
    det = YoloDetector("weights/hunter/prune50_int8.pt", device=device, name="yolo11m_prune50_int8")
    return Pipeline("prune50_int8", det, EasyOCRFullScreen(device=device),
                    Florence2Captioner(device=device, resize_crops=False), device=device, merge_iou=0.7, **kw)
```

An Ultralytics checkpoint works with `YoloDetector` unchanged. For ONNX or
TensorRT exports, write a small `Detector` class with the same `detect()`.

## 5. Running the evaluation

```bash
fastparse-eval --pipeline omniparser_v2 --device cpu  --split test          # everything
fastparse-eval --pipeline prune50_int8  --device cpu  --split test --tasks detector
fastparse-eval --pipeline omniparser_v2 --device cuda --split test --tasks speed
fastparse-eval --pipeline omniparser_v2 --split dev --limit 2 --repeats 1  # quick check
```

Reports: ms per stage (median and 90th percentile, overall and by screen
complexity), detector mAP@0.5 and mAP@0.5:0.95 plus recall on small elements
(< 32×32 logical px), OCR character error rate (missed text counts as fully
wrong), icon label accuracy, and model size. Every run writes one JSON file to
`results/`; `scripts/make_tables.py` turns those into the report's tables.

**Timing protocol:** models load untimed; 2 warmup parses; 3 timed parses per
screenshot; per-screenshot median; median and p90 across screenshots. Nothing
else heavy runs on the machine. The CPU machine is plugged in.

**Reference hardware (official numbers come only from these):**

- CPU: Ayman's MacBook Pro, Apple M2 Pro (ARM64, 8P+4E cores, 16 GB).
  ARM matters for INT8: PyTorch needs `torch.backends.quantized.engine = "qnnpack"`
  (the default is `none`, so quantization silently does nothing), and ONNX
  Runtime uses its ARM kernels. Check that your INT8 path really runs on ARM64.
- GPU: one fixed ORCD Engaging GPU type (to be pinned on the first GPU run;
  the result file records `env.gpu`).

Develop and test wherever you like; send Ayman your registered pipeline and
weights for the official runs.

## 6. Test data

`data/manifest.json` lists every screenshot and sequence (format in
`fastparse/eval/data.py`). Splits: **test** (frozen, never trained on),
**val**, **train**, and **dev** (OmniParser's own sample screenshots,
unlabeled, for profiling). Test, val and train are split **by app** (hash of
the app name), so test apps are unseen in training.

- `tools/capture.py --app Slack --complexity busy`: screenshot of the focused
  window + draft labels from the macOS accessibility tree (`labels/ax/`).
  Draft labels must be checked and corrected by hand before they count as
  gold (`labels/gold/`, `"source": "gold"`).
- `tools/record_sequence.py --app Slack --kind typing --seconds 45`: frames
  at 5 fps + input events (key presses logged without key identity) for
  incremental parsing. Kinds: typing, scrolling, menus, dialogs, mixed.

**The test split (150 screenshots, all labeled, `source` per screenshot in the manifest):**

| Source | Screens | How it was made |
|---|---|---|
| `web` | 94 | 59 sites/apps in headless Chromium (`tools/capture_web.py`, page lists `data/web_pages*.tsv`), 1440×900 @2x and 1920×1080 @1x; labels from the DOM |
| `os-atlas-data` | 26 | Ubuntu LibreOffice (Calc, Writer, Draw, Impress) at 2560×1440, AT-SPI labels (OS-Atlas, Apache-2.0) |
| `aria-ui_data` | 17 | Ubuntu Firefox / LibreOffice / desktop at 1920×1080, AT-SPI labels (Aria-UI, Apache-2.0) |
| `gui-360` | 13 | Windows 11 Word at 1040×736, UI Automation labels (GUI-360, MIT) |

Desktop screens come from `scripts/import_desktop_datasets.py`. Every draft was then checked by eye
against an overlay (`tools/draw_labels.py`); the corrections (deleted, retexted and added elements,
with a reason per screenshot) are in `data/labels/review.json` and were applied with
`tools/apply_label_fixes.py`. Each label's `meta.review` says what changed. These are reviewed drafts,
not hand-drawn gold: desktop screens can still miss some low-priority text lines, and accessible names
of icons are stored as `caption` (map them with `--label-map` for icon accuracy).

Complexity buckets: simple < 60 elements ≤ medium < 150 ≤ busy (baseline
element count without captioning, fixed once per screenshot).
