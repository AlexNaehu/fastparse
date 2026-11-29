# Icon captioner: results report

Owner: Alex. Status as of 2026-11-29. Branch `alex/icon-captioner`. How to reproduce everything here is in [`experiments/icon_captioner/README.md`](../experiments/icon_captioner/README.md); this report only gives results.

## 1. Summary

The proposal lists three deliverables for the icon captioning stage. All three exist and were measured on one laptop:

1. **A compressed Florence-2 baseline** (section 4): the original captioner pruned at three levels and quantized to INT8, plus an unpruned level that only changes the runtime. Pipelines `florence2_<level>` and `florence2_<level>_int8`.
2. **An INT8 icon classifier and its label list** (sections 2 and 3): one label out of 342 plus `other` per icon, all icons of a screen in one batch. Pipelines `icon_classifier` and `icon_classifier_fp32`.
3. **Accuracy and speed for all three versions** - original, compressed and classifier (section 5). A profile of the original model (section 4) came first and changed where the pruning was aimed: most of its time is the vision tower, not the text decoder.

Every accuracy number is agreement with the original fine-tuned Florence-2 (the "teacher"), not with a gold label, because the repo has no labelled screenshots yet. The pipeline names in the first column are the ones registered in `fastparse/pipeline.py`.

| Pipeline | What | Label agreement, test (%) | `other` rate, test (%) | Caption stage median (ms/screen) | Speedup over baseline caption stage | Captioner (MB) |
|-|-|-|-|-|-|-|
| `omniparser_v2` | baseline (the teacher) | 100.0 (reference) | 25.8 | 1962 | 1.0x | 1083.9 |
| `florence2_none` | ONNX Runtime image path, same weights | 100.0 | 25.8 | 1023 | 1.9x | 927.6 |
| `florence2_light` | light | 86.2 | 24.5 | 710 | 2.8x | 953.0 |
| `florence2_medium` | medium | 84.3 | 24.1 | 437 | 4.5x | 652.8 |
| `florence2_heavy` | heavy | 83.4 | 23.4 | 346 | 5.7x | 535.9 |
| `florence2_heavy_int8` | heavy, INT8 | 83.0 | 23.3 | 325 | 6.0x | 277.8 |
| `icon_classifier` | classifier, INT8 | 81.2 | 28.0 | 9.3 | 212x | 4.3 |

Read from `agreement_<variant>.json` (test split, 13,495 icons) and `speed/<pipeline>_cpu_*.json` (11 dev screenshots, CPU, 8 threads). The baseline row has no agreement file of its own; it is the reference, and its `other` rate is the teacher rate in `agreement_florence2_none.json`. All ten variants are in section 5.

**These agreement numbers are on my own held-out split, which comes from the same public datasets as the training data.** On the team's 124 clean test screenshots, which the models never saw, label agreement is 11 to 19 points lower: 74.9% for `light`, 64.0% for `heavy`, 63.3% for `icon_classifier` (section 7b).

**Why the caption stage is no longer the limit.** In the baseline run the stage medians are detector 283 ms, OCR 2817 ms, caption 1962 ms, total 5648 ms (`speed/omniparser_v2_cpu_*.json`; per-stage medians do not add up to the total median). With `icon_classifier` the caption stage is 9.3 ms and OCR is 3546 ms of a 3813 ms total, 93.0% of it. Further caption work cannot help much; OCR is next.

## 2. Data and label list

**Icons.** 3,361 public screenshots were indexed; 139,045 icons came from 3,346 of them (one image file was truncated and skipped). Icons were cropped with the baseline pipeline (YOLO11-m boxes after the OCR merge, the same 64x64 crop the baseline captioner uses) and captioned by the original fine-tuned Florence-2. There are 12,159 distinct raw captions, and 28,376 crops are pixel-identical duplicates of another crop.

| Source | Icons |
|-|-|
| ServiceNow/ui-vision | 76,524 |
| OS-Atlas desktop (Linux and macOS) | 33,724 |
| macpaw-research/Screen2AX-Tree | 24,444 |
| Writer/omniact | 4,353 |

**Splits** are by screenshot (hash of the screenshot id), so no screen is in two splits: train 111,202, val 14,348, test 13,495 icons. Of the 13,495 test icons, 9,330 are crops whose pixels do not occur in train (the "unseen" rows below). The team has no labelled train, val or test screenshots in the repo yet, only 11 unlabelled dev screenshots.

**How labels are built** (`build_labels.py`, details in the README): captions are normalized, embedded with all-MiniLM-L6-v2 and grouped by agglomerative clustering (cosine distance, average linkage, threshold 0.3). Captions seen fewer than 8 times, and labels with fewer than 40 train icons, go to `other`. A hand-reviewed overrides file renames, merges or drops clusters (85 entries) and pins single captions to a label (20 entries). The result is 342 labels plus `other`.

| Split | `other` rate (%) |
|-|-|
| train | 27.3 |
| val | 26.9 |
| test | 25.8 |

From `label_stats.json`. About 9 points of the `other` rate are deliberate drops of junk captions; one garbage caption that looks like an SVG path ("m00l05 455z") is 4.1% of all icons. So `other` is a mix of junk, rare captions and ambiguous icons, and a large `other` rate is partly by design. In test, 4.5% of icons carry a caption never seen in train, and 78% of those map to `other`.

| Label | Train icons | Raw captions merged into it (first three) |
|-|-|-|
| `next` | 4,707 | next; next help; next up |
| `calendar` | 3,919 | 1 september 2014; a calendar date; 2 september 2014 |
| `close` | 3,631 | close; cancel; close or cancel action |
| `search` | 2,078 | find; search function; search |
| `mail` | 1,697 | mail; mailbox; email or mail |
| `copy` | 1,486 | copy; clone; copy to back |
| `minimize` | 1,430 | minimize; minimize window; minimize the window |
| `blank` | 1,315 | a blank space for text or image; empty; a blank space for entering or exiting a document |

From `label_stats.json` (`top_labels`). The labels are the teacher's words, so some are odd: `next` includes "next up", `calendar` is mostly dates, `blank` is many "a blank space for..." captions.

**Why this cut.** The grid in `label_stats.json` (`coverage_grid`) shows the share of train icons that get a real label (not `other`):

| Minimum train icons per label | Maximum labels | Labels kept | Train coverage (%) |
|-|-|-|-|
| 20 | 400 | 400 | 74.6 |
| 20 | 800 | 589 | 78.9 |
| 40 | 100 | 100 | 54.2 |
| 40 | 200 | 200 | 65.7 |
| 40 | 400 | 342 | 72.7 |
| 80 | 400 | 197 | 65.5 |
| 160 | 400 | 122 | 57.8 |

The chosen setting (40 and 400) keeps 342 labels and covers 72.7% of train. Going to 20 icons per label would add 247 classes for +6.2 points of coverage, each with under 40 examples to learn from. Going to 100 labels loses a lot of coverage.

## 3. Icon classifier

Setup: timm backbones pretrained on ImageNet, 64x64 input, normalization inside the graph, 15 epochs, exported to ONNX (opset 17), static INT8 with ONNX Runtime (QDQ, per-channel) calibrated on train crops. One batch holds all icons of a screen. Accuracy below is val top-1 against the teacher label on the 14,348 val icons.

| Architecture | Best epoch | Val top-1 FP32 (%) | Macro accuracy (%) | Predicted `other` (%) | Val top-1 INT8 (%) | FP32 vs INT8 same prediction (%) | Size FP32 / INT8 (MB) | ONNX Runtime batch 128 FP32 / INT8 (ms) |
|-|-|-|-|-|-|-|-|-|
| `efficientnet_lite0` | 12 | 80.9 | 68.0 | 29.6 | 80.5 | 96.8 | 15.2 / 4.3 | 66.3 / 20.2 |
| `mobilenetv2_100` | 14 | 80.5 | 67.4 | 29.6 | 79.8 | 95.8 | 10.6 / 3.1 | 26.1 / 14.5 |
| `resnet50` | 14 | 81.1 | 68.2 | 29.8 | not quantized | - | - | - |

From `training/classifier_<arch>_metrics.json` and `_quant_check.json` (6 threads). The teacher's `other` rate on val is 26.9%; every model predicts `other` somewhat more often than that.

- **`efficientnet_lite0` is the installed classifier.** `mobilenetv2_100` is an equal alternative: EfficientNet is ahead by 0.4 points in FP32, where one standard error on 14,348 icons is about 0.3 points. In INT8 it is ahead by 0.8 points, a bit more than one standard error, so MobileNet is slightly worse in INT8. In exchange it is smaller and faster in ONNX Runtime.
- **INT8 costs 0.4 points on val** for `efficientnet_lite0` (81.7% to 81.2% on test, `agreement_icon_classifier_fp32.json` and `agreement_icon_classifier.json`). The file shrinks from 15.2 to 4.3 MB, and the per-screen caption median goes from 27.3 to 9.3 ms (2.9x; `speed/icon_classifier*_cpu_*.json`). Per icon at batch 128 it is 0.5 ms in FP32 and 0.14 ms in INT8.
- **Capacity check.** `resnet50` (about 6 times larger, never quantized) reaches 81.1% against 80.9%, a gain of 0.2 points. A bigger model does not help, so the limit is the teacher's label noise and the label list, not model capacity.

## 4. Compressed Florence-2

**What the profile shows.** The proposal assumed the autoregressive decoder dominates. It does not. Profile of the original model on CPU, 128 icons in one batch, 15 decode steps, total 2845 ms:

| Part | Time (ms) | Share (%) |
|-|-|-|
| DaViT vision tower | 2301 | 80.9 |
| Text encoder | 107 | 3.8 |
| Decoder layers | 272 | 9.6 |
| Output layer | 113 | 4.0 |
| Other generate overhead | 52.0 | 1.8 |

From `florence_profile_cpu.json` (PyTorch, 8 threads). Inside the vision tower, the window size is 12 at every stage, but the feature maps are only 16x16, 8x8, 4x4 and 2x2 at a 64x64 input, so most window tokens are zero padding:

| Stage | Feature map | Window tokens real / padded | Padding share (%) | Blocks (ms) | Patch embed (ms) |
|-|-|-|-|-|-|
| 0 | 16x16 | 256 / 576 | 55.6 | 797 | 19.4 |
| 1 | 8x8 | 64 / 144 | 55.6 | 50.2 | 75.6 |
| 2 | 4x4 | 16 / 144 | 88.9 | 597 | 209 |
| 3 | 2x2 | 4 / 144 | 97.2 | 192 | 360 |

Same file. By operation the tower time is depthwise convolution with position encoding 31.8%, spatial attention 28.1%, patch embedding 28.9%, MLP 7.9%, channel attention 3.3%. So padded window attention is a large part of the cost but not all of it. Most of the depthwise-convolution time is in stage 0 (710 of 732 ms in `block_ops_ms_by_stage`) and is PyTorch CPU convolution cost, not padding. The ONNX Runtime result below is consistent with that, but it was not broken down by operation. Pruning was aimed at the vision tower first.

**Levels.** All compressed levels keep the baseline generation settings (prompt `<CAPTION>`, greedy, at most 20 new tokens).

- `none`: original weights; only the runtime changes (image path in ONNX Runtime, language side in PyTorch). Captions are identical.
- `light`: window sizes [8, 8, 4, 2] (no padded tokens at 64x64) and the output vocabulary trimmed to the tokens that occur in train captions.
- `medium`: `light` plus 5 of 9 blocks in the third vision stage and 3 of 6 text encoder and decoder layers.
- `heavy`: `light` plus 3 of 9 blocks and 2 of 6 layers.
- `_int8`: ONNX Runtime dynamic quantization of the vision MatMul weights plus PyTorch dynamic quantization of the language model Linear layers (qnnpack).

`light`, `medium` and `heavy` were fine-tuned 5 epochs on 100,000 train icons with the teacher captions (teacher-forced cross-entropy, AdamW, lr 2e-5, batch 128, laptop GPU via MPS).

| Level | Vision tower (M params) | Text encoder + decoder (M) | Output layer (M) | Total (M) | Vocabulary kept | Captioner FP32 (MB) | Captioner INT8 (MB) |
|-|-|-|-|-|-|-|-|
| `none` | 90.4 | 100.8 | 39.4 | 231.4 | 51289 | 927.6 | 417.0 |
| `light` | 90.4 | 100.8 | 6.3 | 237.7 | 8240 | 953.0 | 383.8 |
| `medium` | 65.1 | 51.2 | 6.3 | 162.8 | 8240 | 652.8 | 307.6 |
| `heavy` | 52.4 | 34.7 | 6.3 | 133.6 | 8240 | 535.9 | 277.8 |

From `training/florence2_<level>_finetune.json` (`params_after`) and `model_size_mb.captioner` in `speed/`. The original has 231.4 M parameters. The `light` total (237.7 M) is higher than the original because the trimmed output layer (6.3 M) is counted on top of the full token embedding table, which every level keeps; the original ties the two. The file size follows: `light` is slightly bigger than `none`.

Validation exact match with the teacher caption, on 2,000 val icons, after each epoch (epoch 0 is before fine-tuning):

| Epoch | `light` (%) | `medium` (%) | `heavy` (%) |
|-|-|-|-|
| 0 | 46.5 | 0.0 | 0.0 |
| 1 | 64.2 | 59.5 | 56.6 |
| 2 | 68.1 | 67.2 | 64.2 |
| 3 | 73.0 | 71.2 | 69.0 |
| 4 | 75.3 | 73.9 | 71.8 |
| 5 | 75.8 | 73.7 | 71.8 |

From `training/florence2_<level>_finetune.json`. Best epoch: `light` 5, `medium` 4, `heavy` 5. `medium` and `heavy` produce no matching caption before fine-tuning; `light` already matches 46.5% because only windows and vocabulary changed. All three were still rising or flat at epoch 5, so more epochs might help a little; this was not tried.

**INT8 on Florence-2.** Agreement lost by INT8, test split, label agreement against the teacher:

| Level | FP32 (%) | INT8 (%) | Change (points) |
|-|-|-|-|
| `none` | 100.0 | 84.9 | -15.1 |
| `light` | 86.2 | 86.2 | -0.1 |
| `medium` | 84.3 | 83.9 | -0.4 |
| `heavy` | 83.4 | 83.0 | -0.3 |

From `agreement_florence2_<level>[_int8].json`. After fine-tuning, INT8 costs under half a point. On the `none` level, which was not fine-tuned, it costs 15.1 points. Why the fine-tuned levels are so much more robust to quantization was not investigated; they differ from `none` in the trimmed vocabulary and in having been trained on exactly this caption distribution. Static INT8 of the whole vision tower was tried and rejected. In the spike on 224 val crops (`vision_tower_runtime.json`, 6 and 6 threads) the INT8 image path matched 2.2% of captions (cosine 0.45), and INT8 on the convolutions only matched 17.4%. Dynamic INT8 of the language side matched 70.1% of captions before any fine-tuning.

**ONNX Runtime alone.** For the image path of the unchanged model, ONNX Runtime FP32 took 983 ms against 1650 ms in PyTorch for 128 icons, a speedup of 1.7x with cosine 1.0 and 100.0% identical captions (`vision_tower_runtime.json`, equal thread counts). Whole stage on the dev screenshots: `omniparser_v2` 1962 ms against `florence2_none` 1023 ms (1.9x), with identical captions (`speed/`).

## 5. Results

### 5a. Agreement with the original Florence-2 (test split)

| Variant | Exact caption match (%) | Label agreement (%) | Label agreement, teacher not `other` (%) | Variant `other` rate (%) | Unseen crops: exact (%) | Unseen crops: label (%) |
|-|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | 100.0 | 25.8 | 100.0 | 100.0 |
| `florence2_light` | 77.9 | 86.2 | 87.4 | 24.5 | 72.2 | 82.5 |
| `florence2_medium` | 74.8 | 84.3 | 85.8 | 24.1 | 68.7 | 80.2 |
| `florence2_heavy` | 73.8 | 83.4 | 85.4 | 23.4 | 67.3 | 78.9 |
| `florence2_none_int8` | 72.5 | 84.9 | 83.6 | 28.8 | 72.2 | 84.9 |
| `florence2_light_int8` | 77.8 | 86.2 | 87.4 | 24.4 | 72.0 | 82.4 |
| `florence2_medium_int8` | 74.7 | 83.9 | 85.6 | 23.8 | 68.6 | 79.8 |
| `florence2_heavy_int8` | 73.6 | 83.0 | 85.1 | 23.3 | 67.1 | 78.6 |
| `icon_classifier` | 41.2 | 81.2 | 80.0 | 28.0 | 39.0 | 77.6 |
| `icon_classifier_fp32` | 41.5 | 81.7 | 80.7 | 27.9 | 39.1 | 78.1 |

From `agreement_<variant>.json`: 13,495 test icons, 9,330 of them unseen crops. The teacher's own `other` rate is 25.8% (26.5% on unseen crops). `exact_match` is the same caption string; `label_agreement` maps both captions through the label list. The classifier can only produce label strings, so its exact match is low by construction and label agreement is the fair column. Unseen crops are harder for every trained model (for example `icon_classifier` -3.6 points), and not for `none_int8`, which was never trained on this data.

### 5b. Speed per screen (official protocol)

`fastparse-eval` speed task, CPU, dev split (11 screenshots), warmup 2, repeats 3, 8 torch threads. Medians over screens, in ms. Vision and generate are the Florence-2 sub-stages (`caption.vision`, `caption.generate`); the classifier has one (`caption.inference`). For `omniparser_v2` the vision part is inside generate.

| Pipeline | Caption median | Caption p90 | Vision / generate (median) | Speedup (median) | Captioner (MB) | Detector median (control) | OCR median |
|-|-|-|-|-|-|-|-|
| `omniparser_v2` | 1962 | 3100 | - / 1957 | 1.0x | 1083.9 | 283 | 2817 |
| `florence2_none` | 1023 | 1514 | 495 / 529 | 1.9x | 927.6 | 275 | 3072 |
| `florence2_light` | 710 | 992 | 241 / 458 | 2.8x | 953.0 | 263 | 3161 |
| `florence2_medium` | 437 | 578 | 172 / 261 | 4.5x | 652.8 | 263 | 3263 |
| `florence2_heavy` | 346 | 486 | 150 / 189 | 5.7x | 535.9 | 267 | 3405 |
| `florence2_none_int8` | 900 | 1531 | 397 / 495 | 2.2x | 417.0 | 283 | 3460 |
| `florence2_light_int8` | 679 | 1053 | 192 / 483 | 2.9x | 383.8 | 278 | 3586 |
| `florence2_medium_int8` | 392 | 674 | 150 / 237 | 5.0x | 307.6 | 281 | 3348 |
| `florence2_heavy_int8` | 325 | 496 | 132 / 193 | 6.0x | 277.8 | 264 | 3689 |
| `icon_classifier` | 9.3 | 15.1 | inference 8.6 | 212x | 4.3 | 275 | 3546 |
| `icon_classifier_fp32` | 27.3 | 46.0 | inference 26.6 | 72x | 15.2 | 282 | 3027 |

From `speed/<pipeline>_cpu_*.json`. Speedup is the baseline caption median divided by the row's. The detector is identical in every pipeline and serves as a noise control: its medians run from 263 to 283 ms (7.7% spread). The OCR median varies much more, from 2817 to 3689 ms, so compare the caption stage, not `total`, across pipelines. Run-to-run noise on this shared laptop is roughly 10%.

### 5c. Throughput per icon, and the two INT8 regimes

| Level | Per screen FP32 (ms) | Per screen INT8 (ms) | INT8 vs FP32 (%) | Per icon FP32 (ms) | Per icon INT8 (ms) |
|-|-|-|-|-|-|
| `none` | 1023 | 900 | -12.0 | 11.91 | 14.34 |
| `light` | 710 | 679 | -4.4 | 7.1 | 9.36 |
| `medium` | 437 | 392 | -10.3 | 4.84 | 5.85 |
| `heavy` | 346 | 325 | -6.1 | 3.91 | 4.56 |
| `icon_classifier` | 27.3 | 9.3 | -66.1 | 0.5 | 0.14 |

Per screen from `speed/` (8 threads, a screen's icons in one batch); per icon from `ms_per_icon` in `agreement_<variant>.json` (batch 128, 6 threads). For the classifier the pair is FP32 then INT8. The two regimes disagree for Florence-2, and both are reported without picking one:

- **Per screen**, the INT8 caption median is a little lower than FP32 at every level. That gain is inside the roughly 10% run-to-run noise, and the INT8 p90 is higher than the FP32 p90 at every level (table 5b).
- **At batch 128**, INT8 is slower than FP32 at every level.
- **Size** is the solid INT8 benefit: the captioner shrinks from 927.6 to 417.0 MB at `none` and from 535.9 to 277.8 MB at `heavy`.

Per icon the original takes 11.91 ms (`florence2_none`, the unpruned weights), `heavy` 3.91 ms, and the INT8 classifier 0.14 ms. There is no batch-128 number for `omniparser_v2` itself; it has no agreement file.

## 6. Error analysis of the classifier

Test split, `icon_classifier` (INT8), label agreement 81.2% (`errors_icon_classifier.json`). The 18.8% of errors split into:

| Error type | Share of all test icons (%) |
|-|-|
| Teacher gave a label, classifier said `other` | 6.1 |
| Teacher said `other`, classifier gave a label | 4.0 |
| Both gave labels, but different ones | 8.7 |

More than half of the errors (54.0% of them) involve `other` on one side. `other` is the least well defined class, so many of these are probably boundary cases and not wrong icons; they were not inspected one by one.

| Dataset | Test icons | Label agreement (%) |
|-|-|-|
| omniact | 372 | 76.9 |
| os_atlas | 3,043 | 82.4 |
| screen2ax | 2,573 | 81.7 |
| ui_vision | 7,507 | 80.7 |

| Teacher label frequency (train) | Test icons | Label agreement (%) |
|-|-|-|
| 1000 plus | 2,943 | 89.5 |
| 300 to 999 | 3,420 | 82.8 |
| 100 to 299 | 2,418 | 73.4 |
| under 100 | 1,226 | 62.8 |
| other | 3,488 | 84.4 |

Both from `errors_icon_classifier.json`. The spread over datasets is small (omniact has only 372 icons). Rare labels are clearly harder.

Most frequent confusions (teacher label, then classifier label, count). Two kinds show up:

- **Near-synonyms, so the classifier is arguably right:** `next` as `forward` (18), `empty screen` as `blank` (15), `rectangle` as `square` (14) and `square` as `rectangle` (11). The list has separate labels for words the teacher uses almost interchangeably.
- **Real visual mistakes:** `create a new document or file` as `close` (17), `close` as `mail` (14), `mail` as `close` (9), `line` as `minimize` (9), `next` as `back` (9). Some of these are small glyphs that look alike at 64x64.
- **Boundary with `other`:** the three largest confusions are `other` predicted as `close` (38), `blank` (32) and `calendar` (30).

Labels with the lowest agreement (`worst_labels`): `create a new document or file` 18.6% (n=43), `create new item` 35.9% (n=39), `empty bar` 40.0% (n=25), `a horizontal orientation` 44.8% (n=29), `music app` 50.0% (n=22), `slide 1` 50.0% (n=26). These are mostly vague teacher captions ("create new item", "a horizontal orientation") that a human would also struggle to reproduce.

## 7. Dev screenshots

| Variant | Test label agreement (%) | Dev label agreement (%) | Dev minus test (points) | Dev `other` rate (%) | Dev exact match (%) |
|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | +0.0 | 29.2 | 100.0 |
| `florence2_light` | 86.2 | 71.6 | -14.7 | 23.0 | 55.9 |
| `florence2_medium` | 84.3 | 69.1 | -15.2 | 23.4 | 53.0 |
| `florence2_heavy` | 83.4 | 66.6 | -16.8 | 20.5 | 51.8 |
| `florence2_none_int8` | 84.9 | 88.5 | +3.5 | 30.7 | 74.7 |
| `florence2_light_int8` | 86.2 | 72.9 | -13.2 | 23.2 | 56.2 |
| `florence2_medium_int8` | 83.9 | 70.2 | -13.6 | 23.8 | 53.0 |
| `florence2_heavy_int8` | 83.0 | 65.8 | -17.2 | 20.9 | 51.8 |
| `icon_classifier` | 81.2 | 65.6 | -15.5 | 47.8 | 29.4 |
| `icon_classifier_fp32` | 81.7 | 67.8 | -14.0 | 47.0 | 31.1 |

From `agreement_<variant>.json` and `agreement_dev_<variant>.json`. The dev set is 521 icons in 11 screenshots, so one standard error is about 2.0 points near 70% agreement; treat single cells loosely. The teacher's `other` rate is 29.2% on dev against 25.8% on test.

Every trained model loses about 15 points on dev: `light` -14.7, `medium` -15.2, `heavy` -16.8, `icon_classifier` -15.5. `florence2_none_int8`, which was not trained on this data, does not (+3.5). The likely reading is domain shift: the training data is desktop screens, mostly macOS and Linux, and the dev set has Windows, web and mobile screens. One visible symptom: on dev `icon_classifier` says `other` 47.8% of the time against the teacher's 29.2%, while the pruned Florence-2 levels say it less often than the teacher. This is a reading of the numbers, not a tested cause; with no labelled Windows or web screens it cannot be separated from, say, the dev boxes differing in size or style.

### 7b. The team's test screenshots (added 2026-11-29)

After the measurements above, 150 test screenshots were added to the team weights repo (`data/screens/desktop`, 56, and `data/screens/web`, 94). They are not in `data/manifest.json` yet and have no labels on `main`, so this is again agreement with the original Florence-2, run with `eval_agreement.py --screens`.

**Overlap with my training data.** 26 of the 150 (all the `osatlas_*` files) are pixel-identical to OS-Atlas screenshots in the icon dataset: 20 in my train split, 5 in val, 1 in test (`team_test_overlap.json`). The other 124 have no copy among the screenshots I indexed. The two groups are reported separately; only the 124 are a fair test.

| Variant | My test split (%) | 124 clean team test screenshots (%) | Change (points) | Desktop part (%) | Web part (%) | Variant `other` rate (%) | 26 overlapping screenshots (%) |
|-|-|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | +0.0 | 100.0 | 100.0 | 31.3 | 100.0 |
| `florence2_light` | 86.2 | 74.9 | -11.3 | 73.8 | 76.6 | 24.5 | 94.2 |
| `florence2_medium` | 84.3 | 69.6 | -14.7 | 69.5 | 69.7 | 23.7 | 92.1 |
| `florence2_heavy` | 83.4 | 64.0 | -19.3 | 63.8 | 64.3 | 25.9 | 90.9 |
| `florence2_none_int8` | 84.9 | 87.2 | +2.2 | 85.8 | 89.3 | 31.9 | 86.4 |
| `florence2_light_int8` | 86.2 | 75.0 | -11.2 | 74.1 | 76.4 | 24.4 | 93.8 |
| `florence2_medium_int8` | 83.9 | 69.0 | -14.9 | 68.7 | 69.6 | 23.9 | 91.8 |
| `florence2_heavy_int8` | 83.0 | 64.5 | -18.6 | 64.1 | 65.1 | 25.2 | 91.0 |
| `icon_classifier` | 81.2 | 63.3 | -17.9 | 60.0 | 68.4 | 48.3 | 89.0 |
| `icon_classifier_fp32` | 81.7 | 64.8 | -16.9 | 62.1 | 69.0 | 47.8 | 89.9 |

Label agreement, from `agreement_<variant>.json`, `agreement_team_test_<variant>.json` (2,535 icons in 124 screenshots: 1,542 desktop, 993 web) and `agreement_team_test_seen_<variant>.json` (2,534 icons in 26 screenshots). The teacher's `other` rate is 31.3% on the clean screenshots (26.7% desktop, 38.5% web) and 23.5% on the overlapping ones.

- **The dev-set gap is real and shows on a five times larger sample.** On screenshots the models never saw, every trained variant is 11 to 19 points below its number on my own test split. `florence2_none_int8`, which was not trained on my data, does not drop.
- **Heavier pruning generalizes worse.** `light` keeps 74.9%, `heavy` falls to 64.0%, about the same as the classifier (63.3%), although on my test split `heavy` was only 2.8 points behind `light`.
- **The classifier retreats to `other`**: 48.3% of its answers against the teacher's 31.3%.
- **Seen screenshots score 89 to 94%**, above even my own test split, which is what training on them looks like. Any official icon number that includes those 26 screenshots would be inflated for every model trained in this part.

## 8. Findings

1. **The vision tower dominates**, not the decoder: 80.9% of generate time in the profile against 9.6% for the decoder layers (section 4).
2. **A runtime change alone about halves the baseline caption stage with identical captions.** `omniparser_v2` 1962 ms, `florence2_none` 1023 ms (1.9x), and the image path alone is 1.7x in ONNX Runtime at equal threads.
3. **Pruning plus fine-tuning buys a further speedup at a measured agreement cost.** Against `none`: `light` 1.4x faster for -13.8 points of label agreement, `medium` 2.3x for -15.7, `heavy` 3.0x for -16.6. Over the baseline, `heavy` is 5.7x.
4. **INT8 on Florence-2 costs almost no agreement after fine-tuning, and is not reliably faster on this CPU.** Agreement change -0.1 to -0.4 points at the three trained levels. Per screen the INT8 caption median is a little lower than FP32 at every level, inside the noise; at batch 128 it is slower at every level (section 5c). The solid benefit is size, 277.8 MB at `heavy`.
5. **The classifier is two orders of magnitude faster than the baseline** (9.3 ms against 1962 ms, 212x; 37x faster than `heavy`) at 4.3 MB. Its label agreement (81.2%) is 2.2 to 5.1 points below the pruned Florence-2 levels. It outputs only label strings and `other`.
6. **About 81% looks like the ceiling for this teacher and label list at 64x64.** `resnet50` is only 0.2 points better than `efficientnet_lite0`, and the largest error group involves `other`.
7. **Dev gap.** Every trained model loses about 15 points of label agreement on the 11 dev screenshots; the untrained `none_int8` does not (section 7). Domain shift is the likely cause, on n = 521. The team's 124 clean test screenshots confirm it on 2,535 icons: 11 to 19 points below my test split, and `heavy` drops to the classifier's level (section 7b).
8. **After the classifier, OCR limits the pipeline** (section 1): further speedup has to come from OCR.

## 9. Limitations

- **Agreement with a teacher, not gold labels.** If the teacher is wrong, a variant that copies it scores well. The team has no labelled screenshots in the repo yet.
- **`other` rate.** About a quarter of icons are `other`, partly by design (junk captions dropped). Agreement on `other` is easy to score and hard to interpret; the column "teacher not `other`" in 5a removes it.
- **Data.** 3,361 screenshots, desktop heavy, few Windows screens. See section 7.
- **Overlap with the team test set.** 26 of the team's 150 test screenshots are in my dataset (20 of them in train). Until those are swapped out of the test set or the models are retrained without them, icon results on the team test set must exclude them (section 7b).
- **Boxes come from the baseline detector.** Icons were cropped by the baseline YOLO11-m and OCR merge. If the detector or OCR changes, the crops change and this should be rechecked.
- **One shared laptop.** Apple M5 Pro, 18 cores, 24 GB, CPU only, torch 2.15.0, ONNX Runtime 1.32.0, Python 3.12.16. Speed runs were kept only if the detector median was at most 290 ms. Absolute times will differ on the team machines (M2 Pro, GPU node); ratios should carry over better. The official numbers will be re-measured with the same `fastparse-eval` command.
- **CUDA paths exist but were not run.**
- **Weights are not in git.** They are in the team weights repo under `icon_captioner/` (see the team notes). The committed evidence is the JSON under `results/icon_captioner/`, including copies of the training outputs in `results/icon_captioner/training/`.
- **Dev set is small** (521 icons, 11 screenshots), and the fine-tune validation uses 2,000 val icons.

## 10. Integration notes for the team

The message to each teammate, and the disclaimers that go with these numbers, are in [`icon_captioner_team_notes.md`](icon_captioner_team_notes.md). In short:

- **Pipeline names:** `florence2_none`, `florence2_light`, `florence2_medium`, `florence2_heavy`, each with an `_int8` twin, plus `icon_classifier` and `icon_classifier_fp32`. The baseline stays `omniparser_v2`.
- **Captions are label strings.** `icon_classifier` returns one of the 342 labels or the literal `other`. Downstream code that expects a sentence should expect short phrases such as `close` or `more options`.
- **Shared eval scores against gold captions.** Its icon task will only be meaningful if gold labels use this label list (`data/icon_labels/labels.json`) or a label map (`data/icon_labels/label_map.json`).
- **An agreement-with-reference task in the shared eval** would make the Florence-2 comparison official. Today the agreement numbers come from `experiments/icon_captioner/eval_agreement.py`.
- **CUDA:** the classifier needs `onnxruntime-gpu`; without it the pipeline raises an error instead of running on the CPU. The `_int8` Florence-2 pipelines run the FP16 PyTorch model on CUDA.
