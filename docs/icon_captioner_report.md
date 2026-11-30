# Icon captioner: results report

Owner: Alex. Status as of 2026-11-30. Branch `alex/icon-captioner`. How to reproduce everything here is in [`experiments/icon_captioner/README.md`](../experiments/icon_captioner/README.md); this report only gives results.

This is the second version of the report. Three things changed since the first version (2026-11-29), and all numbers below are from the rerun unless they are marked as first models:

- **The team test set arrived** (150 screenshots uploaded by Regan on 2026-11-29: 94 web screenshots of 59 sites and 56 desktop). It is test data only; nothing from it is trained on. It is now the main generalization result. My own test split stays as the in-distribution number.
- **A leak was found and removed.** 26 of the 150 test screenshots (every `osatlas_*` file) were pixel-identical to OS-Atlas Linux screenshots in my first training data (20 in train, 5 in val, 1 in test), and 100 of my 267 OS-Atlas Linux screenshots were near-identical to test screenshots. All OS-Atlas Linux screenshots are now held out (split `held_out`, used for nothing) and every model was retrained. A rerun of the pixel check finds the same 26 copies, all `held_out`.
- **Web data was added.** The first models were 11 to 19 points worse on the 124 clean test screenshots than on my own split, and my data was about 5 percent web while the test set is 63 percent web. I added 11,431 web screenshots from ScreenParse (section 2) and retrained everything. **This design decision was informed by the composition of the test set and by the first models' results on it.** No test image or test caption was trained on, but the test set is no longer blind with respect to that one decision (section 9).

The team's `main` was also merged into this branch (merge commit 1dea105, `main` as of 2026-11-29 21:14, b4f560e). It brought two things that matter here. The 150 test screenshots are now **labelled** on `main` (`data/labels/`, described in `docs/SPEC.md`): 94 web (labels from the DOM), 26 OS-Atlas, 17 Aria-UI and 13 GUI-360 (accessibility labels), all reviewed by eye; SPEC calls them "reviewed drafts, not hand-drawn gold". Icons carry their accessible name in `caption`. And the shared eval has an icon task, `fastparse-eval --split test --tasks icons --label-map <json>`, which I ran for my pipelines (section 5d). The merge also brought the OCR split into finder and reader and an mAP fix; neither changes the caption stage.

## 1. Summary

The proposal lists three deliverables for the icon captioning stage. All three exist and were measured on one laptop:

1. **A compressed Florence-2 baseline** (section 4): the original captioner pruned at three levels and quantized to INT8, plus an unpruned level that only changes the runtime. Pipelines `florence2_<level>` and `florence2_<level>_int8`.
2. **An INT8 icon classifier and its label list** (sections 2 and 3): one label out of 389 plus `other` per icon, all icons of a screen in one batch. Pipelines `icon_classifier` and `icon_classifier_fp32`.
3. **Accuracy and speed for all three versions** - original, compressed and classifier (section 5). A profile of the original model (section 4) came first and changed where the pruning was aimed: most of its time is the vision tower, not the text decoder.

Most accuracy numbers here are agreement with the original fine-tuned Florence-2 (the "teacher"), not with a human label. The one exception is the official icon task (section 5d), which scores against the labelled test screenshots and whose absolute values are low for every pipeline. The pipeline names in the first column are the ones registered in `fastparse/pipeline.py`.

| Pipeline | What | Label agreement, my test split (%) | Label agreement, team test, all 150 (%) | Official icon task, accuracy (%) | `other` rate, team test (%) | Caption stage median (ms/screen) | Speedup over baseline caption stage | Captioner (MB) |
|-|-|-|-|-|-|-|-|-|
| `omniparser_v2` | baseline (the original captioner) | 100.0 (reference) | 100.0 (reference) | 7.3 | 30.4 | 1962 | 1.0x | 1083.9 |
| `florence2_none` | ONNX Runtime image path, same weights | 100.0 | 100.0 | not run | 30.4 | 1023 | 1.9x | 927.6 |
| `florence2_light` | light | 83.0 | 70.5 | 7.5 | 22.3 | 771† | 2.5x† | 957.0 |
| `florence2_medium` | medium | 80.2 | 66.1 | 7.0 | 21.6 | 471† | 4.2x† | 656.9 |
| `florence2_heavy` | heavy | 77.9 | 59.3 | 7.4 | 19.9 | 356† | 5.5x† | 539.9 |
| `florence2_heavy_int8` | heavy, INT8 | 77.6 | 59.4 | not run | 20.0 | 341 | 5.7x | 278.8 |
| `icon_classifier` | classifier, INT8 | 77.7 | 58.9 | 5.8 | 45.1 | 10.4 | 189x | 4.3 |

Read from `agreement_<variant>.json` (my test split, 15,374 icons), `agreement_team_test_<variant>.json` (team test, 5,069 icons), `official_icons/<pipeline>_cpu_*.json` and `speed/<pipeline>_cpu_*.json` (11 dev screenshots, CPU, 8 threads), all under `results/icon_captioner/`. The baseline row has no agreement file of its own; it is the reference, and its `other` rate is the teacher rate in `agreement_team_test_florence2_none.json`. Speedup is the caption median of the earlier, undisturbed `omniparser_v2` run divided by the row's. **† marks a run whose detector median was above 290 ms, so the laptop was busy** (section 5b); those caption medians are probably a few percent too slow. `florence2_none` and `florence2_heavy_int8` have no official icon run. All ten variants are in section 5.

**Two test conditions, two different answers.** On my own split, which comes from the same public datasets as the training data, the pruned levels and the classifier in the table agree with the teacher on 77.6 to 83.0 percent of icons. On the team's 150 test screenshots, which the models never saw, agreement is 58.9 to 70.5 percent. On the 124 screenshots that were never in my data it is 64.4 to 73.8 for the same models (section 7b). Adding web data to the training set did not raise the team-test numbers measurably (section 7b).

**The official baseline.** On the reference M2 Pro (Ayman's run, `results/phase1/omniparser_v2_cpu_20261126-135517.json`, 8 threads) the caption stage is 2,345 ms of 8,889 ms total; the detector is 290 ms and OCR 5,508 ms. My timings are from a different laptop (Apple M5 Pro) and are not official.

**Why the caption stage is no longer the limit.** In my baseline run the stage medians are detector 283 ms, OCR 2,817 ms, caption 1,962 ms, total 5,648 ms (`speed/omniparser_v2_cpu_*.json`; per-stage medians do not add up to the total median). In the `icon_classifier` run the caption stage is 10.4 ms and OCR is 4,498 ms of a 4,821 ms total, 93.3% of it. That run was timed while the laptop was busy and OCR is the noisiest stage (2,817 to 4,498 ms across the eleven runs), so read "93%" as "OCR is almost all of the time", not as an exact share. Further caption work cannot help much; OCR is next.

## 2. Data and label list

**Icons.** 14,792 public screenshots were indexed: 3,361 desktop screenshots from four datasets plus 11,431 ScreenParse web screenshots. Icons were cropped with the baseline pipeline (YOLO11-m boxes after the OCR merge, the same 64x64 crop the baseline captioner uses) and captioned by the original fine-tuned Florence-2. That gave 179,003 icons from 12,506 screenshots; the rest had no icon box. Eight screenshots failed: one truncated image file, and 7 web pages that crash the baseline merge step because they have icon boxes but no OCR text (team notes, Ayman item 9).

**Held out and never used:** 18,443 icons from the 267 OS-Atlas Linux screenshots. The team's test set samples OS-Atlas Linux, and the subset is one desktop with many near-identical frames, so all of it is excluded from the label list, training, validation, calibration and my own test split. **Used:** 160,560 icons from 12,239 screenshots.

| Source | Used icons |
|-|-|
| ServiceNow/ui-vision | 76,524 |
| ScreenParse web (9,160 screenshots) | 39,958 |
| macpaw-research/Screen2AX-Tree | 24,444 |
| OS-Atlas macOS | 15,281 |
| Writer/omniact | 4,353 |

Web is 24.9% of the used icons.

**ScreenParse** (`docling-project/screenparse`, CC-BY-4.0, the dataset Landon's detector distillation also uses) is the web source: twelve of its parquet files spread over the alphabet of hosts (the files are sorted by host), 11,431 screenshots, one per website. Pages of the 59 test sites are skipped by host name (`experiments/icon_captioner/team_test_sites.txt`); none occurred.

**Splits** are by screenshot (hash of the screenshot id), so no screen is in two splits: train 129,419, val 15,767, test 15,374 icons. Test by source: ui-vision 7,507, ScreenParse 3,947, Screen2AX 2,573, OS-Atlas macOS 975, omniact 372. There are 17,188 distinct raw captions, and 25,288 crops are pixel-identical duplicates of another crop. Of the 15,374 test icons, 11,797 are crops whose pixels do not occur in train (the "unseen" columns below). The test set's desktop sources are OS-Atlas, Aria-UI and GUI-360; my training data never contained Aria-UI or GUI-360, and all OS-Atlas Linux is held out.

**How labels are built** (`build_labels.py`, details in the README): captions are normalized, embedded with all-MiniLM-L6-v2 and grouped by agglomerative clustering (cosine distance, average linkage, threshold 0.3). Captions seen fewer than 8 times, and labels with fewer than 40 train icons, go to `other`. A hand-reviewed overrides file renames, merges or drops clusters (114 entries, 45 of them drops to `other`) and pins single captions to a label (29 entries). It was reviewed again after the web data arrived, with contact sheets of icon crops for doubtful clusters. The result is 389 labels plus `other`. Two examples of what the review caught: the captions "in" and "initiative social hub" are both the LinkedIn logo and were merged into `linkedin`, and country names are flag icons and became `flag`.

| Split | `other` rate (%) |
|-|-|
| train | 27.4 |
| val | 27.0 |
| test | 27.3 |

From `label_stats.json`. One garbage caption that looks like an SVG path ("m00l05 455z") is 4.1% of the used icons and goes to `other`. So `other` is a mix of junk, rare captions and ambiguous icons, and a large `other` rate is partly by design. In test, 6.7% of icons carry a caption never seen in train, and 78.3% of those map to `other`.

| Label | Train icons | Raw captions merged into it (first three) |
|-|-|-|
| `next` | 5,551 | next; next help; next up |
| `close` | 4,184 | close; close or cancel action; cancel |
| `search` | 3,634 | search; find; search function |
| `calendar` | 3,464 | 1 september 2014; 2 september 2014; a calendar date |
| `blank` | 2,157 | a blank space for text or image; empty; a blank space for entering or exiting a document |
| `mail` | 1,950 | mail; email or mail; mailbox |
| `list` | 1,315 | a menu or list option; list; a dropdown menu |
| `minimize` | 1,309 | minimize; minimize the window; minimize window |

From `label_stats.json` (`top_labels`). The labels are the teacher's words, so some are odd: `next` includes "next up", `calendar` is mostly dates, `blank` is many "a blank space for..." captions.

**Why this cut.** The grid in `label_stats.json` (`coverage_grid`) shows the share of train icons that get a real label (not `other`):

| Minimum train icons per label | Maximum labels | Labels kept | Train coverage (%) |
|-|-|-|-|
| 20 | 400 | 400 | 72.9 |
| 20 | 800 | 654 | 78.3 |
| 40 | 100 | 100 | 52.9 |
| 40 | 200 | 200 | 64.1 |
| 40 | 400 | 389 | 72.6 |
| 80 | 400 | 214 | 65.0 |
| 160 | 400 | 138 | 58.4 |

The chosen setting (40 and 400) keeps 389 labels and covers 72.6% of train; the label cap of 400 was not reached. Going to 20 icons per label would add 265 classes (654 labels) for +5.7 points of coverage, each with under 40 examples to learn from. Going to 100 labels loses a lot of coverage.

## 3. Icon classifier

Setup: timm backbones pretrained on ImageNet, 64x64 input, normalization inside the graph, 15 epochs, exported to ONNX (opset 17), static INT8 with ONNX Runtime (QDQ, per-channel) calibrated on train crops. One batch holds all icons of a screen. Accuracy below is val top-1 against the teacher label on the 15,767 val icons.

| Architecture | Best epoch | Val top-1 FP32 (%) | Macro accuracy (%) | Predicted `other` (%) | Val top-1 INT8 (%) | FP32 vs INT8 same prediction (%) | Size FP32 / INT8 (MB) | ONNX Runtime batch 128 FP32 / INT8 (ms) |
|-|-|-|-|-|-|-|-|-|
| `efficientnet_lite0` | 15 | 76.7 | 59.5 | 31.6 | 76.3 | 96.4 | 15.4 / 4.3 | 59.7 / 17.3 |
| `mobilenetv2_100` | 14 | 76.4 | 58.7 | 32.1 | 75.9 | 95.9 | 10.9 / 3.1 | 26.8 / 15.2 |
| `resnet50` | 15 | 77.5 | 60.6 | 31.6 | not quantized | - | - | - |

From `training/classifier_<arch>_metrics.json` and `_quant_check.json` (6 threads). The teacher's `other` rate on val is 27.0%; every model predicts `other` somewhat more often than that (31.6 to 32.1%).

- **`efficientnet_lite0` is the installed classifier.** `mobilenetv2_100` is an equal alternative: EfficientNet is ahead by 0.3 points in FP32 and 0.4 in INT8, and one standard error on 15,767 icons is about 0.3 points. In exchange MobileNet is smaller (3.1 against 4.3 MB in INT8) and faster in ONNX Runtime.
- **INT8 costs 0.4 points on val** for `efficientnet_lite0` (76.7% to 76.3%) and 0.3 points on my test split (78.0% to 77.7%, `agreement_icon_classifier_fp32.json` and `agreement_icon_classifier.json`). The file shrinks from 15.4 to 4.3 MB, and the per-screen caption median goes from 27.9 to 10.4 ms (2.7x; `speed/icon_classifier*_cpu_*.json`). Per icon at batch 128 it is 0.51 ms in FP32 and 0.19 ms in INT8 (`ms_per_icon`; measured while the laptop was busy, so indicative).
- **Capacity check.** `resnet50` (about 6 times larger, never quantized) reaches 77.5% against 76.7%, a gain of 0.8 points, a bit over two standard errors. So capacity is not worth nothing, but a model 6 times larger buys less than one point; most of the remaining gap to the teacher is label noise and the label list. The first version of this report found a gain of 0.2 points; with the larger and more varied data it is now 0.8.

## 4. Compressed Florence-2

**What the profile shows.** The proposal assumed the autoregressive decoder dominates. It does not. Profile of the original model on CPU, 128 icons in one batch, 15 decode steps, total 2845 ms:

| Part | Time (ms) | Share (%) |
|-|-|-|
| DaViT vision tower | 2301 | 80.9 |
| Text encoder | 107 | 3.8 |
| Decoder layers | 272 | 9.6 |
| Output layer | 113 | 4.0 |
| Other generate overhead | 52.0 | 1.8 |

From `florence_profile_cpu.json` (PyTorch, 8 threads; not rerun, because the original model did not change). Inside the vision tower, the window size is 12 at every stage, but the feature maps are only 16x16, 8x8, 4x4 and 2x2 at a 64x64 input, so most window tokens are zero padding:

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
| `light` | 90.4 | 100.8 | 7.3 | 238.8 | 9554 | 957.0 | 384.8 |
| `medium` | 65.1 | 51.2 | 7.3 | 163.8 | 9554 | 656.9 | 308.6 |
| `heavy` | 52.4 | 34.7 | 7.3 | 134.6 | 9554 | 539.9 | 278.8 |

From `training/florence2_<level>_finetune.json` (`params_after`) and `model_size_mb.captioner` in `speed/`. The original has 231.4 M parameters. The `light` total (238.8 M) is higher than the original because the trimmed output layer (7.3 M) is counted on top of the full token embedding table, which every level keeps; the original ties the two. The file size follows: `light` is slightly bigger than `none`. The kept vocabulary is 9,554 tokens (8,240 in the first version).

Validation exact match with the teacher caption, on 2,000 val icons, after each epoch (epoch 0 is before fine-tuning):

| Epoch | `light` (%) | `medium` (%) | `heavy` (%) |
|-|-|-|-|
| 0 | 46.0 | 0.0 | 0.0 |
| 1 | 59.7 | 54.8 | 51.1 |
| 2 | 64.1 | 61.0 | 59.0 |
| 3 | 67.0 | 63.7 | 60.9 |
| 4 | 70.2 | 66.6 | 64.5 |
| 5 | 70.3 | 67.1 | 64.7 |

From `training/florence2_<level>_finetune.json`. Best epoch is 5 for all three. `medium` and `heavy` produce no matching caption before fine-tuning; `light` already matches 46.0% because only windows and vocabulary changed. From epoch 4 to 5 the three curves moved by 0.1 to 0.5 points, after gaining about 3 points from epoch 3 to 4, so they are close to flat; more epochs might help a little, and this was not tried.

**INT8 on Florence-2.** Agreement lost by INT8, my test split, label agreement against the teacher:

| Level | FP32 (%) | INT8 (%) | Change (points) |
|-|-|-|-|
| `none` | 100.0 | 85.6 | -14.4 |
| `light` | 83.0 | 82.6 | -0.4 |
| `medium` | 80.2 | 80.1 | -0.1 |
| `heavy` | 77.9 | 77.6 | -0.3 |

From `agreement_florence2_<level>[_int8].json`. After fine-tuning, INT8 costs under half a point. On the `none` level, which was not fine-tuned, it costs 14.4 points. Why the fine-tuned levels are so much more robust to quantization was not investigated; they differ from `none` in the trimmed vocabulary and in having been trained on exactly this caption distribution. Static INT8 of the whole vision tower was tried and rejected. In the spike on 224 val crops (`vision_tower_runtime.json`, 6 and 6 threads) the INT8 image path matched 0.4% of captions (cosine 0.42), and INT8 on the convolutions only matched 16.5%. Dynamic INT8 of the language side matched 77.7% of captions before any fine-tuning, and at batch 128 it took 815 ms against 530 ms in FP32.

**ONNX Runtime alone.** For the image path of the unchanged model, ONNX Runtime FP32 took 1003 ms against 1637 ms in PyTorch for 128 icons, a speedup of 1.6x with cosine 1.0 and 100.0% identical captions (`vision_tower_runtime.json`, equal thread counts). Whole stage on the dev screenshots: `omniparser_v2` 1962 ms against `florence2_none` 1023 ms (1.9x), with identical captions (`speed/`; both runs are undisturbed).

## 5. Results

### 5a. Agreement with the original Florence-2 (all three test conditions)

My own test split (in distribution), 15,374 icons:

| Variant | Exact caption match (%) | Label agreement (%) | Label agreement, teacher not `other` (%) | Variant `other` rate (%) | Unseen crops: exact (%) | Unseen crops: label (%) |
|-|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | 100.0 | 27.3 | 100.0 | 100.0 |
| `florence2_light` | 72.4 | 83.0 | 84.4 | 25.3 | 67.2 | 79.8 |
| `florence2_medium` | 69.1 | 80.2 | 82.4 | 24.3 | 63.7 | 76.6 |
| `florence2_heavy` | 66.7 | 77.9 | 80.8 | 23.2 | 60.9 | 73.8 |
| `florence2_none_int8` | 72.6 | 85.6 | 84.2 | 29.9 | 72.7 | 85.8 |
| `florence2_light_int8` | 71.8 | 82.6 | 84.1 | 25.2 | 66.6 | 79.4 |
| `florence2_medium_int8` | 68.8 | 80.1 | 82.2 | 24.4 | 63.5 | 76.5 |
| `florence2_heavy_int8` | 66.3 | 77.6 | 80.5 | 23.2 | 60.6 | 73.5 |
| `icon_classifier` | 38.3 | 77.7 | 75.5 | 31.2 | 37.0 | 74.3 |
| `icon_classifier_fp32` | 38.4 | 78.0 | 75.7 | 31.4 | 37.0 | 74.7 |

From `agreement_<variant>.json`: 15,374 test icons, 11,797 of them unseen crops. The teacher's own `other` rate is 27.3% (27.1% on unseen crops). `exact_match` is the same caption string; `label_agreement` maps both captions through the label list. The classifier can only produce label strings, so its exact match is low by construction and label agreement is the fair column. Unseen crops are harder for every trained model (for example `icon_classifier` -3.4 points), and not for `none_int8`, which was never trained on this data.

All three test conditions side by side (label agreement):

| Variant | My test split, 15,374 icons (%) | Team test, all 150 screenshots, 5,069 icons (%) | Dev, 11 screenshots, 521 icons (%) |
|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | 100.0 |
| `florence2_light` | 83.0 | 70.5 | 73.5 |
| `florence2_medium` | 80.2 | 66.1 | 67.2 |
| `florence2_heavy` | 77.9 | 59.3 | 68.1 |
| `florence2_none_int8` | 85.6 | 86.8 | 89.1 |
| `florence2_light_int8` | 82.6 | 70.6 | 74.3 |
| `florence2_medium_int8` | 80.1 | 65.7 | 67.2 |
| `florence2_heavy_int8` | 77.6 | 59.4 | 67.6 |
| `icon_classifier` | 77.7 | 58.9 | 66.0 |
| `icon_classifier_fp32` | 78.0 | 59.5 | 65.8 |

From `agreement_<variant>.json`, `agreement_team_test_<variant>.json` and `agreement_dev_<variant>.json`. Details and discussion: dev in section 7, team test in section 7b. The numbers on my own split fell compared with the first version (for example `light` 86.2 to 83.0). The test split and the label list both changed, so the two sets of numbers are not on the same icons and not against the same labels.

### 5b. Speed per screen (official protocol)

`fastparse-eval` speed task, CPU, dev split (11 screenshots), warmup 2, repeats 3, 8 torch threads. Medians over screens, in ms. Vision and generate are the Florence-2 sub-stages (`caption.vision`, `caption.generate`); the classifier has one (`caption.inference`). For `omniparser_v2` the vision part is inside generate.

| Pipeline | Caption median | Caption p90 | Vision / generate (median) | Speedup (median) | Captioner (MB) | Detector median (control) | Disturbed (detector above 290 ms) | OCR median |
|-|-|-|-|-|-|-|-|-|
| `omniparser_v2` | 1962 | 3100 | - / 1957 | 1.0x | 1083.9 | 283 | no | 2817 |
| `florence2_none` | 1023 | 1514 | 495 / 529 | 1.9x | 927.6 | 275 | no | 3072 |
| `florence2_light` | 771 | 1044 | 234 / 529 | 2.5x | 957.0 | 304 | yes | 3605 |
| `florence2_medium` | 471 | 603 | 184 / 293 | 4.2x | 656.9 | 310 | yes | 3591 |
| `florence2_heavy` | 356 | 514 | 141 / 207 | 5.5x | 539.9 | 315 | yes | 3919 |
| `florence2_none_int8` | 900 | 1531 | 397 / 495 | 2.2x | 417.0 | 283 | no | 3460 |
| `florence2_light_int8` | 718 | 1079 | 180 / 526 | 2.7x | 384.8 | 312 | yes | 3863 |
| `florence2_medium_int8` | 440 | 667 | 142 / 288 | 4.5x | 308.6 | 311 | yes | 3804 |
| `florence2_heavy_int8` | 341 | 484 | 117 / 220 | 5.7x | 278.8 | 284 | no | 4277 |
| `icon_classifier` | 10.4 | 17.5 | inference 9.7 | 189x | 4.3 | 286 | no | 4498 |
| `icon_classifier_fp32` | 27.9 | 50.4 | inference 27.2 | 70.4x | 15.4 | 272 | no | 3820 |

From `speed/<pipeline>_cpu_*.json`. Speedup is the baseline caption median divided by the row's.

**Timing conditions, and what to trust.** `omniparser_v2`, `florence2_none` and `florence2_none_int8` are the earlier runs from 2026-11-29 (their weights did not change; their detector medians are under 290 ms). The other eight pipelines were rerun with the retrained weights on the night of 2026-11-30, while other, unrelated work was running on the laptop the whole time, so waiting for a quiet machine was dropped. Each of the eight was timed up to three times and the try with the lowest detector median was kept; the other tries are not in the repo. The detector stage is identical in every pipeline, so its median is the control: 272 to 286 ms in the runs that were not disturbed, against 304 to 315 ms in the five rows marked disturbed. In those five the detector ran 7 to 11 percent slower than normal, so their caption medians are probably a few percent too slow, and their speedups too small. Caption medians varied by under 4 percent between the three tries of each pipeline. Run-to-run noise is roughly 10 percent. The OCR median varies much more (2,817 to 4,498 ms), so compare the caption stage, not `total`, across pipelines. The speedups use the undisturbed baseline run, so they are conservative for the disturbed rows. Neither these numbers nor the ratios are official until rerun on the team machines.

### 5c. Throughput per icon, and the two INT8 regimes

| Level | Per screen FP32 (ms) | Per screen INT8 (ms) | INT8 vs FP32 (%) | Per icon FP32 (ms) | Per icon INT8 (ms) |
|-|-|-|-|-|-|
| `none` | 1023 | 900 | -12.0 | 13.93 | 14.62 |
| `light` | 771† | 718† | -6.9 | 8.26 | 9.68 |
| `medium` | 471† | 440† | -6.6 | 5.26 | 6.28 |
| `heavy` | 356† | 341 | -4.0 | 4.29 | 5.07 |
| `icon_classifier` | 27.9 | 10.4 | -62.8 | 0.51 | 0.19 |

Per screen from `speed/` (8 threads, a screen's icons in one batch; † marks a disturbed run); per icon from `ms_per_icon` in `agreement_<variant>.json` (batch 128, 6 threads, measured under the same load, so indicative). For the classifier the pair is FP32 then INT8. The two regimes disagree for Florence-2, and both are reported without picking one:

- **Per screen**, the INT8 caption median is lower than FP32 at every level, by 12.0% at `none` (1023 to 900 ms), 6.9% at `light`, 6.6% at `medium` and 4.0% at `heavy`. Only `none` is outside the roughly 10% run-to-run noise, and it is one pair of runs, both undisturbed. The other three pairs are inside the noise and are not clean comparisons: the `light` and `medium` runs were all disturbed, and at `heavy` the FP32 run was disturbed (detector 315 ms) while the INT8 run was not (284 ms). The INT8 p90 is higher than the FP32 p90 at `none`, `light` and `medium` and lower at `heavy` (484 against 514 ms).
- **At batch 128** (`ms_per_icon`, one measurement per variant, taken under load), INT8 is slower than FP32 at every level: by 5% at `none` (13.93 to 14.62 ms, inside the noise) and by 17 to 19% at `light`, `medium` and `heavy`.
- **Size** is the solid INT8 benefit: the captioner shrinks from 927.6 to 417.0 MB at `none` and from 539.9 to 278.8 MB at `heavy`.

Per icon the original takes 13.93 ms (`florence2_none`, the unpruned weights), `heavy` 4.29 ms, and the INT8 classifier 0.19 ms. There is no batch-128 number for `omniparser_v2` itself; it has no agreement file.

### 5d. Official icon task (labelled test split)

The shared eval's icon task, on the 150 labelled team test screenshots, run on my laptop with one repeat (not an official run):

```bash
fastparse-eval --pipeline <p> --device cpu --split test --tasks icons --label-map data/icon_labels/label_map.json --out results/icon_captioner/official_icons
```

| Pipeline | Labelled icons | Matched to a predicted box at IoU 0.5 (%) | Label accuracy, all labelled icons (%) | Correct icons (derived) | Correct among matched icons (derived, %) |
|-|-|-|-|-|-|
| `omniparser_v2` | 3,888 | 52.1 | 7.3 | 284 | 14.0 |
| `florence2_none` | not run | not run | not run | not run | not run |
| `florence2_light` | 3,888 | 52.1 | 7.5 | 290 | 14.3 |
| `florence2_medium` | 3,888 | 52.1 | 7.0 | 273 | 13.5 |
| `florence2_heavy` | 3,888 | 52.1 | 7.4 | 288 | 14.2 |
| `icon_classifier` | 3,888 | 52.1 | 5.8 | 227 | 11.2 |

From `official_icons/<pipeline>_cpu_<time>.json` (`icons.labeled_icons`, `icons.matched`, `icons.label_accuracy`). The files hold no per-source breakdown, so none is given. The last two columns are derived from `label_accuracy` and `matched`.

**This is the first number in my part that is scored against labels not produced by Florence-2.** A labelled icon counts as correct when a predicted element overlaps it at IoU 0.5 and the prediction's caption, passed through the caption-to-label map, equals the labelled name after normalization. Unmatched labelled icons count as wrong. Only the prediction side is mapped. The labelled names are accessible names from the applications ("close window" where my list has `close`, application names such as "thunderbird mail"), so the absolute values are low for every pipeline, the unchanged baseline included. **Read the column as a comparison between pipelines on equal terms, not as absolute icon accuracy.**

What the files show: the baseline scores 7.3%, `florence2_heavy` 7.4% and `icon_classifier` 5.8%. All pipelines share the detector and OCR, so the same 52.1% of labelled icons are matched to a predicted box and only the captions differ. `heavy` is 4 icons ahead of the baseline out of 3,888, which is no difference. The classifier is 57 icons (1.5 points) behind the baseline. `florence2_light` scores 7.5% (290 icons, 6 ahead of the baseline) and `florence2_medium` 7.0% (273 icons, 11 behind it). Taken together, the five numbers fall into two groups. The baseline and the three pruned Florence-2 levels are less than half a point apart (7.0 to 7.5%, 273 to 290 icons out of 3,888), and the order does not follow the amount of pruning: `light` is highest, `medium` lowest and `heavy` in between. I did not test whether a difference of this size is more than noise, and I would not read any order into it. The classifier is lower, 46 to 63 icons behind each of the four. Agreement with the teacher (5a) and this task measure different things: `heavy` copies the baseline's label on 77.9% of icons of my split, yet the two score the same here, and I did not check which labelled icons the correct answers are.

## 6. Error analysis of the classifier

Test split, `icon_classifier` (INT8), label agreement 77.7% (`errors_icon_classifier.json`). The 22.3% of errors split into:

| Error type | Share of all test icons (%) |
|-|-|
| Teacher gave a label, classifier said `other` | 8.4 |
| Teacher said `other`, classifier gave a label | 4.5 |
| Both gave labels, but different ones | 9.4 |

More than half of the errors (57.9% of them) involve `other` on one side. `other` is the least well defined class, so many of these are probably boundary cases and not wrong icons; they were not inspected one by one.

| Dataset | Test icons | Label agreement (%) |
|-|-|-|
| omniact | 372 | 74.5 |
| OS-Atlas macOS | 975 | 79.4 |
| Screen2AX | 2,573 | 82.0 |
| ScreenParse (web) | 3,947 | 68.4 |
| ui-vision | 7,507 | 81.1 |

| Teacher label frequency (train) | Test icons | Label agreement (%) |
|-|-|-|
| 1000 plus | 3,356 | 87.5 |
| 300 to 999 | 4,052 | 78.7 |
| 100 to 299 | 2,368 | 66.3 |
| under 100 | 1,407 | 53.2 |
| other | 4,191 | 83.6 |

Both from `errors_icon_classifier.json`. ScreenParse (web) is now the hardest source: 68.4% against 74.5 to 82.0% for the desktop sources, on the largest group after ui-vision. Rare labels are clearly harder, as before.

Most frequent confusions (teacher label, then classifier label, count). Three kinds show up:

- **Near-synonyms, so the classifier is arguably right:** `next` as `forward` (18) and `forward` as `next` (16), `blank` as `empty screen` (13) and `empty screen` as `blank` (10), `rectangle` as `square` (12) and `square` as `rectangle` (11). The list has separate labels for words the teacher uses almost interchangeably.
- **Real visual mistakes:** `close` as `mail` (20), `create a new document or file` as `close` (16), `next` as `back` (11), `table` as `window` (11). Some of these are small glyphs that look alike at 64x64.
- **Boundary with `other`:** the largest confusions are `other` predicted as `blank` (41), `close` as `other` (39), `blank` as `other` (32), `calendar` as `other` (31) and `other` as `close` (31).

One flaw of the label list shows up here: the teacher's `add` is predicted as the label `add new project project project` (17 times). That label is named after a degenerate teacher caption, and the clustering put it next to `add`. I did not clean it up.

The seven labels with the lowest agreement (the first seven entries of `worst_labels`): `create a new document or file` 18.2% (n=44), `a painting or painting tool` 28.1% (n=32), `music app` 29.2% (n=24), `design` 36.4% (n=22), `a horizontal orientation` 36.7% (n=30), `a horizontal bar of text` 37.1% (n=35), `create new item` 41.7% (n=36). These are mostly vague teacher captions that a human would also struggle to reproduce.

## 7. Dev screenshots

| Variant | My test split (%) | Dev (%) | Dev minus my split (points) | Dev, first models (%) | Dev `other` rate (%) | Dev exact match (%) |
|-|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | +0.0 | 100.0 | 30.3 | 100.0 |
| `florence2_light` | 83.0 | 73.5 | -9.5 | 71.6 | 21.9 | 58.5 |
| `florence2_medium` | 80.2 | 67.2 | -13.0 | 69.1 | 21.9 | 51.3 |
| `florence2_heavy` | 77.9 | 68.1 | -9.8 | 66.6 | 20.7 | 53.7 |
| `florence2_none_int8` | 85.6 | 89.1 | +3.5 | 88.5 | 30.3 | 74.7 |
| `florence2_light_int8` | 82.6 | 74.3 | -8.3 | 72.9 | 24.0 | 57.2 |
| `florence2_medium_int8` | 80.1 | 67.2 | -12.9 | 70.3 | 21.7 | 51.6 |
| `florence2_heavy_int8` | 77.6 | 67.6 | -10.1 | 65.8 | 20.9 | 52.4 |
| `icon_classifier` | 77.7 | 66.0 | -11.7 | 65.6 | 45.7 | 29.9 |
| `icon_classifier_fp32` | 78.0 | 65.8 | -12.1 | 67.8 | 45.7 | 29.2 |

From `agreement_<variant>.json`, `agreement_dev_<variant>.json` and, for the first models, `git show d5ff86b:results/icon_captioner/agreement_dev_<variant>.json`. The dev set is 521 icons in 11 screenshots, so one standard error is about 2 points near 70% agreement; treat single cells loosely. The teacher's `other` rate is 30.3% on dev against 27.3% on my test split.

**Did the gap to my own split shrink?** Yes, on paper: the trained models lose 8.3 to 13.0 points on dev now, against 13.2 to 17.2 points before (`light` -9.5 against -14.7, `heavy` -9.8 against -16.8, `icon_classifier` -11.7 against -15.5). But dev agreement itself barely moved: `light` 71.6 to 73.5, `medium` 69.1 to 67.2, `heavy` 66.6 to 68.1, `icon_classifier` 65.6 to 66.0, all inside the noise of 521 icons. The gap shrank mainly because the in-distribution numbers fell (for example `light` 86.2 to 83.0), not because dev got better. `florence2_none_int8`, which was not trained on this data, still does not lose anything (+3.5).

The likely reading is still domain shift: the dev set has Windows, web and mobile screens, and the training data is mostly desktop. One visible symptom: on dev `icon_classifier` says `other` 45.7% of the time against the teacher's 30.3%, while the pruned Florence-2 levels say it less often than the teacher. This is a reading of the numbers, not a tested cause.

### 7b. Team test set

150 screenshots uploaded by Regan on 2026-11-29: 94 web (59 sites) and 56 desktop (26 OS-Atlas, 17 Aria-UI, 13 GUI-360). The run is `eval_agreement.py --screens`, so these are again agreements with the original Florence-2, in 5,069 icons: 993 web and 4,076 desktop, of which 2,534 are in the 26 OS-Atlas screenshots.

**Retrained models, all 150, web, desktop and OS-Atlas:**

| Variant | All 150 (%) | Web, 94 screenshots (%) | Desktop, 56 screenshots (%) | The 26 OS-Atlas screenshots (%) | Variant `other` rate, all 150 (%) | Variant `other` rate, web (%) |
|-|-|-|-|-|-|-|
| teacher (`omniparser_v2`) | - | - | - | - | 30.4 | 34.9 |
| `florence2_none` | 100.0 | 100.0 | 100.0 | 100.0 | 30.4 | 34.9 |
| `florence2_light` | 70.5 | 75.6 | 69.2 | 67.2 | 22.3 | 27.6 |
| `florence2_medium` | 66.1 | 69.9 | 65.1 | 63.2 | 21.6 | 27.2 |
| `florence2_heavy` | 59.3 | 66.8 | 57.5 | 54.1 | 19.9 | 24.6 |
| `florence2_none_int8` | 86.8 | 88.6 | 86.3 | 86.8 | 30.7 | 34.0 |
| `florence2_light_int8` | 70.6 | 74.6 | 69.6 | 67.2 | 22.4 | 27.5 |
| `florence2_medium_int8` | 65.7 | 69.5 | 64.7 | 63.3 | 21.0 | 26.8 |
| `florence2_heavy_int8` | 59.4 | 66.6 | 57.7 | 54.5 | 20.0 | 24.5 |
| `icon_classifier` | 58.9 | 66.6 | 57.0 | 52.5 | 45.1 | 45.6 |
| `icon_classifier_fp32` | 59.5 | 67.9 | 57.5 | 53.4 | 45.8 | 45.8 |

From `agreement_team_test_<variant>.json` (all 150, with `by_group`) and `agreement_team_test_osatlas_<variant>.json` (the 26 OS-Atlas screenshots, 2,534 icons; its `excluded` field is 124). The teacher's `other` rate is 30.4% over all 150 and 34.9% on web. The pruned Florence-2 levels say `other` less often than the teacher (19.9 to 22.4% against 30.4%); the classifier says it far more often (45.1% INT8, 45.8% FP32). The `none_int8` row never saw my data and scores 86.8% on the 150; it is the control for the others.

**Before and after, on the same screenshots.** The first models (commit d5ff86b) were scored on the 124 screenshots that were not in my training data: 2,535 icons, 1,542 desktop and 993 web (`git show d5ff86b:results/icon_captioner/agreement_team_test_<variant>.json`; its `n` is 2,535 and `excluded` is 26). The retrained models were scored on all 150. To compare like with like, **the "retrained" columns for the 124 are derived**, as (n_all x label_all - n_os x label_os) / (n_all - n_os), from the all-150 file and the OS-Atlas file; the desktop part of the 124 is derived the same way from the `desktop` group. The web group is the same 993 icons in both versions, so its retrained numbers are read directly.

| Variant | 124 clean: first models (%) | 124 clean: retrained, derived (%) | Change (points) | Web: first (%) | Web: retrained (%) | Change (points) | Desktop of the 124: first (%) | Desktop of the 124: retrained, derived (%) | Change (points) |
|-|-|-|-|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | +0.0 | 100.0 | 100.0 | +0.0 | 100.0 | 100.0 | +0.0 |
| `florence2_light` | 74.9 | 73.8 | -1.1 | 76.6 | 75.6 | -1.0 | 73.8 | 72.6 | -1.2 |
| `florence2_medium` | 69.6 | 68.9 | -0.7 | 69.7 | 69.9 | +0.2 | 69.5 | 68.2 | -1.3 |
| `florence2_heavy` | 64.0 | 64.4 | +0.4 | 64.4 | 66.8 | +2.4 | 63.8 | 62.9 | -0.9 |
| `florence2_none_int8` | 87.2 | 86.7 | -0.4 | 89.3 | 88.6 | -0.7 | 85.8 | 85.5 | -0.3 |
| `florence2_light_int8` | 75.0 | 74.0 | -1.0 | 76.4 | 74.6 | -1.8 | 74.1 | 73.5 | -0.5 |
| `florence2_medium_int8` | 69.0 | 68.0 | -1.0 | 69.6 | 69.5 | -0.1 | 68.7 | 67.1 | -1.6 |
| `florence2_heavy_int8` | 64.5 | 64.4 | -0.1 | 65.1 | 66.6 | +1.5 | 64.1 | 63.0 | -1.1 |
| `icon_classifier` | 63.3 | 65.2 | +1.9 | 68.4 | 66.6 | -1.8 | 60.0 | 64.3 | +4.3 |
| `icon_classifier_fp32` | 64.8 | 65.6 | +0.8 | 69.0 | 67.9 | -1.1 | 62.1 | 64.2 | +2.1 |

**What the comparison shows.** Adding web data did not help measurably on the 124 clean screenshots, and it did not help on web:

- **On the 124 clean screenshots**, the change is between -1.1 and +1.9 points. Three of the ten variants are higher: `heavy` (+0.4), `icon_classifier` (+1.9) and `icon_classifier_fp32` (+0.8). Six are lower, by 0.1 to 1.1 points: `light`, `medium`, `light_int8`, `medium_int8`, `heavy_int8` and `none_int8` (-0.4, never trained on my data). `none` is unchanged at 100. One standard error on 2,535 icons near 65% is about 1 point, more once icons from the same screenshot are counted as correlated, so most of these changes are noise.
- **On web**, the same 993 icons, the change is -1.8 to +2.4 points with no consistent sign: `heavy` +2.4 and `heavy_int8` +1.5, but the classifier -1.8, `light_int8` -1.8 and `light` -1.0. Web grew from about 5% to 24.9% of the training icons, and web agreement did not rise.
- **On the desktop part of the 124**, the classifier gained (+4.3 INT8, +2.1 FP32) and the trained Florence-2 variants lost 0.5 to 1.6 points (`none_int8`, which never trained on my data, lost 0.3). The classifier's gain on desktop is the largest single change in the table. I did not test why.
- The label list changed as well (342 labels plus `other` in the first version, 389 plus `other` now), so the two columns agree with the teacher on different label sets. The comparison is a fair reading of "did the retrained system agree with the teacher more", not a controlled test of the web data alone, which would need the old label list with the new data.

So the headline: **the web data brought no measurable gain on the team's clean screenshots.** The gap between my own split and the team test did shrink, from 11 to 19 points to about 9 to 14 points on the 124 (for example `light` 83.0 against 73.8, `heavy` 77.9 against 64.4), but that is because my own split numbers fell, not because the team test numbers rose. The other findings of the first version hold: heavier pruning generalizes worse (`light` 73.8, `medium` 68.9, `heavy` 64.4 on the 124, a spread of 9.4 points between `light` and `heavy`, against 5.1 points on my split), and the classifier retreats to `other`.

**What happened on the 26 OS-Atlas screenshots.** In the first models these 26 were in the training data, and the models scored 89.0 to 94.2% on them. Now they are held out:

| Variant | First models, trained on these 26 (%) | Retrained, held out (%) | Change (points) | Retrained, other 124 (%) | 26 minus 124 (points) |
|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | +0.0 | 100.0 | +0.0 |
| `florence2_light` | 94.2 | 67.2 | -27.0 | 73.8 | -6.6 |
| `florence2_medium` | 92.1 | 63.2 | -28.9 | 68.9 | -5.7 |
| `florence2_heavy` | 90.9 | 54.1 | -36.8 | 64.4 | -10.3 |
| `florence2_none_int8` | 86.4 | 86.8 | +0.4 | 86.7 | +0.0 |
| `florence2_light_int8` | 93.8 | 67.2 | -26.6 | 74.0 | -6.8 |
| `florence2_medium_int8` | 91.8 | 63.3 | -28.5 | 68.0 | -4.8 |
| `florence2_heavy_int8` | 91.0 | 54.5 | -36.5 | 64.4 | -9.9 |
| `icon_classifier` | 89.0 | 52.5 | -36.5 | 65.2 | -12.7 |
| `icon_classifier_fp32` | 89.9 | 53.4 | -36.5 | 65.6 | -12.3 |

From `agreement_team_test_osatlas_<variant>.json` against `git show d5ff86b:results/icon_captioner/agreement_team_test_seen_<variant>.json`. Every trained variant lost 27 to 37 points on these 26 screenshots, and they are now the hardest part of the test set: 5 to 13 points below the same model's score on the other 124. The first numbers (89 to 94%) were what training on the test screenshots looks like, and any icon number that included them was inflated. The control `none_int8`, which never trained on these screenshots, is unchanged (86.4 to 86.8%).

## 8. Findings

1. **The vision tower dominates**, not the decoder: 80.9% of generate time in the profile against 9.6% for the decoder layers (section 4).
2. **A runtime change alone about halves the baseline caption stage with identical captions.** `omniparser_v2` 1962 ms, `florence2_none` 1023 ms (1.9x), and the image path alone is 1.6x in ONNX Runtime at equal threads.
3. **Pruning plus fine-tuning buys a further speedup at a measured agreement cost.** Against `none`: `light` about 1.3x faster for -17.0 points of label agreement on my split, `medium` 2.2x for -19.8, `heavy` 2.9x for -22.1. Over the baseline, `heavy` is 5.5x and `heavy_int8` 5.7x. The `light`, `medium` and `heavy` timings are from disturbed runs, so the speedups are probably a few percent too small.
4. **INT8 on Florence-2 costs almost no agreement after fine-tuning, and is not reliably faster on this CPU.** Agreement change -0.1 to -0.4 points at the three trained levels, -14.4 at `none`. Per screen the INT8 caption median is lower than FP32 at every level (12.0% at `none`, 4.0 to 6.9% at the three pruned levels, where it is inside the noise and the runs were disturbed unequally); at batch 128 it is slower at every level (section 5c). The solid benefit is size, 278.8 MB at `heavy`.
5. **The classifier is two orders of magnitude faster than the baseline** (10.4 ms against 1962 ms, 189x; 34x faster than `heavy`) at 4.3 MB. Its label agreement on my split (77.7%) is 0.2 points below `heavy`, 2.5 below `medium` and 5.3 below `light`; on the team test it is 58.9% against 59.3 for `heavy` and 70.5 for `light`. It outputs only label strings and `other`, and on the official icon task it scores 5.8% against 7.3% for the baseline (section 5d).
6. **About 78% is close to the ceiling for this teacher and label list at 64x64.** `resnet50` is 0.8 points better than `efficientnet_lite0` and the largest error group involves `other`.
7. **Web data did not measurably improve agreement on the team's clean test screenshots** (section 7b): -1.1 to +1.9 points on the 124, no consistent sign on web, even though web is now 24.9% of the training icons. The first version of this report said more varied training data was the likely fix for the generalization gap; this test did not support that.
8. **Generalization gap.** On screenshots the models never saw, every trained variant is 9 to 14 points below its number on my own split (124 clean team screenshots), and about 8 to 13 points below on the 11 dev screenshots. Domain shift is the likely cause, but adding web data did not close it. `heavy` falls to the classifier's level.
9. **The first numbers on the 26 OS-Atlas screenshots were inflated by training on them**: 89 to 94% then, 52.5 to 67.2% now that they are held out (section 7b).
10. **After the classifier, OCR limits the pipeline** (section 1): further speedup has to come from OCR.
11. **On the official icon task the pruned Florence-2 levels are not separable from the baseline, and the classifier is lower** (section 5d): baseline 7.3%, `light` 7.5%, `medium` 7.0%, `heavy` 7.4%, classifier 5.8%. The four Florence-2 based pipelines are less than half a point apart and not ordered by pruning level; the classifier is 1.2 to 1.6 points behind them. The absolute values are low for everyone because the labels are accessible names.

## 9. Limitations

- **Mostly agreement with a teacher, not gold labels.** If the teacher is wrong, a variant that copies it scores well. The team's test labels on `main` are reviewed drafts, not hand-drawn gold, and the one number scored against them (section 5d) is low for every pipeline because the label names differ from mine.
- **The test set is not blind with respect to one design decision.** I decided to add web data because the test set is 63 percent web and because the first models scored 11 to 19 points lower on it than on my own split. No test image or test caption was trained on, and pages of the 59 test sites were filtered out of the web data by host name (none occurred). But the choice of what to add was informed by the test set, so the team-test numbers are not those of a fully blind test. They did not rise after the change (section 7b), so I see no sign that the decision inflated them, but the disclosure stands.
- **Before and after are not controlled.** The retrained models differ from the first ones in training data, label list (342 labels plus `other`, now 389 plus `other`), test split and held-out data all at once. Section 7b's comparison is for the same screenshots, not for the same labels.
- **`other` rate.** About 27 percent of icons are `other`, partly by design (junk captions dropped). Agreement on `other` is easy to score and hard to interpret; the column "teacher not `other`" in 5a removes it. `icon_classifier` says `other` far more often than the teacher on screenshots unlike its training data (45.1% against 30.4% on the team test).
- **Data.** 14,792 screenshots were indexed; web is one screenshot per website and 24.9% of used icons, and there are few Windows screens. 8 screenshots failed, 7 of them because of the baseline crash described in the team notes; the crash needs a decision from Ayman.
- **Official icon task.** The labelled names are accessible names, my label list is mapped on the prediction side only, and absolute scores are 5.8 to 7.4%. Use it to compare pipelines, not as icon accuracy.
- **Boxes come from the baseline detector.** Icons were cropped by the baseline YOLO11-m and OCR merge. If the detector or OCR changes, the crops change and this should be rechecked. The merged OCR split does not change the boxes this work trained on.
- **One shared, busy laptop.** Apple M5 Pro, 18 cores, 24 GB, CPU only, torch 2.15.0, ONNX Runtime 1.32.0, Python 3.12.16. Five of the eight retrained pipelines were timed with a detector median above 290 ms and are marked disturbed (section 5b). Absolute times will differ on the team machines (M2 Pro, GPU node); ratios should carry over better. The official numbers will be re-measured with the same `fastparse-eval` command.
- **CUDA paths exist but were not run.**
- **Weights are not in git.** They are in the team weights repo under `icon_captioner/`, revision `de93e1e8` (full: de93e1e8641781294d5e7c979cf5e00421a9cd60), 50 files, 7.7 GB (see the team notes). The committed evidence is the JSON under `results/icon_captioner/`, including copies of the training outputs in `results/icon_captioner/training/`.
- **Dev set is small** (521 icons, 11 screenshots), and the fine-tune validation uses 2,000 val icons.

## 10. Integration notes for the team

The message to each teammate, and the disclaimers that go with these numbers, are in [`icon_captioner_team_notes.md`](icon_captioner_team_notes.md). In short:

- **Pipeline names:** `florence2_none`, `florence2_light`, `florence2_medium`, `florence2_heavy`, each with an `_int8` twin, plus `icon_classifier` and `icon_classifier_fp32`. The baseline stays `omniparser_v2`.
- **Captions are label strings.** `icon_classifier` returns one of the 389 labels or the literal `other`. Downstream code that expects a sentence should expect short phrases such as `close` or `more options`.
- **The shared eval's icon task** runs for all my pipelines with `--label-map data/icon_labels/label_map.json`, and `python scripts/make_tables.py compare --split test results/**/*.json` picks the runs up for the paper's comparison table. Only the prediction side is mapped, and the labelled names are accessible names, so near-synonyms count as errors for every pipeline. Request to Ayman and Regan: map the labelled names onto the label list too (a second map for the label side, or labels written with names from `data/icon_labels/labels.json`).
- **An agreement-with-reference task in the shared eval** would make the Florence-2 comparison official. Today the agreement numbers come from `experiments/icon_captioner/eval_agreement.py`.
- **CUDA:** the classifier needs `onnxruntime-gpu`; without it the pipeline raises an error instead of running on the CPU. The `_int8` Florence-2 pipelines run the FP16 PyTorch model on CUDA.

## 11. Contribution statement and paper summary

Paste-ready block for the team's paper (the paper is not in the repo).

**Contribution statement**

Alex built the whole icon captioner part: the icon dataset (public screenshots, baseline crops, Florence-2 teacher captions), the fixed label list, the INT8 icon classifier, the pruned and quantized Florence-2 levels, the agreement and error analysis scripts, the tests, the leak check against the test set, and this report.
It uses Ayman's baseline pipeline, eval harness and official baseline run; Regan's 150 labelled test screenshots; and the ScreenParse dataset that Landon's distillation also uses.
It is not yet combined with Hunter's pruned or Landon's distilled detector, or with Ayman's new OCR split.

**Paper summary**

The icon captioner replaces OmniParser's Florence-2 captioner with two cheaper options: pruned and INT8 Florence-2 levels, and a 64x64 INT8 classifier over 389 labels plus `other`, trained on 129,419 train icons captioned by the original model. On a laptop CPU the `heavy` level cuts the caption stage roughly 5.5x and the classifier 189x (10.4 ms per screen). Their label agreement with the original is 77.9 and 77.7 percent on our own split, but 59.3 and 58.9 percent on the team's 150 test screenshots. On the official icon task the baseline and the three pruned levels all score 7.0 to 7.5 percent and the classifier 5.8. Web data did not measurably help.

| Pipeline | Agreement with original, my split (%) | Agreement with original, team test (%) | Official icon task (%) | Caption ms per screen | Speedup | Captioner (MB) |
|-|-|-|-|-|-|-|
| `omniparser_v2` | 100.0 (reference) | 100.0 (reference) | 7.3 | 1962 | 1.0x | 1083.9 |
| `florence2_none` | 100.0 | 100.0 | not run | 1023 | 1.9x | 927.6 |
| `florence2_light` | 83.0 | 70.5 | 7.5 | 771† | 2.5x† | 957.0 |
| `florence2_heavy` | 77.9 | 59.3 | 7.4 | 356† | 5.5x† | 539.9 |
| `icon_classifier` | 77.7 | 58.9 | 5.8 | 10.4 | 189x | 4.3 |

Numbers from `agreement_<variant>.json`, `agreement_team_test_<variant>.json`, `official_icons/*.json` and `speed/*.json` under `results/icon_captioner/`. † marks a run whose detector stage was slower than normal. `not run` means no official icon run exists for that pipeline (`florence2_none` has captions identical to the baseline).

Caveats:

1. Agreement is with the original Florence-2, not with a human label; the official icon task is the only number scored against labels, and it is low for every pipeline.
2. Adding web data was decided after seeing how the first models did on the team test set; no test data was trained on, but the test set is not fully blind for that one decision.
3. Timings are from one shared laptop (Apple M5 Pro), partly taken while it was busy, and are not official.
