# Phase 1 (Days 1–3): setup and profiling

Owner: Ayman. Status as of 2026-11-26.

## Summary

- **On a laptop CPU (M2 Pro), OmniParser V2 takes 8.9 s per screenshot (median; 90th percentile 17.7 s).**
  That is far from interactive, and it confirms the project's premise.
- **The slowest stage on CPU is OCR, not the captioner**: OCR is 77% of the time, and its text finder alone
  (CRAFT) is 70%. It scales with screen resolution: 4.2 s at ≤1080p, 13.1 s at ~3240×2160. The icon
  captioner is 20% (about 2 s, nearly the same whether a screen has 12 icons or 103). The detector is only 3%.

- **The baseline is reproduced exactly.** Our timed re-implementation of OmniParser V2 gives element-for-element
  identical output to upstream on every screenshot checked (boxes, types, OCR text, captions), for both
  upstream configurations.
- **The detector has no text class and is YOLO11-m, not YOLO11-L** (20.1M params, 272.7 GFLOPs at its
  1280 px input). OCR text boxes come from the OCR engine, so "OCR reads only the detector's text boxes" needs
  a different plan (section 6).
- **Upstream has a CPU-only captioning bug**: icon crops are upsampled 64→768 px before Florence-2 on CPU
  only. It is 7.1× slower per icon and the captions get worse (15% agreement with the 64 px captions). The
  official baseline uses 64 px on every device.
- **PaddleOCR (upstream's gradio default) is a poor CPU baseline on Apple Silicon**: about 105 ms per text line
  even at a sensible batch size. With upstream's recognition batch of 1024, text reading takes 5–132 s per
  screen with a 10.8 GB peak, and the padding drops lines below the confidence threshold. The official
  baseline uses upstream's agent-server configuration (EasyOCR), which is also what an agent would actually run.

## 1. What is set up

| Item | State |
|---|---|
| Environment | `.venv`, Python 3.12, all pins and reasons in `requirements.txt` |
| OmniParser | `third_party/OmniParser` at `a2551142` (2026-11-24) |
| Weights | `microsoft/OmniParser-v2.0` at `f55d0750`: `icon_detect` (40.6 MB), `icon_caption` (1.08 GB) |
| Baseline | `fastparse` package, pipeline `omniparser_v2` (spec: `docs/SPEC.md`) |
| Eval script | `fastparse-eval`: speed per stage, mAP, small-element recall, OCR CER, icon accuracy, size |
| Dev data | 11 OmniParser desktop screenshots (4 simple, 4 medium, 3 busy), unlabeled |
| Test data tools | `tools/capture.py`, `tools/record_sequence.py` (need macOS permissions; see SPEC §6) |
| CPU reference | MacBook Pro M2 Pro (8P+4E cores, 16 GB), macOS 26.6 |
| GPU reference | not yet run (see "Still open") |

Install problems hit and fixed, so nobody repeats them:
Python 3.14 has no PaddlePaddle/EasyOCR wheels (use 3.12); paddlepaddle 2.6.2 segfaults on macOS 26 at the
first inference and 3.0.0 crashes intermittently in `matmul` (use 3.3.1); paddleocr 3.x breaks upstream's API
(use 2.10.0); transformers ≥ 4.50 breaks Florence-2's remote code (use 4.45.2).

## 2. Day-1 check: what the detector really is

`scripts/check_detector.py weights/icon_detect/model.pt`:

| | |
|---|---|
| Architecture | YOLO11-m (`yolo11m.yaml`, scale `m`; C3k2 + C2PSA blocks) |
| Classes | 1: `icon` (clickable region) |
| Parameters | 20.05 M |
| Input size | 1280 px (stored in the checkpoint; upstream never overrides it) |
| GFLOPs | 272.7 at 1280 px (68.2 at 640) |
| File | 40.6 MB (FP16 checkpoint) |

The `model.yaml` next to the weights on Hugging Face describes a YOLOv8 and is stale; trust the checkpoint.

How text is handled upstream: OCR finds and reads all text on screen; the detector finds clickable regions;
the merge step drops a detector box that sits inside a text box and attaches text that sits inside a detector
box to that box. So text never comes from the detector.

## 3. Baseline and equivalence check

`experiments/phase1/check_baseline_equivalence.py` runs upstream's own functions and ours on the same screenshots:

| Config | Screens | Elements per screen | Result |
|---|---|---|---|
| Agent server (`omniparser_v2`: EasyOCR, merge IoU 0.7) | excel, word, teams, google_page | 52–258 | identical (max box difference 0.0) |
| Gradio demo (`omniparser_v2_gradio`: PaddleOCR, IoU 0.1) | same | 51–204 | identical |
| Captions (upstream `get_parsed_content_icon` vs ours) | 6 icons | | identical |

The first check caught a real bug in our version: we had set the detector to 640 px, upstream runs at 1280 px
(131 vs 180 elements on excel). Fixed before any timing.

## 4. Timing breakdown (CPU)

`fastparse-eval --pipeline omniparser_v2 --device cpu --split dev --warmup 2 --repeats 3 --annotate`
on the 11 dev screenshots. M2 Pro, torch 2.15 with 8 threads, plugged in, nothing else running. Result file:
`results/phase1/omniparser_v2_cpu_20261126-135517.json` (per-screen parses in the folder next to it).
LaTeX version: `python scripts/make_tables.py stages results/phase1/omniparser_v2_cpu_*.json`.

| Stage | Median ms | Share of time | ≤1080p (n=6) | ~3240×2160 (n=5) | simple (n=4) | medium (n=4) | busy (n=3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OCR | 5,508 | 77% | 4,538 | 13,210 | 8,243 | 4,873 | 15,273 |
| · text finding (CRAFT) | 4,827 | 70% | 4,175 | 13,126 | 7,997 | 4,333 | 13,444 |
| · text reading (CRNN) | 610 | 6% | 540 | 755 | 236 | 620 | 1,414 |
| Detector (YOLO11-m, 1280 px) | 290 | 3% | 267 | 424 | 354 | 253 | 321 |
| Icon captioner (Florence-2) | 2,345 | 20% | 2,360 | 1,846 | 2,235 | 2,093 | 2,705 |
| Merge boxes | 16 | 0% | 14 | 16 | 1 | 17 | 33 |
| Pre/post-processing | 6 | 0% | 2 | 7 | 7 | 2 | 6 |
| **Total** | **8,889** | | 6,879 | 16,097 | 10,225 | 7,247 | 17,695 |

Columns are medians over screenshots; "share" is each stage's time summed over all screenshots divided by
total time summed. Drawing the set-of-marks overlay that an LLM agent would see adds a median 82 ms and is
not counted in the total. Model size: detector 40.6 MB, OCR 98.3 MB, captioner 1,083.9 MB (1.22 GB total).

What drives the time:

- **Resolution drives OCR.** CRAFT runs on the full screenshot (resized so the long side is at most 2560 px),
  so a 3240×2160 screen costs about 3× a 1080p one *regardless of content*: the Windows desktop with 16
  elements took 16.1 s. The "simple" bucket is slower than "medium" because two of its four screens are
  3240 px wide. For our own test set, record resolution and screen scale and report both groupings.
- **The captioner barely depends on icon count**: 12 icons took 2.5 s and 103 icons took 3.2 s (31–208 ms per
  icon). Nearly all of it is in `generate()`. With 64×64 crops the vision encoder is cheap, so the likely
  cost is the ~20-step token-by-token decoding loop, which is paid once per batch whatever the batch size.
  Alex can confirm by timing the encoder separately. If it holds, a one-step classifier removes most of it
  even on screens with few icons.
- **Text reading scales with the amount of text**: 84 ms on the nearly empty Windows desktop, 2.4 s on the
  text-dense Teams/VS Code screen.
- The detector is small: 0.24–0.55 s, a bit more on 3:2 screens, whose 1280 px input is taller
  (1280×864 vs 1280×736 for 16:9).

GPU timings are not in yet (see "Still open").

## 5. Upstream quirks found while profiling

**Captioner, CPU only: 64→768 px upsampling.** Upstream passes `do_resize=False` to the Florence-2 processor on
GPU but not on CPU, so on CPU each 64×64 icon crop is upsampled to 768×768. On 48 icons from 3 screens
(`experiments/phase1/compare_caption_resize.py`, batch 8):

| | 64 px (GPU path) | 768 px (CPU path) |
|---|---|---|
| ms per icon (CPU) | 230 | 1,641 (7.1×) |
| Example captions | "Sort & Filter", "Find", "Copy", "Undo", "Share" | "A filter or filter option.", "A magnifying glass or search function.", "A thumbs up or thumbs up icon.", "A simple line or symbol.", "Share button with a check mark." |

The 64 px captions are the short functional labels the model was fine-tuned to produce; the 768 px ones are
generic descriptions, often wrong. Only 15% match exactly. With upstream's batch of 128, the 768 px path also
needs over 10 GB and swaps on a 16 GB laptop: one busy screen took 352 s. So the baseline uses 64 px on every
device; `omniparser_v2_upstream_cpu` keeps the original for reference. Without this fix, Alex's captioner
speedup on CPU would be inflated by about 7× from a bug fix rather than from compression.

**PaddleOCR text reader on Apple Silicon** (`experiments/phase1/ocr_batch_sweep.py`, paddle 3.3.1):

Lines kept (confidence > 0.9) / text-reading seconds, median of 2 runs after warmup. Each batch size ran in a
fresh process (`results/phase1/ocr_sweep_{6,32,1024}.json`):

| Screen | Size | Batch 6 (PaddleOCR default) | Batch 32 | Batch 1024 (upstream) |
|---|---|---:|---:|---:|
| google_page | 3239×2159 | 21 / 2.3 s | 20 / 3.6 s | 21 / 4.8 s |
| excel | 1919×1079 | 77 / 8.1 s | 77 / 8.0 s | 68 / 45.4 s |
| word | 1919×1079 | 47 / 5.1 s | 48 / 5.3 s | 45 / 119.7 s |
| teams | 2824×1827 | 96 / 10.8 s | 95 / 25.0 s | 71 / 131.9 s |
| windows_multitab | 3237×2157 | 70 / 6.4 s | 68 / 22.1 s | 62 / 35.3 s |
| Peak memory | | 3.4 GB | 10.7 GB | 10.8 GB |

Paddle's text finder is fast (0.16–0.2 s when not under memory pressure), but its text reader is slow on ARM
CPU, about 105 ms per kept line even at batch 6. Upstream's batch of 1024 pads every line on the screen to the
widest one, which costs up to 23× more time and over 10 GB. The memory pressure also slowed the text finder in
that run to 1–1.6 s. Batch size also changes the *output*: padding lowers confidence, so fewer lines pass the
0.9 threshold (teams: 96 lines at batch 6, 71 at 1024). EasyOCR is the opposite of Paddle: its text finder
(CRAFT) is slow and its reader is fast.

**EasyOCR's built-in INT8 silently does nothing on Apple Silicon.** EasyOCR applies PyTorch dynamic INT8
quantization to its text reader on CPU by default, inside a `try/except: pass`. On ARM, PyTorch's quantized
engine defaults to `none`, so quantization fails silently and the reader runs in FP32. Setting
`torch.backends.quantized.engine = "qnnpack"` enables it. On x86 it works by default. This matters for anyone
quantizing on the reference CPU (Hunter, Landon, Alex, and the OCR work).

## 6. What this means for each part

- **Everyone, on expectations**: on CPU, end-to-end speedup is bounded by OCR. A perfect detector at 0 ms
  saves 3%, and a perfect captioner saves 20%. Skipping the text finder saves up to 70%. GPU numbers may
  rank the stages differently, so they come first in Phase 2.
- **Ayman (OCR)**: on CPU, OCR is the largest stage, and inside it EasyOCR's CRAFT text finder dominates. Since
  the detector has no text class, "read only the detector's text boxes" becomes one of: (a) run only the text
  reader on every detector box and use its confidence to decide text vs. icon (skips CRAFT entirely, but misses
  text that is not clickable, such as labels and paragraphs); (b) ask Landon to add a `text` class to the
  distilled detector, using the baseline's OCR boxes as extra labels; (c) keep a cheap text finder (Paddle's
  DB finder takes about 0.2 s vs CRAFT's 4–13 s) and pair it with EasyOCR's fast reader. The CER metric counts missed
  text as fully wrong, so (a)'s recall loss will show up honestly. INT8: the reader's LSTM/Linear layers can
  use dynamic INT8 (qnnpack); the conv layers need static quantization.
- **Hunter (prune)**: the starting model is YOLO11-m (20.1M params), not L, and it is only 0.29 s (3%) on
  CPU. Detector speedups will show up mostly in GPU numbers and in model size. It runs at 1280 px, so input
  resolution is also a lever (640 px is 4× fewer FLOPs; small-element recall is the metric to watch).
- **Landon (distill)**: the teacher is single-class. A student with an extra `text` class would help the OCR plan.
- **Alex (captioner)**: compare against the 64 px baseline. Generation is almost all of the captioner's time.
- **Regan (integration)**: `Pipeline` and the registry in `fastparse/pipeline.py` are the integration point;
  every component already reports its own stage times.

## 7. Still open in Phase 1

1. **GPU timings.** ORCD Engaging GPUs are reachable through the Compute Balancer, but jobs run a pushed git
   commit, so the project needs a (private) git repository first.
2. **Our own test set.** Tools are ready; collecting needs a person at the keyboard: about 20 apps, simple to
   busy, ~50 hand-checked gold screenshots by Day 3 (then grow to ~150 by Day 7), plus about 20 recorded
   sequences. The test split is assigned by app and frozen.
3. **Accuracy numbers** (mAP, CER, icon accuracy) need those labels; the metric code is in place and tested.
