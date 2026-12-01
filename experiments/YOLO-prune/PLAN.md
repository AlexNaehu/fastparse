# YOLO-prune: detector pruning plan (Hunter)

Status: Phases A–J done (2026-12-01), see §13. Finalist: Wanda-sp 50% + distillation, ONNX INT8 (`--pipeline yolo_prune`). Next: official M2 Pro speed run (Ayman), Phase K write-up.

## 1. Goal and scope

**Goal:** make OmniParser V2's icon detector (YOLO11-m, the `omniparser_v2` baseline's detector) faster
**on CPU** by **structured channel pruning** followed by **INT8 post-training quantization**, and measure
what each step costs in accuracy.

**Main question:** which channel-scoring method damages the detector least: weight magnitude,
structured Wanda (Wanda-sp), or FLAP? Before fine-tuning and after. Our hypothesis: activation-aware
scores (Wanda-sp, FLAP) win clearly before fine-tuning, and the gap shrinks after fine-tuning.

**In scope:** YOLO11-m at its deployed 1280 px input; 3 scoring methods + random; adaptive per-layer
allocation; 25 / 50 / 70% FLOP reduction; fine-tuning at 50%; INT8 PTQ.

**Out of scope:** other input resolutions (640/960), Taylor/gradient scores, uniform allocation,
QAT (only as a fallback, §8), GPU timing, changes to OCR or captioner.

**What we hand in:** one pruned + INT8 detector registered as a pipeline, its official CPU speed from
Ayman's M2 Pro, gold test accuracy for every final model, and the method comparison (fidelity vs latency
curves, zero-shot and fine-tuned).

## 2. Facts this plan rests on

- Baseline detector: YOLO11-m, 20.1M params, one class (`icon`), 1280 px input, 272.7 GFLOPs,
  ~290 ms on the M2 Pro CPU (3% of the full parse; OCR is 77%). See `docs/phase1_report.md`.
- It was trained on ~67k **web page** screenshots with DOM-derived boxes (OmniParser V1 paper);
  no desktop data is documented. It still works on desktop screens, probably less well.
- Test set: 150 hand-reviewed screenshots (Regan, 2026-11-29): 94 web pages from 59 sites,
  26 OS-Atlas Ubuntu LibreOffice, 17 Aria-UI Ubuntu (Firefox, LibreOffice, desktop), 13 GUI-360
  Windows Word. All in the `test` split; there is no val split.
- Official CPU numbers come only from Ayman's M2 Pro (SPEC §5). We develop and compare on an
  Apple M5 Pro (48 GB). Accuracy is hardware-independent, so gold accuracy can be computed on the M5.
- Ultralytics is pinned at 8.3.70 (`requirements.txt`).

## 3. Decisions and why

| Decision | Choice | Why |
|---|---|---|
| Pruning type | Structured (whole channels) | Unstructured zeros give no speedup with dense CPU kernels; channel pruning yields a smaller dense model. |
| Model | Real YOLO11-m baseline | Clean A/B against `omniparser_v2`. |
| Input size | 1280 only | Same input as the baseline, so fidelity measures pruning damage alone. |
| Dependency handling | Torch-Pruning (DepGraph) for all methods | Finds coupled channels (residual adds, concats, C3k2 splits) and does the surgery; we only swap the score. |
| Scores | Magnitude (baseline), Wanda-sp, FLAP (with bias compensation), random (sanity floor) | Spans weights-only → activation size → activation variance + compensation. |
| Allocation | Adaptive only (FLAP-style), with a per-layer floor | Per-layer ratios fall out of a global ranking; FLAP's ablation shows allocation matters a lot. Floor stops a layer being stripped to a bottleneck. |
| Targets | 25 / 50 / 70% fewer FLOPs | ≈ 13 / 29 / 45% of channels per layer if uniform; reported as measured FLOPs. |
| Fine-tuning | 3 methods at 50%, on ~4k images | Tests "gap shrinks after fine-tuning" at one point; more points multiply compute. |
| Fine-tuning target | Match the unpruned model (distillation or pseudo-labels; §7) | Recovery = behave like the baseline again; no human labels needed. |
| Quantization | INT8 static PTQ, last, via ONNX Runtime | Scales fit the final weights; no training; ONNX Runtime has ARM64 INT8 kernels. |
| Selection metric | Fidelity on our own held-out images | Gold test set is used once, at the end, for pre-committed models. |

## 4. Data

### 4.1 Sources

| Source | What | Use |
|---|---|---|
| ScreenParse (`docling-project/screenparse`, CC-BY-4.0) | 1.45M desktop-browser web pages; has `url`, `num_elements`, boxes, 55-class labels, `interactable` | Web half |
| OS-Atlas desktop (`OS-Copilot/OS-Atlas-data`, Apache-2.0) | Windows (~10,775 distinct full screenshots; the archive stores most files several times) and macOS (2,120) | Desktop half |

Neither dataset's own labels are used for training (they define "element" differently from OmniParser).
They are used for filtering and for the threshold study (§6).

### 4.2 Filters (in order)

**ScreenParse**
1. Pre-screen on ScreenParse's `num_elements` (metadata only, no image download) to collect a candidate
   pool skewed toward dense pages; keep landscape desktop viewports.
2. Drop the 59 test-set sites by domain (`url` vs the test manifest's `url`).
3. Run the baseline on candidates; drop pages with < 5 baseline boxes (404s, blank pages).
4. Bucket by **baseline box count** (SPEC: simple < 60 ≤ medium < 150 ≤ busy) and sample so busy pages are
   a meaningful share (~1/3 of the web half).

**OS-Atlas (Windows + macOS; no Linux)**
1. Exact duplicates: keep one copy per CRC.
2. Near-duplicates: perceptual hash; drop images nearly identical to one already kept.
3. Spread across time: minimum gap between chosen screenshots (exact gap set after seeing the counts).
4. Test apps: drop screenshots whose accessibility text mentions LibreOffice, Firefox, Word,
   PowerPoint or Excel (over-dropping is harmless).

No Linux at all: the 26 OS-Atlas test images are Linux, their time-neighbors are near-duplicates, and every
Linux screenshot shares the Ubuntu desktop UI, which is itself a test "app".

### 4.3 Splits (sizes are targets)

| Set | Size | Used for |
|---|---|---|
| Train pool | ~2k web + ~2k desktop | Fine-tuning; calibration subsets drawn from it. Top up only if the over-fitting check in §8.1 fires |
| Calibration (pruning scores) | ~256 from the train pool | Activation statistics for Wanda-sp / FLAP |
| Calibration (PTQ) | ~256–512 from the train pool | INT8 activation ranges |
| Held-out (fidelity) | ~500 (250 web, stratified by bucket; 250 desktop) | Every selection decision |
| Gold test | 150 (Regan) | Final reporting only |

Image id lists and the pinned dataset revisions are committed (`experiments/YOLO-prune/data/`), so
`build_data.py` rebuilds the exact same set. Images (~3 GB) live locally in `data/screens/yolo_prune/`
(already gitignored) and are not uploaded anywhere.

### 4.4 Leakage rules
- Never train, calibrate or select on the gold test set or the `dev` split.
- Held-out images are never used for calibration or fine-tuning.
- Disclose in the write-up: OS-Atlas records no app identity, so test apps were removed by keyword;
  Windows shell UI is shared with the 13 Word test screens; fine-tuning targets are the baseline's own
  outputs, so any leak can only make the pruned model look closer to the baseline.

## 5. Evaluation

### 5.1 Fidelity (selection metric)
Answer key = the **unpruned** model's boxes at the deployed settings (1280 px, conf ≥ 0.05, NMS IoU 0.1)
on the held-out images. Score a model against it with the repo's `fastparse.eval.metrics.detector_metrics`
(predictions at conf 0.001 for mAP; deployed threshold for recall/precision):
- mAP@0.5, mAP@0.5:0.95 (box tightness matters for the merge step's 80%-inside rule)
- recall, precision, **small-element recall** (< 32×32 logical px; scale per source in §12)

Sanity check: the unpruned model scored against its own key gives AP ≈ 1.0.
Limitation: fidelity measures change from the baseline, not correctness; it caps at 1.0.

### 5.2 Latency
- **Comparison timing (M5, our scripts):** detector stage only, through the same `YoloDetector.detect` +
  `StageTimer` path; 2 warm-up runs, 3 timed runs per image, per-image median, median and p90 over ~50
  held-out images; fixed torch thread count; plugged in, nothing else running.
- **Official timing (Ayman's M2 Pro):** `fastparse-eval --tasks speed,detector --split test` for one finalist.
- Also report params, measured GFLOPs at 1280, file size.

### 5.3 Gold test accuracy
Detector metrics in `fastparse-eval` come only from the detector's own outputs, so our eval script can compute
identical numbers with `detector_metrics` in minutes. Run once for the pre-committed final set:
baseline FP32, baseline INT8, 3 pruned FP32, 3 pruned INT8.

## 6. Threshold study (decides the fine-tuning target)

On ~300 train-pool images (half web, half desktop), run the baseline at conf 0.001 and report, separately
for web and desktop:
1. Boxes per image in confidence bands 0.05–0.10, 0.10–0.25, 0.25–0.50, > 0.50.
2. Overlays colored by band on ~30 images, to judge by eye whether low bands are real small elements or junk.
3. Plausibility per band: fraction of the band's boxes matching a dataset box (DOM / accessibility) at IoU ≥ 0.5.

**Decision:** if low bands are mostly real elements → output distillation (keeps low scores as low
scores). If they are mostly junk → hard pseudo-labels at the threshold where plausibility drops.
Fidelity is always measured at the deployed 0.05.

## 7. Pruning method

### 7.1 Mechanics (all methods)
- Torch-Pruning dependency graph over YOLO11-m (FP32).
- Replace each C3k2 block's `.chunk(2)` split with two convs (weights copied), as Torch-Pruning's YOLOv8
  example does for C2f, so the tracer can follow it. Check outputs are identical after the swap.
- Protected (never pruned): Detect head output convs (box/DFL and class), C2PSA attention block.
- `round_to=8` channel counts; per-layer floor: keep ≥ 25% of channels and ≥ 8.
- Sanity check: pruning ratio 0 → outputs identical to the baseline.
- Save the whole module (`torch.save(model)`) so `YoloDetector` loads it; check it does.

### 7.2 Scores (channel j, read by consumer layers C)
- **Magnitude:** Torch-Pruning's group L2-norm importance (weights + BN params of the whole group).
- **Wanda-sp** (FLAP paper Eq. 7): `S_j = Σ_c Σ_i |W_c[i, j]| · ‖X_j‖₂`, X_j = post-SiLU activation of
  channel j over all calibration images and positions.
- **FLAP** (FLAP paper Eq. 5): `S_j = Σ_c Var(X_j) · ‖W_c[:, j]‖₂²`. Before coding, check the released code
  (github.com/CASIA-IVA-Lab/FLAP): the paper's Algorithm 1 writes an unsquared variant.
- **Random:** random scores (with adaptive allocation this is effectively uniform random pruning).
- Activation statistics: one forward pass with hooks over the ~256 calibration images, streaming mean and
  variance (Welford).

### 7.3 Adaptive allocation
Z-score each layer's scores (subtract layer mean, divide by layer std), rank all prunable groups together,
remove the lowest until the FLOP target is met, subject to the per-layer floor.

### 7.4 FLAP bias compensation
For each removed channel j, add `W_c[:, j] · mean(X_j)` (summed over the kernel) to each consumer's output.
YOLO convs have no bias (BatchNorm follows), so fold it into the consumer's BN by shifting `running_mean`.
Known approximation: wrong by a 1-pixel border (zero padding). Residual groups are the hard case: do
non-residual groups first; extend to residual groups only if it is worth it.
Unit test: removing one channel with compensation gives lower output error than without.

### 7.5 Zero-shot sweep
3 scores × {25, 50, 70}% + random × 3 = **12 models**. For each: measured GFLOPs, params, fidelity,
M5 detector latency.

## 8. Fine-tuning and quantization

### 8.1 Fine-tuning (3 models: magnitude, Wanda-sp, FLAP at 50%)
- Own training loop (avoids Ultralytics' trainer rebuilding the unpruned architecture).
- Distillation option: teacher (unpruned) and student see the same augmented image; the head layout is
  identical, so match outputs anchor by anchor: class score vs teacher's score (BCE with soft targets), box
  DFL distribution vs teacher's (KL, weighted by teacher confidence).
- Pseudo-label option: baseline boxes at the threshold chosen in §6 with Ultralytics' detection loss.
- Starting settings (tune only on fidelity): AdamW, lr ~1e-4 with cosine decay, ~10 epochs (stop early when
  held-out fidelity plateaus), rectangular 1280×800 batches; same budget for all three methods.
- Augmentation (only what occurs at deployment): scale jitter (shrink 50–100% before fitting to 1280), random
  window-sized crops (keep ≥ ~60% of the image), mild brightness/contrast/hue. **No flips, no mosaic, no
  rotation**: mirrored text and layouts never occur at deployment, and the teacher is least reliable on them.
- Checks: param count after training equals the pruned count; fidelity rises over training.
- Over-fitting check: fidelity on a 200-image slice of the train pool vs on the held-out set. If the
  train slice keeps improving while held-out stalls or drops, add ~2k more images (same filters) and rerun.

### 8.2 INT8 post-training quantization (4 models)
Unpruned baseline + the 3 fine-tuned 50% models.
1. Export to ONNX with **dynamic input shapes** (so a 16:9 screen runs at 1280×736 like the PyTorch
   baseline, not padded to 1280×1280); check outputs match PyTorch.
2. `onnxruntime.quantization.quantize_static`, QDQ format, per-channel INT8 weights, activations
   calibrated on the PTQ calibration set; exclude the Detect head's final output convs.
3. Confirm INT8 kernels actually run (integer conv ops in the optimized graph) and time FP32-ONNX vs
   INT8-ONNX. If INT8 is not faster on ARM, report that.
4. Load through `YoloDetector` if Ultralytics handles the dynamic ONNX at rectangular shapes; otherwise a
   small `Detector` component in `fastparse/components/onnx_yolo.py` (SPEC §4 allows this).

**Fallback rule (fixed in advance):** if PTQ drops fidelity mAP@0.5 by more than ~2 points vs the same
model in FP32, run a short QAT fine-tune for that model. Otherwise stop.

## 9. Phases, gates and time

Hands-on = focused working days. Compute = unattended.

| Phase | Work | Gate (must hold before moving on) | Hands-on | Compute |
|---|---|---|---|---|
| A. Setup | env; baseline + teacher weights; install Torch-Pruning, onnxruntime; time a short MPS training run; baseline detector timing on M5 | training throughput measured → re-estimate H | 0.5 | < 1 h |
| B. Data | download candidates; filters §4.2; baseline on candidates; sample; held-out split; id lists | pool sizes and bucket mix OK | 1.5 | 2–3 h |
| C. Threshold study | §6 | distillation vs pseudo-labels decided | 0.5 | < 30 min |
| D. Eval harness | fidelity + timing functions | baseline vs itself AP ≈ 1.0 | 0.5 | min |
| E. Pruning pipeline | DepGraph on YOLO11, C3k2 fix, protections, floor, adaptive allocation, save/load; **magnitude end to end** | 0% prune = identical outputs; 50% magnitude model runs inside the `fastparse` pipeline | 1–3 | min |
| F. Scores | Wanda-sp, FLAP + compensation | compensation unit test passes | 1.5–2 | min |
| G. Zero-shot sweep | 12 models | random clearly worst | 0.5 | ~1 h |
| H. Fine-tuning | loop + 3 runs | params unchanged; fidelity improves | 1 | ~2 h per model, ~6 h total (§13) |
| I. PTQ | §8.2 for 4 models | INT8 runs and is timed; fallback rule applied | 1–1.5 | ~1 h |
| J. Final eval | gold accuracy for 8 models; pick finalist by fidelity + M5 latency (before looking at gold); register pipelines; HF upload; PR; send to Ayman | finalist chosen before gold results | 0.5–1 | ~1 h (+1–1.5 h on Ayman's machine) |
| K. Write-up | figures, tables, disclosures | | 0.5–1 | |
| **Total** | | | **~9–12 days** | **~10–12 h; one overnight run covers fine-tuning** |

The estimate is up from ~7–9 days earlier because the data pipeline (filtering, dedupe, bucket sampling)
and the threshold study were added. Biggest uncertainty: Phase E (Torch-Pruning on YOLO11 with
Ultralytics 8.3.70) and fine-tuning throughput on MPS.

## 10. Files

```
experiments/YOLO-prune/
  PLAN.md                  this file
  README.md                how to reproduce (written at the end)
  common.py                shared code: data, fidelity, timing, scores, allocation, compensation,
                           training loop, export/quantization
  build_data.py            §4   download, filter, dedupe, sample, write id lists
  threshold_study.py       §6
  prune.py                 §7   --method {magnitude,wanda_sp,flap,random} --flops-cut {0.25,0.5,0.7}
  finetune.py              §8.1 long runs: run in the background, log to file, checkpoint
  quantize.py              §8.2
  evaluate.py              §5   fidelity, M5 timing, gold detector metrics -> results/yolo_prune/*.json
  make_figures.py          plots and tables from the result JSONs
  data/                    train / calib / heldout id lists (no images)
fastparse/pipeline.py      @register("prune50_<method>"), ("prune50_<method>_int8")
fastparse/components/onnx_yolo.py   only if needed (§8.2 step 4)
```
Weights: team Hugging Face repo under `prune/<name>/`, then bump `TEAM_WEIGHTS_REV`.

## 11. Risks

| Risk | Mitigation |
|---|---|
| Torch-Pruning can't trace YOLO11 (C3k2 split, C2PSA) | C3k2 two-conv swap; ignore C2PSA; build on the YOLOv8 example; magnitude end-to-end first |
| Ultralytics trainer rebuilds the unpruned model | Own training loop; check param count |
| MPS training slow or buggy | Measure in Phase A; fallback: fewer images/epochs, or Colab GPU for fine-tuning only |
| ONNX dynamic shapes not handled by Ultralytics | Small ONNX `Detector` component |
| INT8 not faster on ARM CPU | Measure early in Phase I; report honestly |
| Pruned models more sensitive to INT8 | Fallback rule (§8.2) |
| Test leakage via OS-Atlas / ScreenParse | §4.2 filters + disclosure |
| M5 vs M2 latency differ | M5 only for comparisons between our models; official speed on the M2 |

## 12. Open items

Resolved: Ayman will do the official speed run. Windows neighbor pairs checked (Hunter): remove
duplicates and spread samples across time. Display scale measured 2026-11-29 from accessibility boxes of
fixed-size UI (Windows Start/caption buttons, GNOME header buttons, macOS text lines): OS-Atlas Windows = 1
(2560×1440 and 2560×1600), OS-Atlas macOS = 2 (2880×1800), OS-Atlas Linux = 1, ScreenParse = 1 (CSS-size
viewports). Small-element cutoff is therefore 32 px everywhere except macOS (64 px).


1. Tell the team: there is no val split; `tools/capture.py` splits by the typed app name, so names must be
   standardized ("Word" → test, "Microsoft Word" → train).

## 13. Results so far

### Phase A (2026-11-29, Apple M5 Pro, 48 GB)
- Environment: `.venv` (Python 3.12) from the repo's requirements, plus `experiments/YOLO-prune/requirements.txt`
  (torch-pruning 1.6.1, onnx, onnxruntime 1.32.0, imagehash, pyarrow 18.1.0; pyarrow 19+ needs NumPy 2 and the
  repo pins 1.26.4). OmniParser repo and V2 weights fetched; `check_detector.py` matches Phase 1
  (YOLO11-m, 20.05M params, 272.7 GFLOPs at 1280, 40.6 MB).
- **Baseline detector on the M5 CPU** (`bench.py cpu`, dev split, 2 warm-up + 3 timed runs per image):
  **232 ms median, 265 ms p90** (inference 227 ms). The M2 Pro measured 290 ms in Phase 1. This is the
  reference for every M5 comparison. `results/yolo_prune/phaseA_cpu_baseline_m5.json`
- **Training speed on MPS** (`bench.py train`; one distillation step = unpruned student forward+backward
  + teacher forward, FP32): 2.9 img/s at 1280×1280, **4.5 img/s at 1280×800**, flat across batch 4 and 8;
  memory 15 GB (batch 4) to 22 GB (batch 8) at 1280×800. `results/yolo_prune/phaseA_train_speed_m5.json`
- **Consequences:**
  - Train on rectangular 1280×800 batches (screens are 16:9 / 16:10, and inference also runs rectangular):
    1.55× faster than square.
  - A 50%-FLOPs student should reach roughly 6–7 img/s (student cost halves, teacher cost stays), so one
    epoch over ~4k images takes ~10–12 min, and ~10 epochs about 2 h per model. Fine-tuning compute drops
    from the earlier 12–32 h guess to ~6 h for all three models.
  - Batch 8 fits comfortably.
- Repo tests: metric tests pass. Regan's web-labeling tests need `playwright install chromium`
  (unrelated to this work).

### Phase B (2026-11-29): data built (`build_data.py`; id lists in `data/`, images in `data/screens/yolo_prune/`)
- **ScreenParse is sparse.** Metadata of 145k pages (every 10th parquet file): own element count median 16,
  only 0.4% ≥ 60; none on the test sites. 3,693 candidates downloaded (100 row groups, enriched for dense pages).
  Baseline count median **20**, 3,679 simple / 13 medium / 1 busy; even pages with 80+ own elements give ~51
  baseline boxes. ScreenParse is mostly small-business landing pages; the test web pages are popular functional
  sites (median 60). **Decision (Hunter): accept a simple-heavy web half; density comes from desktop.**
- **OS-Atlas archives repeat files:** Windows 81,498 entries → 10,775 distinct; macOS → **348** distinct.
  Windows: test-app keyword filter → 9,249; 30 s minimum gap → 3,761; near-duplicates (perceptual hash,
  Hamming ≤ 4) → **2,021**. macOS: 345 → **238**. 2 source PNGs are truncated in the archives (dropped).
  Hash distance 6 was checked by eye and merged clearly different screens (an Excel sheet with a GitLab page),
  so the limit is 4.
- **Desktop is dense:** Windows median 125 baseline boxes (134 simple / 1,298 medium / 589 busy); macOS
  median 61 (117 / 93 / 28).
- **Split** by group so related screenshots never straddle train and held-out (ScreenParse by site, OS-Atlas by
  collection hour); desktop held-out split by OS in proportion; pages with < 5 baseline boxes dropped (128).

  | List | Images | Sources (web / Windows / macOS) | Buckets (simple / medium / busy) |
  |---|---:|---|---|
  | train | 3,912 | 2,000 / 1,751 / 161 | 2,195 / 1,197 / **520** |
  | heldout | 594 | 250 / 267 / 77 | 295 / 201 / 98 |
  | calib_prune | 256 | 128 / 117 / 11 | 141 / 84 / 31 |
  | calib_ptq | 512 | 256 / 235 / 21 | 276 / 166 / 70 |
  | train_slice | 200 | 100 / 92 / 8 | 112 / 64 / 24 |

  Calibration lists and the over-fitting slice are drawn from train. Pinned revisions and filter settings:
  `data/sources.json`. Baseline boxes at conf ≥ 0.001 for every candidate are cached in
  `data/screens/yolo_prune/_cache/baseline/` (used by the threshold study and the fidelity key).

### Phase C (2026-11-29): threshold study (`threshold_study.py`, 150 web + 150 desktop train images)
Baseline boxes per image by confidence band, and share matching an element from the dataset's own labels:

| Band | Web boxes/img | Web IoU ≥ 0.5 match | Web small share | Desktop boxes/img | Desktop small share |
|---|---:|---:|---:|---:|---:|
| < 0.05 (not deployed) | 24.6 | 0.11 | 0.25 | 92.8 | 0.55 |
| 0.05–0.10 | 1.9 | 0.30 | 0.17 | 8.5 | 0.44 |
| 0.10–0.25 | 3.2 | 0.38 | 0.11 | 14.0 | 0.41 |
| 0.25–0.50 | 5.4 | 0.46 | 0.14 | 22.0 | 0.45 |
| ≥ 0.50 | 11.7 | 0.54 | 0.06 | 73.0 | 0.32 |

- Plausibility falls gradually with confidence; the sharp drop is **below** 0.05 (0.30 → 0.11 on web). Desktop
  match rates (0.12–0.18 in every band) are uninformative: OS-Atlas accessibility boxes are sparse and do not line
  up with what the detector boxes.
- Boxes at 0.05–0.25 are 23% (web) and 19% (desktop) of the deployed output, and on desktop they are more
  often small (41–44% vs 32%). A 0.25 training threshold would teach the student to drop them.
- Overlays (`~/Documents/tinyml/dataset_previews/threshold_overlays/`): low bands are a mix of real small or
  inline clickables (links inside paragraphs, colour swatches, sidebar items) and large container boxes
  (paragraph blocks, canvases, slide placeholders).
- **Decision: output distillation** (match the teacher's scores, §8.1). No hard training threshold. Fidelity stays
  at the deployed 0.05.
- Found while viewing overlays: a PowerPoint screen passed the keyword filter (OS-Atlas accessibility text covers
  only some elements). Added a second filter that OCRs each desktop screenshot's title-bar strip
  (`build_data.py ocr-apps`); flagged images are excluded and the split rebuilt.
- Title-bar OCR flagged **372 of 2,259** desktop candidates (all Windows; 325 by "AutoSave", 31 "PowerPoint",
  9 "Word", 7 "Excel"), almost all PowerPoint. Split rebuilt without them (supersedes the Phase B table):

  | List | Images | Sources (web / Windows / macOS) | Buckets (simple / medium / busy) |
  |---|---:|---|---|
  | train | 3,573 | 2,000 / 1,416 / 157 | 2,167 / 944 / **462** |
  | heldout | 561 | 250 / 230 / 81 | 298 / 143 / 120 |
  | calib_prune | 256 | 128 / 120 / 8 | 145 / 82 / 29 |
  | calib_ptq | 512 | 256 / 224 / 32 | 293 / 147 / 72 |
  | train_slice | 200 | 100 / 94 / 6 | 111 / 60 / 29 |
- **Decision (Hunter): keep PowerPoint and Excel, drop Word** (the only Office test app); disclosed in the write-up.
  Title-bar rule: drop "Word", LibreOffice, Firefox, and "AutoSave" with no app name (could be Word); keep titles
  naming PowerPoint or Excel. 188 of 2,259 flagged (50 Word, 138 ambiguous). Current split (supersedes the above):
  train 3,763 (2,000 web / 1,602 Windows / 161 macOS; 2,180 simple / 1,070 medium / 513 busy);
  held-out 555 (250 / 228 / 77; 301 / 173 / 81). Note: the accessibility-text filter applied before download still
  excluded PowerPoint/Excel screens (part of the 1,526 dropped then); re-running selection would bring those back.

### Phase D (2026-11-29): evaluation harness (`evaluate.py`, helpers in `common.py`)
- `evaluate.py fidelity|timing|gold|sanity`. Fidelity scores a detector against the baseline's deployed boxes
  (cached answer key) on the 555 held-out images with the repo's `detector_metrics`, overall and per domain.
  Timing: CPU, fixed 50-image held-out set (25 web, 25 desktop), fastparse-eval protocol. Gold: the repo's detector
  metrics on Regan's test split (two detect calls, exactly as fastparse-eval).
- **Bug found in the team's metrics (`fastparse/eval/metrics.py`):** pycocotools' `stats[0]` (reported as
  mAP@0.5:0.95) always uses maxDets=100 regardless of `params.maxDets`, so mAP@0.5:0.95 is understated on screens
  with > 100 elements (baseline vs itself: 0.73 on desktop instead of 1.0). mAP@0.5, AP_small and AR_small do use
  1000. Our harness reports `mAP@0.5:0.95_1000` (from `ev.eval["precision"]` at maxDets 1000) next to the repo value.
- Zero-area boxes (a few per busy screen) are dropped from key and predictions, as the pipeline's merge does.
- **Sanity checks pass:** cached key vs itself, fresh MPS rerun, and a CPU run all score 1.0000 on every metric
  (corrected mAP), so MPS vs CPU numerical differences are negligible and fidelity can run on MPS (~2 min / model).
- Baseline timing on the 50-image set: **220 ms median, 244 ms p90** (CPU, M5 Pro).
- Metrics fix pushed as branch `fix/map-maxdets` (commit 8d1d7c6; PR not yet opened).
- **Baseline on the gold test set** (`evaluate.py gold`, CPU, 150 images; a fixed reference, not a selection step):

  | Split | Images | GT boxes | mAP@0.5 | mAP@0.5:0.95 (corrected / repo) | recall | precision | small recall |
  |---|---:|---:|---:|---|---:|---:|---:|
  | all | 150 | 8,759 | 0.515 | **0.265** / 0.242 | 0.641 | 0.566 | 0.449 |
  | web | 94 | 3,351 | 0.553 | 0.337 / 0.334 | 0.676 | 0.588 | 0.431 |
  | desktop | 56 | 5,408 | 0.493 | 0.217 / 0.183 | 0.620 | 0.553 | 0.457 |

### Phase E (2026-11-29): pruning pipeline (`prune.py`, `fastparse/components/pruned_yolo.py`)
- C3k2 `.chunk(2)` rewritten as two convs (`SplitFreeC2f`, in the fastparse package so pruned checkpoints load
  anywhere): outputs identical (max difference 0.0).
- Dependency graph: 435 nodes, 121 convs (14 protected), **85 prunable channel groups**. Passing the protected
  layers to `build_dependency` was wrong (C2PSA treated as a pass-through, unrelated channels coupled; group
  listing hung); protection is applied only when choosing groups. Listing groups rooted inside C2PSA still hangs
  in Torch-Pruning 1.6.1 (never needed).
- Checks pass: 0% prune identical; hand-pruned group runs with unchanged head outputs; magnitude / random to 50%
  FLOPs = 135.5 / 137.2 GFLOPs (baseline 272.7), 10.5M / 10.8M params (20.05M); saved checkpoints reload through
  `YoloDetector` with imgsz 1280. CPU detector time at 50%: **149 ms vs 220 ms** (−32%).
- **Exact surgery test:** pruning a set of channels equals zeroing them (BN weight = bias = 0), max difference
  0.0 (2.9e-6 at 1,448 channels) for Torch-Pruning's pruner, so the removals are correct. (Pre-computing groups and
  pruning them afterwards does give wrong results; the pruner computes each group just in time.)
- **Zero-shot collapse, root cause:** with no further step, removing even 2–5% of channels drives every class
  score to ~0, for magnitude and random alike. Removed channels still output non-zero values (BN shift through
  SiLU), so all later BatchNorms see inputs with a different mean and spread than their stored statistics; the
  error compounds. **BatchNorm recalibration** (re-estimate running mean/var on 256 calib_prune images; no weight
  changes; EagleEye's "adaptive BN") rescues it: random 25% class max 0.000 → 0.857, magnitude 25% 0.000 → 0.702.
  Baseline unchanged by recalibration (0.892 → 0.896). Now part of `prune.py run` (raw copy saved as `*_raw`).
- **Allocation is near-uniform:** per-group z-scores make every group's score distribution alike, so each layer
  keeps 63–75% of its channels at 50% FLOPs for both magnitude and random.
- **Zero-shot fidelity at 50% FLOPs (with BN recalibration) is near the floor:**

  | Model | mAP@0.5 | mAP@0.5:0.95 | recall | precision | small recall |
  |---|---:|---:|---:|---:|---:|
  | magnitude 50% | 0.047 | 0.013 | 0.048 | 0.395 | 0.001 |
  | random 50% | 0.079 | 0.024 | 0.106 | 0.290 | 0.020 |

  Magnitude is below random overall (as expected when BatchNorm follows every conv, conv weight size says little),
  but both are close to zero: 50% is too aggressive for a zero-shot comparison to separate methods.
- Decisions (Hunter): BN recalibration for every pruned model; zero-shot targets **10 / 25 / 50%** fewer FLOPs
  (70% dropped); fine-tuning at 50%. Verbatim write-up of the collapse in `FINDINGS.md`.

### Phase F (2026-11-29): Wanda-sp and FLAP scores, FLAP compensation (`prune.py check-scores`)
- Activation statistics: forward pre-hooks on all 121 convs record each input channel's mean, RMS and variance
  over all pixels of the 256 calib_prune images (cached in `_cache/act_stats.pt`).
- Scores (consumer side, summed over every conv in the group that reads the channel, then z-scored per group):
  Wanda-sp `RMS(X_j) · Σ|W[:, j]|` (FLAP Eq. 7); FLAP `Var(X_j) · ||W[:, j]||²` (FLAP Eq. 5). Both score 85/85 groups.
- FLAP bias compensation: just before each group is pruned, every conv reading a removed channel gets
  `Σ W[o, j] · mean(X_j)` folded into its BatchNorm (`running_mean -= b`) or, for head output convs, its bias.
- **Compensation is exact:** the unpruned model with each consumer's removed input channels replaced by their mean
  matches pruned + compensated to 0.016 mean |difference| (0.010 away from image borders, where zero padding
  differs), vs 0.42 without compensation (FLAP, 2% ratio; 0.021 vs 0.59 at 5%).
- **FLAP's score alone largely avoids the collapse:** at a 5% channel ratio with no recalibration, FLAP keeps a top
  class probability of 0.534 (magnitude 0.006, random 0.010). Compensation on top reduces output error only a little
  (0.957 → 0.906 at 5%), because the removed channels still carry variance and later BatchNorm statistics still
  shift; recalibration addresses both.
- Note: full recalibration resets BatchNorm statistics, which overwrites compensation everywhere except the head's
  output convs (plain bias).

### Phase G (2026-11-29): zero-shot sweep (`sweep.py`; all BN-recalibrated; fidelity on 555 held-out, CPU on 50)

| Model | GFLOPs | Fidelity mAP@0.5 | Recall | CPU ms (median) |
|---|---:|---:|---:|---:|
| baseline | 272.7 | 1.000 | 1.000 | 220 |
| flap 10% (+comp) | 243.7 | **0.757** | 0.806 | 221.6 |
| wanda_sp 10% | 246.1 | 0.720 | 0.774 | 215.3 |
| random 10% | 246.1 | 0.674 | 0.701 | 223.3 |
| magnitude 10% | 243.5 | 0.629 | 0.657 | 215.5 |
| flap 25% (+comp) | 202.3 | **0.618** | 0.701 | 219.4 |
| wanda_sp 25% | 204.0 | 0.566 | 0.659 | 204.8 |
| random 25% | 202.9 | 0.445 | 0.509 | 196.7 |
| magnitude 25% | 202.4 | 0.263 | 0.329 | 194.8 |
| flap 50% (+comp) | 135.2 | **0.284** | 0.394 | 147.4 |
| wanda_sp 50% | 137.0 | 0.282 | 0.425 | 151.1 |
| random 50% | 137.2 | 0.079 | 0.106 | 151.6 |
| magnitude 50% | 135.5 | 0.047 | 0.048 | 148.2 |

- Ranking at every target: FLAP ≥ Wanda-sp > random > magnitude (magnitude below random, as predicted with
  BatchNorm after every conv). FLAP and Wanda-sp tie at 50%.
- CPU time barely moves at 10% (215–223 ms, within run-to-run noise); 25% gives 195–219 ms; 50% gives 147–152 ms
  (−32%). CPU time at equal FLOPs differs by method because allocations differ.
- Step-down rule (Hunter): fine-tune at 50% unless FLAP 50% < 0.20 mAP@0.5. FLAP 50% = 0.284, so 50% stands.
- FLAP 50% ablation (curiosity): none 0.013; recalibration only **0.210**; compensation + recalibration **0.284**
  (main model). The "compensation only" arm crashed in the summary print (no boxes at all, so no mAP key; fixed) and
  is still to be rerun. The 0.21 vs 0.28 gap is larger than the derivation predicts (only the head's output-conv
  biases keep compensation): to investigate.

### Phase H (2026-11-29 to 11-30): fine-tuning, `run_finetunes.sh 50`
- `finetune.py` sanity: student = teacher gives loss exactly 0 (class and box terms). Smoke test: 1.7–2.0 s/step at
  batch 8 (GPU-bound; 8 loader workers), ~2.4 h per model with per-epoch evaluation.
- Order: flap_50_comp, wanda_sp_50, magnitude_50; 10 epochs each (4,700 steps); EMA checkpoints per epoch in
  `weights/yolo_prune/<name>_ft/epochNN/`; logs `results/yolo_prune/finetune_<name>_ft.{log,jsonl}`; chain log
  `results/yolo_prune/finetune_chain.log`. Run under `caffeinate`.
- Overnight run (from 23:23) killed by macOS after 3-4 epochs per model; then a ~45 MB/step host-memory leak was
  traced to BatchNorm momentum left at None by `recalibrate_bn` (also a training bug: cumulative BN statistics).
  Fixed; all three restarted from scratch 2026-11-30 11:55 (see FINDINGS.md). Partial runs archived in
  `results/yolo_prune/_killed_run1/`, `_bnbug_run2/`. Resume support added (`--resume`, full state per epoch).
- Final run: 1.25-1.3 s/step, ~2 h per model (FLAP 11:55-13:56, Wanda-sp -16:06, magnitude -18:07), memory flat.

Fidelity on held-out[::2] (278 images) vs the baseline's deployed boxes, EMA weights after epoch 10:

| Model (50% fewer FLOPs) | zero-shot mAP@0.5 | ft mAP@0.5 | ft mAP@0.5:0.95 | recall | precision | web | desktop |
|---|---|---|---|---|---|---|---|
| flap_50_comp_ft | 0.284 | 0.891 | 0.635 | 0.883 | 0.875 | 0.881 | 0.887 |
| wanda_sp_50_ft | 0.282 | **0.893** | **0.647** | **0.886** | 0.873 | 0.882 | **0.895** |
| magnitude_50_ft | 0.047 | 0.867 | 0.590 | 0.869 | 0.852 | 0.864 | 0.868 |

- All three plateau by epoch 9-10 (epoch 9 vs 10 within 0.001); train-slice stays ~0.013-0.02 above held-out
  (no over-fitting). Epoch 10 is the checkpoint carried forward for all three (pre-committed).
- FLAP and Wanda-sp tie after fine-tuning (mAP@0.5 gap 0.002 = noise; Wanda-sp +0.012 mAP@0.5:0.95, one seed
  each). Magnitude stays ~0.025 behind throughout: the worse starting point is not fully recovered in 10 epochs.
- FLAP's advantage is zero-shot at light pruning (10%: 0.757 vs 0.720; 25%: 0.618 vs 0.566), not after recovery.

### Phase I (2026-11-30): INT8 PTQ, ONNX Runtime 1.32 (`quantize.py`; `results/yolo_prune/phaseI_ptq.{json,log}`)
- Export: Ultralytics ONNX, dynamic batch/height/width, opset 17, BN folded; classic TorchScript exporter
  (torch 2.15 defaults to dynamo, which needs onnxscript). ONNX vs PyTorch max class-prob diff ≤ 2.4e-5 at
  1280×800 and 1280×736. Loaded by `YoloDetector` directly (Ultralytics keeps the rectangular letterbox for
  dynamic ONNX); `make_detector` passes imgsz 1280 for .onnx.
- Quantization: `quant_pre_process` (symbolic shape inference skipped: fails on dynamic H/W), `quantize_static`
  QDQ, per-channel S8 weights, S8 activations, MinMax on calib_ptq (512), Conv only, 7 head output convs (cv2.i.2,
  cv3.i.2, DFL) kept FP32. Integer kernels confirmed after ORT optimization: 114/121 convs run as QLinearConv
  (baseline 106/113). INT8 file 11 MB (pruned) / 20 MB (baseline) vs 40-41 / 77 MB FP32.
- ORT 1.32 bug noted: `CalibMaxIntermediateOutputs` discards each flushed chunk instead of merging it (not used).

Fidelity on all 555 held-out images (CPU), CPU detector median on the 50-image timing set (M5 Pro):

| Model | PyTorch FP32 | ONNX FP32 | ONNX INT8 | INT8 drop (pts) |
|---|---|---|---|---|
| baseline | 1.000 / 220.8 ms | 1.000 / 134.0 ms | 0.928 / 125.4 ms | **7.2** |
| flap_50_comp_ft | 0.881 / 156.6 ms | 0.881 / 92.3 ms | 0.857 / 80.5 ms | **2.4** |
| wanda_sp_50_ft | 0.888 / 150.2 ms | 0.888 / 88.6 ms | 0.878 / 78.5 ms | 1.0 |
| magnitude_50_ft | 0.863 / 156.9 ms | 0.863 / 91.7 ms | 0.853 / 79.3 ms | 0.95 |

- The runtime switch (PyTorch → ORT, FP32) gives −39 to −41%; INT8 adds only −6 to −13% on the M5 CPU.
- Pruning at equal runtime: ORT FP32 134.0 → 88.6–92.3 ms (−31 to −34%).
- Fallback rule (>~2 pts → QAT) is triggered by baseline (7.2) and FLAP (2.4) with MinMax calibration.
- Decision (Hunter, 2026-11-30): accept MinMax INT8 as is; no QAT and no calibration-method retry. The drops for
  baseline (7.2) and FLAP (2.4) are reported as-is.

### Phase J (2026-11-30): finalist and gold evaluation
- **Finalist (committed before any gold result, Hunter 2026-11-30): wanda_sp_50_ft INT8 (ONNX Runtime)**: fastest
  (78.5 ms vs 220.8 ms PyTorch baseline on M5 CPU) and highest INT8 fidelity (0.878 mAP@0.5 vs baseline boxes).
- Gold evaluation (150-screen test split, CPU) of the 8 pre-committed models: baseline + 3 fine-tuned 50%, each as ONNX FP32 and ONNX INT8.
- Labels: run on `main` after the eighth label review (4,360 fixes) and the metrics fix (PR #4). An earlier run on the
  pre-review labels (archived in `results/yolo_prune/_gold_old_labels/`) gave the same ranking (baseline 0.515, finalist 0.561 mAP@0.5).

| Model (ONNX Runtime, CPU) | Gold mAP@0.5 | recall@0.5 | mAP@0.5:0.95 (maxDets 1000) | AP_small |
|---|---|---|---|---|
| baseline FP32 | 0.523 | 0.655 | 0.273 | 0.158 |
| baseline INT8 | 0.527 | 0.662 | 0.276 | 0.167 |
| flap_50_comp_ft FP32 | 0.577 | 0.694 | 0.315 | 0.177 |
| flap_50_comp_ft INT8 | 0.562 | 0.685 | 0.302 | 0.186 |
| wanda_sp_50_ft FP32 | 0.584 | 0.705 | 0.318 | 0.175 |
| **wanda_sp_50_ft INT8 (finalist)** | **0.574** | **0.696** | **0.316** | 0.174 |
| magnitude_50_ft FP32 | 0.575 | 0.711 | 0.314 | 0.175 |
| magnitude_50_ft INT8 | 0.566 | 0.703 | 0.306 | 0.186 |

- Paired bootstrap (300 resamples of the 150 screens, `gold_bootstrap.py`), difference vs baseline FP32, 95% CI:
  - finalist INT8: mAP@0.5 +0.050 [+0.032, +0.063]; recall@0.5 +0.041 [+0.030, +0.051]; mAP@0.5:0.95 +0.043 [+0.030, +0.051].
  - wanda_sp_50_ft FP32: mAP@0.5 +0.060 [+0.043, +0.075]; recall@0.5 +0.050 [+0.038, +0.062]; mAP@0.5:0.95 +0.045 [+0.033, +0.054].
  - The difference was ≤ 0 in none of the 300 resamples, for either variant and every metric.
- Reading: the pruned + distilled detector is *better* than the unpruned one on gold, while having only ~0.88 fidelity
  to it. The distillation targets are the teacher's deployed boxes, so this is not from gold labels; the 12% of
  boxes where it disagrees with the teacher are, on balance, the teacher's errors. Why is not yet investigated
  (Phase K).
- INT8 costs ~0.01 mAP@0.5 on gold for every pruned model, and nothing for the baseline.
