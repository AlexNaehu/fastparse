# CRAFT-prune: OCR text-finder pruning + INT8 plan (Hunter)

Status: planned 2026-11-30, not started. Starts after YOLO-prune Phase J. Mirrors `experiments/YOLO-prune/PLAN.md`
so the two results compare directly.

## 1. Goal and scope

**Goal:** make EasyOCR's CRAFT text finder (the `ocr.det` stage, ~70% of the CPU parse) faster on CPU by
**structured channel pruning** followed by **INT8 post-training quantization** in ONNX Runtime, and measure what
each step costs in text found and read.

**Main question:** can a compressed CRAFT get close to Paddle's DB finder in speed while staying closer to the
baseline's text output? If DB already matches CRAFT closely, the answer is "use DB", and this plan stops at the
gate in §9 (Phase D).

**Split with Ayman (2026-11-30):** Ayman owns the Paddle DB swap, lower-resolution CRAFT (`canvas_size`), content-aware
tiling, cross-frame reuse, the reader (INT8/batching) and EasyOCR's post-processing. This plan covers only pruning
and quantizing the CRAFT network.

**In scope:** CRAFT at the baseline canvas (2560); one-shot pruning at 25 / 50 / 75% fewer FLOPs (zero-shot curve);
fine-tuning at 50% and 75%; INT8 PTQ; one combined row at Ayman's chosen canvas.

**Out of scope:** QAT; iterative pruning (unless one-shot at 75% fails to recover); a new method comparison
(settled for YOLO: Wanda-sp ≈ FLAP > magnitude after fine-tuning); Taylor scores; GPU timing; the reader;
post-processing speed (measured and handed to Ayman, not optimized here).

## 2. Facts this plan rests on

- Baseline finder: EasyOCR CRAFT (`craft_mlt_25k.pth`, ~83 MB FP32), `text_threshold` 0.8 (upstream), `low_text` 0.4,
  `link_threshold` 0.4, `canvas_size` 2560, `mag_ratio` 1.0. Test-split OCR on the M2 Pro: finder 9.7 s median,
  reader 0.74 s, CER 0.131, text recall 0.893 (`results/ocr_bench/craft__easyocr_cpu_20261129-191348.json`).
- Architecture (EasyOCR `craft.py`, `model/modules.py`): VGG16-BN to conv5_2 (conv5_3 dropped), then `fc6`
  (512→1024, 3×3, dilation 6) and `fc7` (1024→1024, 1×1) with **no BN and no ReLU**; U-Net decoder of four
  `double_conv` blocks (1×1 + BN + ReLU, 3×3 + BN + ReLU) with concatenated skips taken **after BN, before ReLU**;
  `conv_cls` (no BN) ends in a 2-channel map (region, affinity) at half input resolution. `forward` returns
  `(map NHWC, feature)`; EasyOCR discards `feature`.
- Compute at 1920×1088 (my count, not measured): ~743 GMACs (~1.5 TFLOPs, ~5× YOLO11-m at 1280). Encoder ~88%,
  spread evenly (each 3×3 conv in stages 1–4 ≈ 77 GMACs, 10.4%); decoder ~12%. Early outputs are huge
  (conv1: 535 MB per layer), so early layers may be memory-bound: to be confirmed by profiling (Phase A).
- YOLO precedent (YOLO-prune Phase I, M5 CPU): PyTorch → ONNX Runtime FP32 −39 to −41%; INT8 only −6 to −13% more;
  50% FLOP pruning −31 to −34% at equal runtime.
- Paddle DB finder: ~0.16–0.2 s on CPU (Phase 1), likely at a lower input resolution (PaddleOCR's
  `det_limit_side_len`, believed to default to 960; check what Ayman's run used).
- Official CPU numbers come only from Ayman's M2 Pro; development timing on the M5 Pro.

## 3. Decisions and why (Hunter, 2026-11-30)

| Decision | Choice | Why |
|---|---|---|
| Order | Prune → BN recalibration → distillation fine-tune → INT8 PTQ | Quantization ranges must fit the final weights. |
| Quantization | ONNX Runtime static INT8 PTQ only, no QAT | Same toolchain as YOLO; accept the result as is. |
| Pruning schedule | One-shot to a FLOP target + BN recalibration (`prune.py` style) | Consistent with YOLO; iterative only if 75% fails to recover. |
| Score | Wanda-sp (fine-tuned); Wanda-sp + magnitude (zero-shot curve only) | Method question settled on YOLO; Wanda-sp was the YOLO finalist. |
| Target unit | FLOPs, not parameters | A parameter target would mostly strip `fc6`/`fc7` (most params, ~6% of MACs). |
| Allocation | Adaptive global ranking with a per-layer floor (as YOLO) | Same reason as YOLO. |
| Protected | `conv1_1` input (3), last `conv_cls` output (2) | Fixed interfaces. |
| No-BN layers | FLAP-style bias compensation on `fc6`, `fc7`, `conv_cls` | BN recalibration can't correct layers without BN (cf. YOLO head, FINDINGS.md). |
| Resolution | Prune and compare at canvas 2560; train multi-scale; one combined row at Ayman's canvas | Isolates pruning damage (as YOLO kept 1280 only). |
| Recovery target | Teacher's region + affinity maps (distillation, no labels) | Dense outputs: no box matching or pseudo-label threshold needed. |
| Selection metric | Downstream text recall (main) + CER, through the fixed FP32 baseline reader; box agreement reported alongside | A slightly different box that reads the same text is not a failure. |
| Thresholds | May be re-tuned on held-out after recovery; report original and tuned | Pruned maps are softer; shows how much the re-tuning contributed. |
| Models | 2 fine-tuned (Wanda-sp 50%, 75%); PTQ on 3 (unpruned + those 2) | ~2 training runs instead of ~9. |

## 4. Data

Reuse YOLO-prune's pools as they are (`experiments/YOLO-prune/data/`): `train.tsv` for fine-tuning,
`calib_prune.tsv` for Wanda-sp activation statistics and BN recalibration, `calib_ptq.tsv` (512) for INT8 ranges,
`heldout.tsv` (555) for every selection decision. Same leakage rules (YOLO PLAN §4.4): never train, calibrate or
select on the gold test split or `dev`; gold is used once, at the end, for pre-committed models.

Teacher maps: run the unpruned CRAFT once per training image at the inference resize, store the 2-channel map as FP16
(~3.7 MB per image at canvas 2560; ~15 GB for the pool). Images stay local, nothing uploaded.

## 5. Evaluation

### 5.1 Fidelity (selection)
Answer key = unpruned CRAFT + baseline FP32 reader output on the held-out images (and on `dev` via
`fastparse-ocr-bench --labels baseline`). Report text recall (main), CER (`cer_aligned`), and finder box agreement
(`finder_metrics`). Sanity check: the unpruned model against its own key gives recall 1.0, CER 0.

### 5.2 Latency
- M5 comparison timing: finder stage only, same warm-up/repeats as YOLO `evaluate.py`, ~50 held-out images, fixed
  thread count, nothing else running. Report network forward, pre-processing and post-processing separately.
- Official: `fastparse-ocr-bench` / `fastparse-eval --tasks speed` on Ayman's M2 Pro for the finalist.
- Also params, GMACs at 1920×1088, file size, and integer-conv count after ORT optimization.

### 5.3 Ablation ladder (one change per row)
1. CRAFT FP32, PyTorch (baseline)
2. CRAFT FP32, ONNX Runtime (runtime only)
3. CRAFT INT8 PTQ (quantization only)
4. Wanda-sp 50% / 75%, fine-tuned, ONNX FP32 (pruning only)
5. Wanda-sp 50% / 75%, fine-tuned, ONNX INT8
6. Best of 5 at Ayman's chosen `canvas_size`
7. `paddle_db` (reference)

## 6. Integration: the `craft_onnx` finder

EasyOCR hard-codes the full `CRAFT()` architecture, and `CraftFinder(weights=...)` loads a state dict into it, so a
pruned model (different tensor shapes) or an ONNX file can't be loaded. New finder in
`fastparse/components/craft_onnx.py`, registered with `@register_finder`, plus one import line in `ocr_parts.py`
(**tell Ayman first; it's his file**):
- runs EasyOCR's own steps unchanged: `resize_aspect_ratio`, `normalizeMeanVariance`, `getDetBoxes`,
  `adjustResultCoordinates`, `group_text_box`; only the network call changes (`InferenceSession.run`, or a pruned
  PyTorch module wrapped to return `(map, feature)`);
- ONNX exported with dynamic height and width (no square padding), as for YOLO;
- **check:** unpruned CRAFT through ONNX FP32 reproduces the baseline boxes (at most a few threshold-edge pixel
  flips) before any pruning result is trusted.

## 7. Pruning and recovery

### 7.1 Mechanics
Torch-Pruning DepGraph on a wrapper that returns only the map (otherwise `feature` is treated as an output and
upconv4 can't be pruned). Concatenated skips couple each encoder stage to a decoder block's input; DepGraph groups
them. Then BN recalibration on `calib_prune` (restore BN momentum afterwards: the YOLO Phase H leak).

### 7.2 Zero-shot curve (no training)
Wanda-sp and magnitude at 25 / 50 / 75% fewer FLOPs, BN-recalibrated, compensated. Fidelity on held-out + M5 timing.
Random at 50% as the sanity floor.

### 7.3 Fine-tuning (2 models: Wanda-sp 50%, 75%)
- Loss: per-pixel MSE on region + affinity vs the teacher; text pixels (teacher > 0.1) up-weighted; hard-negative
  mining at 3 background : 1 text pixel. Feature loss on upconv4 (1×1 adapter) only if map-only stalls.
- Inputs: random 768 px crops at even offsets (aligned to the half-resolution map), multi-scale (canvas 2560 and
  smaller), mild brightness/contrast; no flips or rotation.
- AdamW, lr ~1e-4 cosine, same epoch budget for both models; stop when held-out text recall plateaus. MPS on the M5.
- Checks: param count unchanged after training; held-out fidelity rises; train-slice vs held-out gap for over-fitting.
- Threshold re-tune on held-out after training (§3).

## 8. INT8 PTQ (3 models)
Same as YOLO `quantize.py`: `quant_pre_process`, `quantize_static`, QDQ, per-channel S8 weights, S8 activations,
MinMax on `calib_ptq`, Conv only; the last two 1×1 `conv_cls` convs kept FP32. Confirm integer kernels after ORT
optimization (QLinearConv count). Accept the result. If INT8 loses more than ~2 points of text recall, run a
one-layer-at-a-time sensitivity sweep (~27 evaluations) to explain where, not to trigger QAT.

## 9. Phases, gates and time

| Phase | Work | Gate | Hands-on | Compute |
|---|---|---|---|---|
| A. Profile | per-layer time (torch.profiler + ORT profiling) at 1080p and canvas 2560; forward vs pre/post-processing split | know where the time goes | 0.25 | min |
| B. Runtime + INT8 check | export unpruned CRAFT to ONNX (dynamic H/W); ORT FP32 and naive INT8 timing; `craft_onnx` finder (§6) | ONNX FP32 reproduces baseline boxes | 0.5 | < 1 h |
| C. Zero-shot curve | §7.2 | random clearly worst; curve shows headroom | 0.5 | ~1 h |
| D. **DB gate** | compare `paddle_db` vs CRAFT on dev (`--labels baseline`) at matched resolution | **stop** if DB within 2 pts text recall and 0.02 CER; else continue | 0.25 | (Ayman's run) |
| E. Fine-tuning | teacher-map cache; §7.3 for 2 models | fidelity improves; params unchanged | 1 | overnight |
| F. PTQ | §8 for 3 models | INT8 runs and is timed | 0.5 | ~1 h |
| G. Final eval | pick finalist on held-out + M5 latency before gold; gold for pre-committed models; register finder/pipeline; HF upload (`craft_prune/`); send to Ayman for M2 timing | finalist chosen before gold | 0.5 | ~1 h (+ Ayman's machine) |

**Time limit:** about one day of work for A–C, then decide at D. YOLO-prune Phase J comes first.

## 10. Files

```
experiments/CRAFT-prune/
  PLAN.md          this file
  profile.py       Phase A
  export.py        Phase B: ONNX export + equivalence check
  prune.py         §7.1–7.2 (reuse YOLO-prune scoring, compensation and BN recalibration where not YOLO-specific)
  finetune.py      §7.3
  quantize.py      §8
  evaluate.py      §5   fidelity, timing -> results/craft_prune/*.json
fastparse/components/craft_onnx.py   §6
```
Weights: team Hugging Face repo under `craft_prune/<name>/`, then bump `TEAM_WEIGHTS_REV`. Work on a branch.

## 11. Risks

| Risk | Mitigation |
|---|---|
| DB is as accurate and much faster | Gate D; report CRAFT ONNX/INT8/zero-shot as a side result |
| INT8 not faster on ARM CPU | Measured in B; report honestly (YOLO: only −6 to −13%) |
| Post-processing dominates once the network is fast | Measured in A; handed to Ayman |
| ONNX export of `F.interpolate(size=...)` with dynamic shapes | Check in B on 16:9 and 16:10 screens |
| Softer maps shift boxes at the 0.8 / 0.4 thresholds | Threshold re-tune on held-out (§3) |
| 75% one-shot doesn't recover | Iterative pruning for that model only |
| M5 vs M2 latency differ | M5 only for comparisons between our models; official speed on the M2 |

## 12. Results so far

### Phase A (2026-12-01, Apple M5 Pro, torch 2.15, 6 threads): profile (`profile_craft.py`; `results/craft_prune/phaseA_profile.{json,log}`)
Stage split on the 50-image held-out timing set (median / p90 ms): preprocessing 18 / 28, **forward 2,894 / 4,859**,
box extraction (getDetBoxes) 136 / 608, line grouping 1 / 3; total 3,178 / 5,336. By input shape: 1088×1920 (n=9)
forward 1,977, boxes 77; 928×1440 (n=14) 1,104 / 44; 1440×2560 (n=17) 4,290 / 474; 1600×2560 (n=8) 4,634 / 176.
- **The network is ~90% of the finder**; box extraction is ~4% median but up to ~10% on text-dense 2560 screens
  (handed to Ayman, §1).
- **conv1_2 (64→64, 3×3, full resolution) is the slowest layer per FLOP at every size**: 135–508 GFLOP/s vs
  ~1,100–1,500 for conv3–conv5 and fc6/fc7. Share of forward time: 17–25% at ≤1080p, **36–44% at 2560**.
  conv1 + conv2 together: ~40% at ≤1080p, ~55–60% at 2560. (A 2-image smoke test showed 47% at 1080p: noise, not
  reproduced.)
- Decoder and conv_cls run at 300–600 GFLOP/s (small channel counts at half resolution): ~10% of time vs ~12% of MACs.
- BatchNorm + ReLU + max-pool ~5% in eager PyTorch (ORT folds BN and fuses ReLU).
- Consequence for §7: allocate by **measured latency per channel, not FLOPs**. A channel removed from conv1/conv2
  saves several times more time than its FLOP share suggests; the FLOP target in §3 stays the reported unit, but the
  allocation score is latency-weighted.

### Phase B (2026-12-01): ONNX export and equivalence (`export.py`)
- Export: opset 17, dynamic H/W, classic exporter; max |ONNX − PyTorch| on the map 1.2e-6 (1600×2560), 2.4e-6 (1440×2560).
- `craft_onnx` finder (FP32 ONNX) vs the baseline `craft` finder on the first 30 held-out screens: **30/30 images
  identical, 1,412/1,412 boxes**. The integration path is exact.
- Rough INT8 (MinMax, 128 calib images; mixed-process timing, PyTorch number inflated, see isolated rerun):
  25/27 convs run as QLinearConv; file 83 → 21 MB; forward ORT FP32 1,290 ms → INT8 747 ms (median, M5);
  INT8 box agreement with the baseline 0.959 recall / 0.960 precision at IoU 0.5 (0/50 images identical).

### Phase D: DB gate (Ayman's runs, M2 Pro, `results/ocr_bench/*-vs-baseline__*`, scored against CRAFT + EasyOCR output)
| Finder | split | finder ms (median) | text recall | CER | box recall vs CRAFT |
|---|---|---:|---:|---:|---:|
| paddle_db | dev | 173 | 0.787 | 0.365 | 0.509 |
| paddle_db | test | 175 | 0.739 | 0.288 | 0.567 |
| craft canvas 1280 | test | 1,772 | 0.783 | 0.175 | 0.717 |
| craft canvas 960 | test | 494 | 0.618 | 0.348 | 0.510 |
| craft canvas 640 | test | 241 | 0.286 | 0.698 | 0.190 |
| yolo boxes (no finder) | test | 434 | 0.322 | 0.818 | 0.083 |
- **Gate result: continue.** DB is 21–26 points of text recall below CRAFT (gate: within 2 points and 0.02 CER).
- Lowering CRAFT's resolution costs as much or more accuracy (−22 points already at 1280), so the speedup has to come
  from the network itself at full resolution: the case this plan exists for.
- Caveat: agreement with CRAFT is not correctness; a gold-label comparison of DB vs CRAFT would show whether DB's
  "misses" are real misses. Ayman's runs are on the test split with `--labels baseline`.

### Phase B, clean numbers (2026-12-01, M5; one variant per process, 50-image held-out timing set)
| Variant | forward median | finder (find) median | box agreement vs baseline (recall / precision @0.5) |
|---|---:|---:|---|
| PyTorch FP32 (baseline) | 2,716 ms | 2,946 ms | 1.000 / 1.000 (50/50 identical) |
| ONNX Runtime FP32 | 1,282 ms (−53%) | 1,547 ms (−47%) | 1.000 / 1.000 (50/50 identical) |
| ONNX Runtime INT8 (MinMax, 128 calib) | 780 ms (−39% vs ORT FP32) | 1,084 ms (−30%) | 0.959 / 0.960 |
- Mixed-process run inflated PyTorch to 3,900 ms (ORT's idle threads spinning); always time one variant per process.
- Downstream through the FP32 reader, dev split, `fastparse-ocr-bench --labels baseline` (M5):
  ONNX FP32: text recall 1.000, CER 0.000 (exact). ONNX INT8: **text recall 0.981, CER 0.032**, finder 1,095 → 713 ms.
- `fastparse-ocr-bench` isn't installed as a command in this venv (added after setup): run
  `python -c "from fastparse.eval.ocr_bench import main; main()" ...` or reinstall with `pip install -e .`.

### Phase C (2026-12-01): pruning pipeline (`prune.py`, `sweep.py`)
- **ORT per-layer profile overturns the PyTorch one.** In ONNX Runtime conv1_2 is not anomalous: FP32 11.9%, INT8 8.1%
  of node time at 1440×2560, in line with the other 77-GMAC convs (INT8: ~66–72 ms each; the 38.5-GMAC convs ~34 ms).
  PyTorch's slow conv1_2 was a PyTorch kernel problem, already removed by the runtime switch. In the deployed
  runtime, time per conv ≈ proportional to MACs.
- **Latency weighting still matters, per channel:** each VGG stage costs about the same, but a channel near the input
  costs far more than a deep one (per-channel cost in the ORT INT8 table: conv1 groups ~3 ms, conv2 ~1.5, conv3
  ~0.3–0.9, conv4 ~0.1–0.3, fc7 0.02). Cost table = ORT INT8 kernel time per conv incl. its Q/DQ nodes, summed over a
  1440×2560 and a 1088×1920 screen (`results/craft_prune/layer_cost_ort_int8.json`, 92% of kernel time attributed).
  Scores are normalized by the group mean ("mean", positive) and divided by the group's per-channel cost (greedy
  importance per ms, HALP). Because mean-normalized scores vary only ~0.7–1.3 within most layers while per-channel
  costs vary ~150×, the weighted ranking is close to "cheapest-per-ms layers first, importance orders within a layer":
  at a 50% FLOP cut, conv1 and conv2 go to the floor first. The unweighted wanda_sp_50 tests whether that is wise.
- **Torch-Pruning bug/behaviour found and fixed (`FloorGuard`):** max_pruning_ratio is checked only before a step,
  so one-shot global pruning can strip a layer far below the floor (conv4_1 went to 24/512); and when all of a
  group's channels fall under the global threshold, `check_pruning_group` refuses to empty the layer and the group is
  skipped entirely, so the most expensive groups were never pruned and FLOPs went non-monotonic in the ratio (a 0.375
  ratio pruned fewer channels than 0.05). Fix: in every group, the top ceil8(25%) channels get an unbeatable score.
  Checked the YOLO-prune models: no conv below the floor in any of them (z-scored scores rarely trigger it).
- Graph: 26 prunable groups; skip concats couple each encoder stage's last conv to its decoder block (e.g.
  slice1.10 out + slice2.14 in + upconv4.conv.0 in). 0% prune → identical map. Only conv_cls.8 (2 outputs) protected.
- Compensation (FLAP bias) applied to every method: CRAFT has BN-free convs (fc6, fc7, conv_cls) that recalibration
  can't correct.

### Phase C results (2026-12-01): zero-shot sweep (`sweep.py`, `rescale.py`; `results/craft_prune/phaseC_{sweep,rescaled}.json`)
ORT FP32 forward = median on the 50-image timing set (M5). Map r = median Pearson r vs the baseline maps on 30 zs150
images. Recall = text recall vs baseline output on the 150-image held-out subset (zs150), fixed 0.8/0.4/0.4 thresholds
and re-scaled thresholds (quantile-matched on 32 calib_prune images; OCR skipped when region r < 0.6).

| Model | GMACs | ORT FP32 fwd | region r | affinity r | recall fixed | recall re-scaled |
|---|---:|---:|---:|---:|---:|---:|
| unpruned | 746 | 1,282 ms | 1 | 1 | 0.999 | — |
| wanda_sp_25 (weighted) | 563 | 1,024 | 0.937 | 0.744 | 0.059 | 0.246 |
| magnitude_25 (weighted) | 561 | 992 | 0.819 | 0.803 | 0.214 | 0.254 |
| **wanda_sp_50_unw** | 371 | 736 | **0.601** | **0.397** | 0.000 | **0.651** |
| wanda_sp_50 (weighted) | 376 | 692 | 0.320 | 0.240 | 0.000 | skipped |
| magnitude_50 (weighted) | 371 | 671 | constant map | — | 0.000 | 0.003 |
| wanda_sp_75 (weighted) | 190 | 383 | 0.154 | 0.119 | 0.000 | skipped |
| magnitude_75 (weighted) | 180 | 358 | constant map | — | 0.000 | 0.003 |
| random_50 | 371 | 737 | 0.231 | −0.088 | 0.000 | skipped |

- Speed follows FLOPs (75% cut → 3.4–3.6× forward).
- **Latency weighting hurts badly**: at 50% it buys 6% speed (692 vs 736 ms) but region r 0.32 vs 0.60 and re-scaled
  recall ~0 vs 0.65. It sends conv1/conv2 to the 25% floor first; the full-resolution early layers carry the fine
  detail small text needs. Per-channel FLOP/latency cost is the wrong signal for which channels CRAFT can lose.
- Weighted magnitude at ≥50% outputs a constant map (dead signal path).
- Re-scaling thresholds recovers part of the 25% collapse (0.06–0.21 → ~0.25) but not most: the maps change shape,
  especially the affinity map, not only scale. Fine-tuning is required at every useful ratio.
- **Decision (Hunter, 2026-12-01): fine-tune unweighted Wanda-sp at 50% and 75%** (replaces the weighted models in §3/§7.3).
  Latency weighting dropped; FloorGuard kept (it also fixes the skipped-group behaviour without weighting).

### Phase C follow-up (2026-12-01): head protection
In every zero-shot model the BN-free `conv_cls` head was pruned to the floor and squashed or killed the map. New
option `protect_head` (`prune.py`) keeps all `conv_cls` convs whole; Wanda-sp unweighted, same sweep metrics:

| Model | GMACs | ORT FP32 fwd | region r | affinity r | recall re-scaled |
|---|---:|---:|---:|---:|---:|
| wanda_sp_50_unw | 371 | 736 ms | 0.601 | 0.397 | 0.651 (11,530 boxes vs 9,333) |
| **wanda_sp_50_unw_ph** | 379 | 755 ms | **0.891** | **0.886** | 0.611 (8,041 boxes; box recall 0.40 vs 0.28) |
| wanda_sp_75_unw | 192 | 399 ms | 0.090 | 0.040 | skipped |
| wanda_sp_75_unw_ph | 181 | 394 ms | 0.148 | 0.091 | skipped |
- At 75% the bottleneck moves to the layer before the head (`upconv4.conv.3` at its 8/32 floor). Fine-tuned the
  two `_ph` models.

### Phase E (2026-12-01): distillation fine-tune (`finetune.py`; `results/craft_prune/finetune_*_ph_ft.jsonl`)
10 epochs × 470 steps, batch 8 × 768 crops, AdamW 1e-4 cosine, EMA 0.999, MPS (M5); 50%: 2.05 s/step, 161 min;
75%: 107 min. Eval each epoch on 40 held-out (+ 40 train-slice) screens at full resolution, box agreement with the
baseline finder at the baseline's fixed thresholds.

| Model | before (box recall / map r) | epoch 1 | epoch 10 (used) held-out recall / precision | map r | train-slice recall |
|---|---|---|---|---|---|
| 50% ph | 0.000 / 0.87 | 0.876 / 0.895 | **0.899 / 0.924** | 0.995 / 0.993 | 0.895 |
| 75% ph | 0.000 / 0.14 | 0.801 / 0.843 | **0.851 / 0.904** | 0.989 / 0.981 | 0.840 |
- Even the 75% model, whose zero-shot map was destroyed, recovers almost all of it in one epoch: zero-shot fidelity
  is a poor predictor of fine-tuned quality once the head is intact. No over-fitting (held-out ≈ train-slice).
- Epoch 10 fixed as the checkpoint before any held-out OCR run (last epoch; within noise of the best F1).

### Phase F (2026-12-02): INT8 PTQ, 512 calib images (`export.py`; `results/craft_prune/phaseB_<model>.json`)
Recipe §8 unchanged; `CalibMaxIntermediateOutputs` added so 512 × 2560 px fits in memory (ORT 1.32 fails with "No data
is collected" when it divides n_calib: 17 used). All three: 25 QLinearConv + 2 FP32 (conv_cls.6/.8). Timing: 50-image
held-out timing set, one variant per process, M5.

| Model | ORT FP32 fwd / find | ORT INT8 fwd / find | INT8 box agreement vs baseline (recall / precision) | file INT8 |
|---|---|---|---|---:|
| unpruned | 1,268 / 1,536 ms | 774 / 1,033 ms (first run 964 fwd: disturbed, re-timed idle) | 0.971 / 0.969 (128 calib: 0.959 / 0.960) | 21 MB |
| 50% ph ft | 751 / 1,011 | 452 / 699 | 0.912 / 0.925 (FP32 0.916 / 0.931) | 14 MB |
| 75% ph ft | 391 / 625 | 254 / 480 | 0.877 / 0.915 (FP32 0.870 / 0.904) | 6 MB |
- INT8 on a pruned, fine-tuned model costs ≤ 0.5 points of agreement (on the unpruned one: 3 points).

### Phase G (2026-12-02): held-out selection, then gold once
Pre-commitment (`results/craft_prune/phaseG_precommit.json`, written before either run): 5 gold models, epoch 10,
finalist rule = the faster pruned INT8 model within 3 points text recall / +0.03 CER of CRAFT INT8 on held-out, else
the 50% model.

**Held-out** (zs150, `--labels baseline` = agreement with CRAFT + EasyOCR, M5, `heldout_eval.py`;
`results/craft_prune/phaseG_heldout.json`):

| Finder | text recall | CER | box recall | finder ms | OCR total ms |
|---|---:|---:|---:|---:|---:|
| CRAFT ONNX FP32 | 0.999 | 0.002 | 1.000 | 1,547 | 1,975 |
| CRAFT INT8 | 0.973 | 0.050 | 0.962 | 1,013 | 1,339 |
| 50% ph ft FP32 | 0.926 | 0.097 | 0.903 | 1,020 | 1,318 |
| 50% ph ft INT8 | 0.921 | 0.103 | 0.894 | 684 | 966 |
| 75% ph ft FP32 | 0.892 | 0.130 | 0.859 | 628 | 929 |
| 75% ph ft INT8 | 0.891 | 0.135 | 0.859 | 425 | 772 |
| paddle_db | 0.608 | 0.496 | 0.397 | 104 | 553 |
- Bar: recall ≥ 0.943, CER ≤ 0.080. Neither pruned model qualifies → **finalist: 50% ph ft INT8** (by default).

**Gold** (test split, hand labels, 150 screens, one run each, warmup 1 / repeats 1, M5, spinning off;
`results/craft_prune/phaseG_gold.json`):

| Finder | text recall | CER | on-text precision | box recall vs CRAFT | finder ms (p90) | OCR total ms | vs shipped |
|---|---:|---:|---:|---:|---:|---:|---:|
| craft (shipped, PyTorch FP32) | 0.842 | 0.076 | 0.935 | 1.000 | 4,280 (4,722) | 4,708 | 1.0× |
| CRAFT INT8 (ONNX) | 0.840 | 0.077 | 0.938 | 0.969 | 1,233 (1,625) | 1,566 | 3.0× |
| **50% ph ft INT8 (finalist)** | **0.838** | **0.079** | 0.954 | 0.927 | **836 (1,208)** | **1,170** | **4.0×** |
| 75% ph ft INT8 | 0.831 | 0.080 | 0.969 | 0.898 | 582 (884) | 913 | 5.2× |
| paddle_db | 0.732 | 0.193 | 0.781 | 0.567 | 114 (119) | 603 | 7.8× |
- **Against hand labels the pruned models lose almost nothing**: −0.4 points text recall / +0.003 CER (50%) and
  −1.1 / +0.004 (75%), with *higher* on-text precision. The 5–8 point losses on held-out were mostly disagreement
  with CRAFT on boxes that aren't labeled text (CRAFT's own false positives) or that split/merge differently.
- The pre-committed rule measured agreement, so it was stricter than the goal; on gold the 75% model would have
  passed. The finalist stays the 50% model as committed; choosing 75% instead is a new decision, not a gold-picked one.
- Paddle DB: 11 points of recall and 2.5× the CER below CRAFT on gold; the gap is real, not an agreement artefact.
- Finder time on test (mostly 2880×1800 screens, resized to the 2560 canvas) is ~3× the 50-image timing set's.

### Decision (Hunter, 2026-12-02): ship the 75% model
**Shipped: 75% ph ft INT8** as finder `craft_prune` (`fastparse/components/craft_onnx.py`; weights
`weights/craft_prune/final/wanda_sp_75_ft_int8.onnx`, sha256 55f32cbabbfa…f7f82a). Made **after** seeing gold, overriding
the pre-committed finalist (50%): the pre-committed rule measured agreement with CRAFT, which the gold run showed
overstates the loss ~5×; on gold the 75% model costs 1.1 points of text recall and +0.004 CER for a 7.4× faster finder
(5.2× OCR stage). The gold numbers for it are therefore not an untouched estimate of a pre-selected model; the 50%
model's are (0.838 / 0.079). Weights on the team HF repo at `craft_prune/final/` (revision deb3ab04, pinned in `paths.py`). Still to do: official M2
timing (Ayman); full-pipeline `fastparse-eval` with `--finder craft_prune`.
