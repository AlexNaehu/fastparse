# YOLO-prune findings

Write-up material, recorded as it is found. Details and numbers: PLAN.md §13.

## Zero-shot collapse and BatchNorm recalibration (Phase E, 2026-11-29)

### What actually causes the collapse

A pruned channel doesn't output zero. Each channel ends in BatchNorm plus SiLU, so even a "weak" channel outputs a value offset by BatchNorm's learned shift. When it's deleted, the next layer's inputs change: different average, different spread. Every BatchNorm stores the mean and variance it expects to see, so those stored statistics are now wrong. The error grows layer after layer, and by the detection head every class score is about 0. That's why even 2–5% pruning wiped out the outputs, for both magnitude and random.

The fix, BatchNorm recalibration: after pruning, run 256 calibration images through the model just to re-measure each BatchNorm's mean and variance. No weights are trained. This is standard ("adaptive BN", EagleEye, Li et al. 2020).
- At 25% fewer FLOPs, random goes from top class probability 0.000 → 0.857, and magnitude 0.000 → 0.702.
- The unpruned baseline is unaffected (0.892 → 0.896), so the calibration images are representative.
- prune.py now recalibrates automatically and also saves the un-recalibrated copy.

### Decisions (Hunter, 2026-11-29)
- BatchNorm recalibration is applied to every pruned model, for every method.
- Zero-shot comparison at 10%, 25% and 50% fewer FLOPs (70% dropped: every method is near the floor there).
  Fine-tuning stays at 50%.
- FLAP: bias compensation vs BatchNorm recalibration to be checked against published evidence before deciding
  how they combine.

## FLAP scores and bias compensation (Phase F, 2026-11-29)
- FLAP's channel choice alone largely avoids the zero-shot collapse: at a 5% channel ratio with no BatchNorm
  recalibration, top class probability stays at 0.534, against 0.006 (magnitude) and 0.010 (random).
- FLAP's bias compensation is implemented exactly (verified against a model whose removed channels are replaced by
  their average: 0.016 vs 0.42 mean difference), but on its own it reduces output error only slightly, because the
  removed channels' variance and the downstream BatchNorm statistics still change.
- Full BatchNorm recalibration resets the statistics that compensation adjusts, so compensation followed by
  recalibration keeps compensation only in the head's output convs.

## Literature check: FLAP compensation vs BatchNorm recalibration (2026-11-29)
- FLAP's released code (CASIA-IVA-Lab/FLAP, commit 3bb57db) scores with `fluc_inp * sum(W**2, dim=0)`: input variance
  times the **squared** column norm (paper Eq. 5), which is what `prune.py` implements. Its compensation sets the
  consumer's bias to `(mean_inp * removed_mask) @ W.T`; FLAP was only evaluated on LLaMA/Vicuna (no BatchNorm).
- No published head-to-head comparison of mean compensation vs BN recalibration for pruned CNNs was found, and no
  application of FLAP to CNNs with BatchNorm.
- Derivation: for a conv followed by BatchNorm, a constant c added to its output shifts the re-estimated mean by
  exactly c and leaves the variance unchanged, so BatchNorm subtracts it again. With full recalibration (statistics
  reset, cumulative average), compensation before recalibration is exactly cancelled. REPAIR (Jordan et al.,
  arXiv 2211.08403) states the same equivalence: with BatchNorm after every conv, repairing conv output mean and std is
  equivalent to resetting BatchNorm statistics.
- Exception in YOLO11: the Detect head's final convs have a bias and no BatchNorm; there compensation is the only
  mean correction.
- Evidence that recalibration matters without fine-tuning: EagleEye (arXiv 2007.02491); ASR reports ResNet-18 on
  CIFAR-10 at 2:4 sparsity 15.68% → 78.50% with BN recalibration alone. Mean compensation alone has been reported
  as unstable (LIAR, arXiv 2407.13331: on LLaMA-7B at 50%, zero-shot accuracy 49.63 vs 50.09 without it).
- Recommendation: compensation then recalibration (never the reverse); in practice only the head convs keep the
  compensation. A 4-arm check at 50% (none / compensation / recalibration / both) should show recalibration-only ≈
  both; a large gap would indicate a bug.

## Fine-tuning memory leak = BatchNorm momentum left at None (Phase H, 2026-11-30)
- Symptom: the overnight fine-tunes slowed from 1.7 to ~9 s/step and were killed by macOS (SIGKILL) after 3-4
  epochs. The training process grew ~45 MB of host memory (MALLOC_SMALL) per step; GPU memory stayed flat.
- Bisection (footprint per forward pass, batch 2): unpruned model in train mode 0, pruned student in eval mode 0,
  pruned student in train mode 44.8 MB, pruned student in train mode with BN momentum 0.03 restored 0.0 MB.
- Cause: `recalibrate_bn` set every BatchNorm's momentum to None (exact cumulative average over the calibration
  images) and never restored it. In train mode PyTorch then uses 1/num_batches_tracked as the update factor, a
  different value every step; on MPS this grows host memory each step (likely a new cached kernel/graph per value).
- It was also a training bug, not only a leak: with momentum None the running statistics during fine-tuning were
  a cumulative average over every batch since calibration, lagging far behind the changing weights.
- Fix: `recalibrate_bn` restores the original momentum (0.03); `finetune.py` sets it for older checkpoints.
  Zero-shot results (Phase G, ablations) are unaffected: momentum only matters in train mode.
- The fine-tunes were restarted from scratch with the fix (2026-11-30 11:55). Earlier partial runs are archived
  in results/yolo_prune/_killed_run1/ and _bnbug_run2/ (FLAP reached 0.858 at epoch 6 under the bug).
