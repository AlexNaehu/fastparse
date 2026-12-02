# YOLO-prune: structured channel pruning of OmniParser V2's detector

Hunter's part of FastParse. OmniParser V2's YOLO11-m detector (1280 px, one class) is pruned to 50% fewer FLOPs
with structured channel pruning, recovered by distilling the unpruned model's outputs, and quantized to INT8 with
ONNX Runtime. Target: CPU latency at unchanged parsing quality.

- **Plan, decisions and every result:** `PLAN.md` (§13 "Results so far", phases A–J).
- **Write-up material (findings, bugs, literature):** `FINDINGS.md`.
- **Pipeline:** `fastparse-eval --pipeline yolo_prune` (finalist) and `--pipeline omniparser_v2_onnx` (the
  unpruned detector in ONNX Runtime FP32, to separate the runtime switch from pruning + INT8).
  Weights: `python scripts/fetch_weights.py yolo_prune`.

## Result (finalist: Wanda-sp 50%, fine-tuned, INT8)

Apple M5 Pro CPU, detector stage only, median over the 50-screen timing set; fidelity = mAP@0.5 against the
unpruned model's deployed boxes on 555 held-out screens; gold = the team's 150-screen labeled test split.

| Detector | CPU ms | Fidelity | Gold mAP@0.5 | Gold mAP@0.5:0.95 (maxDets 1000) |
|---|---|---|---|---|
| YOLO11-m, PyTorch FP32 (baseline) | 220.8 | 1.000 | 0.523 | 0.273 |
| YOLO11-m, ONNX Runtime FP32 | 134.0 | 1.000 | 0.523 | 0.273 |
| **Wanda-sp 50% + distillation, ONNX Runtime INT8** | **78.5** | 0.878 | 0.574 | 0.316 |

The finalist's gold gain over the baseline is +0.050 mAP@0.5 (paired bootstrap 95% CI [+0.032, +0.063], 300
resamples of the test screens). All eight pre-committed models are in PLAN.md §13 Phase J.

## Reproduce

```bash
.venv/bin/pip install -r experiments/YOLO-prune/requirements.txt
python experiments/YOLO-prune/build_data.py <stage>     # B: training pool, held-out, calibration lists
python experiments/YOLO-prune/evaluate.py sanity        # D: fidelity harness self-checks
python experiments/YOLO-prune/sweep.py                  # G: zero-shot sweep (prunes, recalibrates BN, scores)
bash   experiments/YOLO-prune/run_finetunes.sh 50       # H: output distillation, ~2 h per model on an M5 Pro
python experiments/YOLO-prune/quantize.py all           # I: ONNX export, INT8 PTQ, fidelity + latency
python experiments/YOLO-prune/gold_bootstrap.py         # J: gold metrics with paired bootstrap
python experiments/YOLO-prune/m2_detector_bench.py --fetch  # poster table: every detector's CPU latency + gold
                                                        #   mAP on one machine (team reference: M2 Pro)
```

Files: `common.py` (data lists, fidelity, timing), `prune.py` (DepGraph groups, magnitude / Wanda-sp / FLAP
scores, FLOP-targeted pruning, BN recalibration), `finetune.py` (distillation), `quantize.py` (ONNX + PTQ),
`evaluate.py` (fidelity / timing / gold), `fastparse/components/pruned_yolo.py` (split-free C2f so pruned
checkpoints load). Data lists live in `data/`; images are local (`data/screens/yolo_prune/`, not in git).
