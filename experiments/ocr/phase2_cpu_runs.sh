#!/usr/bin/env bash
# Phase 2 OCR runs on CPU, scored against the baseline's own output (--labels baseline), never the hand
# labels: CER and text_recall are agreement with CRAFT + EasyOCR, not accuracy.
# Runs one after another so timings don't compete for the CPU. Results land in results/ocr_bench/.
#
#   bash experiments/ocr/phase2_cpu_runs.sh dev  2>&1 | tee results/ocr_bench/phase2_cpu_runs_dev.log
#   TIME_BASELINE=0 bash experiments/ocr/phase2_cpu_runs.sh test 2>&1 | tee results/ocr_bench/phase2_cpu_runs_test.log
#
# TIME_BASELINE=0 skips the timed CRAFT run (~100 min on test); its timing is in
# craft__easyocr_cpu_20261129-191348.json, same 150 screens and machine.
# Finder runs keep the baseline FP32 reader so the finder is the only thing that changes.
# Reader runs read the cached baseline CRAFT boxes so the finder's time is left out.
set -euo pipefail
cd "$(dirname "$0")/../.."
SPLIT=${1:-dev}
bench() { .venv/bin/fastparse-ocr-bench --split "$SPLIT" --labels baseline "$@"; }

# Baseline, timed (agreement with itself should be exact: CER 0, text_recall 1).
if [ "${TIME_BASELINE:-1}" = 1 ]; then
  bench --finder craft --reader easyocr
fi

# Reader: FP32 vs dynamic INT8 (qnnpack makes INT8 actually apply on ARM; plain "easyocr" stays FP32 on a Mac),
# and larger batches (EasyOCR reads one line at a time by default).
bench --boxes cache --finder craft --reader easyocr
bench --boxes cache --finder craft --reader easyocr:qnnpack=True
for bs in 16 64; do
  bench --boxes cache --finder craft --reader easyocr:batch_size=$bs
done

# Finder: Paddle's DB finder in place of CRAFT.
bench --finder paddle_db --reader easyocr

# Finder: lower CRAFT input resolution (long side capped at canvas_size; default 2560).
for size in 1280 960 640; do
  bench --finder craft:canvas_size=$size --reader easyocr
done

# No text finder: read the icon detector's boxes.
bench --finder yolo --reader easyocr

# --- Reader work (2026-12-01). All read the cached baseline CRAFT boxes, so only the reader changes.
# The ONNX readers need weights/ocr/reader/: `python scripts/fetch_weights.py ocr/reader` (or build them with
# export_reader_onnx.py / quantize_reader_onnx.py / train_reader.py, see the README).
bench --boxes cache --finder craft --reader easyocr_fast                          # batched, identical text
bench --boxes cache --finder craft --reader easyocr_onnx:model=fp32               # ONNX Runtime FP32 (not on HF: export_reader_onnx.py)
bench --boxes cache --finder craft --reader easyocr_onnx:model=both_int8          # INT8 convs + LSTM
bench --boxes cache --finder craft --reader easyocr_onnx:model=p50_r5_both_int8   # 50% pruned + distilled, INT8
