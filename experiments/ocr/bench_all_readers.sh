#!/usr/bin/env bash
# Every reader we have: ONNX export + INT8 for the v2 models, accuracy on real val (true text, FP32 + INT8),
# then CPU timing on the test split against the baseline's readings (--labels baseline, never true labels).
# Sequential, so timings don't compete for the CPU.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python; R=weights/ocr/reader; LOG=data/reader_train/runs/bench
mkdir -p $LOG
step() { local n=$1; shift; echo "STEP $n start $(date +%H:%M)"
  if "$@" > $LOG/$n.log 2>&1; then echo "STEP $n ok $(date +%H:%M)"; else echo "STEP $n FAILED $(date +%H:%M)"; fi; }

for m in full_v2 p50_v2; do
  step export_$m $PY experiments/ocr/export_reader_onnx.py --weights $R/english_g2_$m.pth
  step int8_$m $PY experiments/ocr/quantize_reader_onnx.py --fp32 $R/english_g2_${m}_fp32.onnx --calib-split real --variants both
done

step val_pth $PY experiments/ocr/eval_real_val.py $R/archive/english_g2_p25.pth $R/archive/english_g2_p50.pth
ONNX=""; for m in fp32 both_int8 p25_fp32 p25_both_int8 p50_fp32 p50_both_int8 p50_r5_fp32 full_v2_fp32 full_v2_both_int8 p50_v2_fp32 p50_v2_both_int8; do
  ONNX="$ONNX $R/english_g2_$m.onnx"; done
step val_onnx $PY experiments/ocr/eval_real_val.py $ONNX

bench() { PYTHONPATH=$PWD $PY -m fastparse.eval.ocr_bench --split test --labels baseline --boxes cache "$@"; }
step speed_easyocr bench --reader easyocr
for m in fp32 both_int8 p25_fp32 p25_both_int8 p50_fp32 p50_both_int8 p50_r5_fp32 p50_r5_both_int8 full_v2_fp32 full_v2_both_int8 p50_v2_fp32 p50_v2_both_int8; do
  step speed_$m bench --reader easyocr_onnx:model=$m
done
echo "STEP all done $(date +%H:%M)"
