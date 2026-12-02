#!/usr/bin/env bash
# Reader v2 end to end on the Mac (MPS): real training lines -> full-size retrain -> pruned students -> val scores.
# Unattended; each step logs to data/reader_train/runs/<step>.log, and "STEP <name> ok|FAILED" lines go to stdout.
#
#   nohup bash experiments/ocr/train_v2_mac.sh >> data/reader_train/runs/chain.log 2>&1 &
#   STEPS="p25_v2 eval" bash experiments/ocr/train_v2_mac.sh       # only some steps
#
# Needs the real-line captures (build_real_lines.py capture train|val, then lines val + checks) and the synthetic
# lines (build_line_dataset.py synth / synth2 / desktop). The Colab notebook train_reader_colab.ipynb runs the
# same recipe on an A100.
#
# What the 2026-12-02 runs used: full_v2 stopped after 8 of 10 epochs (real-val CER flat after epoch 3; the
# epoch-3 checkpoint was kept), p50_v2 6 epochs, p25_v2 10 epochs.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
LOG=data/reader_train/runs
R=weights/ocr/reader
STEPS=${STEPS:-"lines full_v2 p50_v2 p25_v2 eval"}
mkdir -p "$LOG"
step() {  # step <name> <command...>
  local name=$1; shift
  echo "STEP $name start $(date +%H:%M)"
  if "$@" > "$LOG/$name.log" 2>&1; then echo "STEP $name ok $(date +%H:%M)"
  else echo "STEP $name FAILED $(date +%H:%M) (see $LOG/$name.log)"; return 1; fi
}
want() { [[ " $STEPS " == *" $1 "* ]]; }

# 1. cut the real training lines from the captured pages (CRAFT on the GPU, CPU fallback)
if want lines; then
  step lines_train $PY experiments/ocr/build_real_lines.py lines train --device mps \
    || step lines_train_cpu $PY experiments/ocr/build_real_lines.py lines train --device cpu || exit 1
fi
# 2. full-size reader retrained on exact labels with the extra characters (incl. the degree sign)
if want full_v2; then
  step full_v2 $PY experiments/ocr/train_reader.py --width 256 --name full_v2 --epochs 10 --lr 2e-4 || exit 1
fi
# 3. pruned students distilled from it: 50% of channels (0.96M params) and 25% (2.14M params)
if want p50_v2; then
  step p50_v2 $PY experiments/ocr/train_reader.py --width 128 --name p50_v2 --epochs 6 \
    --teacher $R/english_g2_full_v2.pth || exit 1
fi
if want p25_v2; then
  step p25_v2 $PY experiments/ocr/train_reader.py --width 192 --name p25_v2 --epochs 10 --lr 5e-4 \
    --teacher $R/english_g2_full_v2.pth || exit 1
fi
# 4. scores on the real validation lines (true text)
if want eval; then
  step eval $PY experiments/ocr/eval_real_val.py english_g2 p50_r5 full_v2 p50_v2 p25_v2
fi
echo "STEP all done $(date +%H:%M)"
