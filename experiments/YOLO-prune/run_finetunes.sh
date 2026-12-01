#!/usr/bin/env bash
# Phase H: fine-tune the zero-shot models at one FLOP target, one after another
# (a failure does not stop the rest). A run killed by macOS is resumed from its last finished epoch (up to 4 failures).
#   bash experiments/YOLO-prune/run_finetunes.sh 50      # target in percent fewer FLOPs (default 50)
# Logs: results/yolo_prune/finetune_<name>.log (stdout) and .jsonl (per-epoch metrics).
cd "$(dirname "$0")/../.."
CUT="${1:-50}"
for student in "flap_${CUT}_comp" "wanda_sp_${CUT}" "magnitude_${CUT}"; do
  fails=0
  while :; do
    echo "=== $(date '+%F %T') start ${student}_ft"
    .venv/bin/python -u experiments/YOLO-prune/finetune.py \
        --student "weights/yolo_prune/${student}/model.pt" --name "${student}_ft" --epochs 10 --batch 8 --workers 8 \
        --resume >> "results/yolo_prune/finetune_${student}_ft.log" 2>&1
    rc=$?
    echo "=== $(date '+%F %T') end ${student}_ft (exit ${rc})"
    [ "$rc" -eq 0 ] && break
    [ "$rc" -eq 3 ] && continue
    fails=$((fails + 1)); [ "$fails" -ge 4 ] && break
  done
done
