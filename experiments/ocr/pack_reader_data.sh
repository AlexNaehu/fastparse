#!/usr/bin/env bash
# Pack data/reader_train/ (line crops + jsonl, no screenshots) and upload it to the team's private
# Hugging Face repo as ocr/reader_data/reader_train.tar, for experiments/ocr/remote_train.sh (ORCD) and
# experiments/ocr/train_reader_colab.ipynb (Colab). Needs `hf auth login` on this machine.
#
#   bash experiments/ocr/pack_reader_data.sh            # pack + upload
#   bash experiments/ocr/pack_reader_data.sh --no-upload
#
# Prints the commit hash of the upload; pass it to remote jobs as READER_DATA_REV so a run uses exactly
# this dataset.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${TMPDIR:-/tmp}/reader_train.tar
FILES=$(cd data && ls -d reader_train/*.jsonl reader_train/lines reader_train/real/*.jsonl reader_train/real/lines 2>/dev/null)
# (real/screens, CRAFT caches, check sheets and logs stay on the Mac)
echo "packing: $(echo $FILES)"
# COPYFILE_DISABLE: no macOS ._ resource files in the archive
COPYFILE_DISABLE=1 tar -cf "$OUT" -C data $FILES
ls -lh "$OUT"
[ "${1:-}" = "--no-upload" ] && exit 0
REPO_ID=$(.venv/bin/python -c "from fastparse import paths; print(paths.TEAM_WEIGHTS_REPO)")
.venv/bin/hf upload "$REPO_ID" "$OUT" ocr/reader_data/reader_train.tar \
  --commit-message "OCR reader training lines (data/reader_train)"
