#!/usr/bin/env bash
# One tar with everything experiments/ocr/train_reader_colab.ipynb needs, for upload to Google Drive:
# the working-tree code (tracked + new experiment scripts, uncommitted edits included), the training
# lines (data/reader_train, no screenshots), EasyOCR's english_g2 weights and the Mac's full_v2 checkpoint.
#
#   bash experiments/ocr/pack_colab_bundle.sh               # -> data/reader_train/fastparse_reader_bundle.tar
#   bash experiments/ocr/pack_colab_bundle.sh --code-only   # -> data/reader_train/fastparse_code.tar (code only)
#
# Upload the tar to MyDrive/fastparse/ (drive.google.com -> New -> File upload).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=data/reader_train/fastparse_reader_bundle.tar
if [ "${1:-}" = "--code-only" ]; then  # code changes only: a few MB, unpacked over the full bundle on Colab
  OUT=data/reader_train/fastparse_code.tar
  { git ls-files; git ls-files --others --exclude-standard -- experiments/ocr data/*.tsv; } | grep -v __pycache__ | grep -E "\.(py|sh|js|toml|txt|cfg|json|tsv)$" | grep -vE "^(results|data/screens)/" \
    | sort -u | COPYFILE_DISABLE=1 tar -cf "$OUT" -T -
  ls -lh "$OUT"; exit 0
fi
LIST=$(mktemp)
{
  git ls-files
  git ls-files --others --exclude-standard -- experiments/ocr data/*.tsv
  (cd . && ls -d data/reader_train/*.jsonl data/reader_train/lines data/reader_train/real/*.jsonl data/reader_train/real/lines)
  ls weights/ocr/reader/english_g2_full_v2.pth 2>/dev/null || true
} | grep -v '__pycache__' | sort -u > "$LIST"
mkdir -p data/reader_train/_easyocr && cp ~/.EasyOCR/model/english_g2.pth data/reader_train/_easyocr/
echo data/reader_train/_easyocr/english_g2.pth >> "$LIST"
echo "packing $(wc -l < "$LIST" | tr -d ' ') paths"
COPYFILE_DISABLE=1 tar -cf "$OUT" -T "$LIST"
rm "$LIST"
ls -lh "$OUT"
