#!/usr/bin/env bash
# Train the text reader on a Linux GPU machine (MIT ORCD through the Compute Balancer, or any CUDA box).
#
#   bash experiments/ocr/remote_train.sh --width 256 --name full_v2 --epochs 10 --lr 2e-4
#
# Arguments go to experiments/ocr/train_reader.py. What it does, all cached in $FASTPARSE_HOME
# (default ~/fastparse-cache, on ORCD the shared home, so later jobs reuse it):
#   1. a Python 3.12 venv with only what training needs (torch with CUDA, easyocr, rapidfuzz, ...)
#   2. the line dataset from the team's private Hugging Face repo (ocr/reader_data/reader_train.tar,
#      uploaded with experiments/ocr/pack_reader_data.sh); needs a Hugging Face login on this machine:
#      ~/.cache/huggingface/token (once, from the Mac: see experiments/ocr/README_training.md)
#   3. EasyOCR's english_g2 weights (downloaded by easyocr on first use)
# Outputs: weights/ocr/reader/english_g2_<name>.{pth,json}, copied to $CB_OUTPUT_DIR when the Compute
# Balancer runs it and to $FASTPARSE_HOME/runs/.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
CACHE=${FASTPARSE_HOME:-$HOME/fastparse-cache}
DATA_REV=${READER_DATA_REV:-main}
mkdir -p "$CACHE/runs"

# --- 1. Python environment ------------------------------------------------------------------------
VENV=$CACHE/venv
if [ ! -x "$VENV/bin/python" ]; then
  # ORCD's system python3 is 3.6; uv brings its own Python 3.12
  if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
    # uv's standalone installer (astral.sh) puts one binary in ~/.local/bin; it brings its own Python 3.12
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  UV=$(command -v uv || echo "$HOME/.local/bin/uv")
  "$UV" venv --python 3.12 "$VENV"
  "$UV" pip install --python "$VENV/bin/python" torch torchvision "numpy==1.26.4" easyocr rapidfuzz \
    opencv-python-headless pillow huggingface_hub pandas
fi
PY=$VENV/bin/python
$PY - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF
[ -n "${SETUP_ONLY:-}" ] && { echo "environment ready: $VENV"; exit 0; }

# --- 2. dataset ---------------------------------------------------------------------------------------
DATA_DIR=$CACHE/reader_data/$DATA_REV
if [ ! -f "$DATA_DIR/.done" ]; then
  mkdir -p "$DATA_DIR"
  $PY - "$DATA_DIR" "$DATA_REV" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
sys.path.insert(0, ".")
from fastparse import paths
out, rev = sys.argv[1], sys.argv[2]
p = hf_hub_download(paths.TEAM_WEIGHTS_REPO, "ocr/reader_data/reader_train.tar", revision=rev, local_dir=out)
print("downloaded", p)
EOF
  tar -xf "$DATA_DIR/ocr/reader_data/reader_train.tar" -C "$DATA_DIR"
  rm "$DATA_DIR/ocr/reader_data/reader_train.tar"
  touch "$DATA_DIR/.done"
fi
mkdir -p data
[ -e data/reader_train ] || ln -s "$DATA_DIR/reader_train" data/reader_train
wc -l data/reader_train/*.jsonl data/reader_train/real/*.jsonl 2>/dev/null || true

# --- 3. train ----------------------------------------------------------------------------------------
export EASYOCR_MODULE_PATH=$CACHE/easyocr
$PY experiments/ocr/train_reader.py "$@"

NAME=$(python3 - "$@" <<'EOF'
import sys
a = sys.argv[1:]
print(a[a.index("--name") + 1] if "--name" in a else "w" + (a[a.index("--width") + 1] if "--width" in a else "128"))
EOF
)
for f in weights/ocr/reader/english_g2_${NAME}.pth weights/ocr/reader/english_g2_${NAME}.json; do
  [ -f "$f" ] || continue
  cp "$f" "$CACHE/runs/"
  [ -n "${CB_OUTPUT_DIR:-}" ] && cp "$f" "$CB_OUTPUT_DIR/"
done
echo "saved to $CACHE/runs/ ${CB_OUTPUT_DIR:+and $CB_OUTPUT_DIR}"
