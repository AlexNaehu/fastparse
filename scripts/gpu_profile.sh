#!/usr/bin/env bash
# Baseline speed profile on a CUDA GPU (ORCD Engaging via the Compute Balancer, or any Linux GPU machine).
#   bash scripts/gpu_profile.sh [pipeline] [split]
# Results go to $CB_OUTPUT_DIR when run by the Compute Balancer, else results/gpu/.
set -euo pipefail
cd "$(dirname "$0")/.."
PIPELINE="${1:-omniparser_v2}"
SPLIT="${2:-dev}"
OUT="${CB_OUTPUT_DIR:-results/gpu}"

command -v uv >/dev/null || python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python scripts/setup_third_party.py
.venv/bin/python scripts/fetch_weights.py || echo "no team weights fetched (TEAM_WEIGHTS_REPO unset or no access)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
.venv/bin/fastparse-eval --pipeline "$PIPELINE" --device cuda --split "$SPLIT" --tasks speed --out "$OUT"
