#!/usr/bin/env bash
#
#SBATCH --job-name ma-extract
#SBATCH --output=res_extract.txt
#SBATCH --ntasks=1
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH -p minor

set -euo pipefail

REPO_DIR="$HOME/MA"
VENV_DIR="$REPO_DIR/venv"

# Create and activate venv on first run
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    pip install -U pip setuptools wheel
    # PyTorch from cu121 wheelhouse only (avoids latest cu130 from PyPI)
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    pip install -r "$REPO_DIR/requirements.txt"
else
    source "$VENV_DIR/bin/activate"
fi

cd "$REPO_DIR"

echo "=== Feature Extraction ==="
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Date: $(date)"

# Pass split as first positional arg, default to 'all'
SPLIT="${1:-all}"

python scripts/extract_features.py \
    --config configs/pilot.yaml \
    --split "$SPLIT"

echo "Done at $(date)"
