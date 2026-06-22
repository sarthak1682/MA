#!/usr/bin/env bash
#
#SBATCH --job-name ma-train
#SBATCH --output=res_train.txt
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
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

echo "=== Step 2: Future Latent Forecasting ==="
echo "Node:  $(hostname)"
echo "GPU:   $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Date:  $(date)"

# Override via: sbatch --export=ALL,PREDICTOR=mlp,HORIZON=10 slurm/train.sh
PREDICTOR="${PREDICTOR:-all}"
HORIZON="${HORIZON:-0}"    # 0 = run all horizons from config

python scripts/train.py \
    --config    configs/pilot.yaml \
    --predictor "$PREDICTOR" \
    --horizon   "$HORIZON"

echo "Done at $(date)"
