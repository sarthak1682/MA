#!/usr/bin/env bash
#
#SBATCH --job-name ma-sm-extract
#SBATCH --output=res_sm_extract.txt
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH -p major

# SurgMotion (V-JEPA2) clip-based feature extraction (Step 1).
#
# Defaults to the bigger-GPU `major` partition (one stud job at a time) since
# ViT-L on 64-frame 256px clips is memory-hungry. To use `minor` (1080Ti/2080,
# ~11 GB) instead, submit with `sbatch -p minor ...` and set
# features.surgmotion.batch_size: 1 in the config (still may OOM).
#
# Prereq: run slurm/setup_surgmotion.sh once (builds the venv + downloads weights).

set -euo pipefail

SM_ROOT=/nfs/data8/parikh
export SURGMOTION_REPO="$SM_ROOT/SurgMotion_repo"
VENV="$SM_ROOT/venvs/surgmotion"

if [ ! -d "$VENV" ]; then
    echo "venv not found at $VENV — run slurm/setup_surgmotion.sh first." >&2
    exit 1
fi
source "$VENV/bin/activate"

cd "$HOME/MA"

echo "=== SurgMotion Feature Extraction ==="
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo N/A)"
echo "Repo: $SURGMOTION_REPO"
echo "Date: $(date)"

SPLIT="${1:-all}"

python scripts/extract_surgmotion.py \
    --config configs/pilot.yaml \
    --split "$SPLIT"

echo "Done at $(date)"
