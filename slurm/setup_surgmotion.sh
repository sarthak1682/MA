#!/usr/bin/env bash
#
#SBATCH --job-name ma-sm-setup
#SBATCH --output=res_sm_setup.txt
#SBATCH --ntasks=1
#SBATCH --time=2:00:00
#SBATCH -p minor

# One-time setup for SurgMotion feature extraction (CPU-only, no GPU):
#   1) build a dedicated venv on /nfs/data8 (keeps the big env off /home)
#   2) install CUDA 11.8 PyTorch + the minimal deps to run the V-JEPA2 ViT
#   3) download the gated SurgMotion checkpoint from HuggingFace (if missing;
#      only needed on a fresh machine — requires HF_TOKEN=hf_xxx in env)
#   4) CPU load-check: build the ViT + load the checkpoint (no forward pass)
#
# The actual forward-pass / GPU memory check happens during extraction
# (slurm/extract_surgmotion.sh), which you can run on the `major` partition.

set -euo pipefail

SM_ROOT=/nfs/data8/parikh
REPO=$SM_ROOT/SurgMotion_repo
VENV=$SM_ROOT/venvs/surgmotion
CKPT_DIR=$SM_ROOT/models/surgmotion
HF_REPO=CAIR-HKISI/SurgMotion
CKPT_FILE=SurgMotion-vitl.pt        # change to SurgMotion-vitg-xformer.pt for ViT-g

mkdir -p "$SM_ROOT/venvs" "$CKPT_DIR"

# 1) Clone the SurgMotion code if missing
if [ ! -d "$REPO/.git" ]; then
    git clone --depth 1 https://github.com/CAIR-HKISI/SurgMotion.git "$REPO"
fi

# 2) venv + deps (minimal set needed to run the ViT encoder forward)
if [ ! -f "$VENV/bin/pip" ]; then
    echo "Building venv ..."
    rm -rf "$VENV"
    # Some compute nodes lack ensurepip; fall back to --without-pip + get-pip.py
    if python3 -m venv "$VENV" 2>/dev/null; then
        echo "venv created (with pip)"
    else
        echo "ensurepip unavailable — bootstrapping pip manually"
        python3 -m venv --without-pip "$VENV"
        curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
        "$VENV/bin/python" /tmp/get-pip.py -q
        rm -f /tmp/get-pip.py
    fi
    source "$VENV/bin/activate"
    echo "Installing packages (this may take ~20 min) ..."
    pip install -U pip setuptools wheel -q
    # Install torch from cu121 wheelhouse ONLY (not PyPI, which resolves to cu130).
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 -q
    # Remaining packages from default PyPI.
    pip install numpy timm einops pillow pyyaml tqdm "huggingface_hub[cli]" -q
    echo "venv ready."
else
    source "$VENV/bin/activate"
    echo "venv already exists, skipping install."
fi

# 3) Download the gated checkpoint (only if missing; needs HF_TOKEN)
if [ ! -f "$CKPT_DIR/$CKPT_FILE" ]; then
    if [ -z "${HF_TOKEN:-}" ]; then
        echo "ERROR: HF_TOKEN not set. Provide it to download the checkpoint:"
        echo "  HF_TOKEN=hf_xxx sbatch -p minor slurm/setup_surgmotion.sh"
        exit 1
    fi
    huggingface-cli download "$HF_REPO" "$CKPT_FILE" \
        --local-dir "$CKPT_DIR" --token "$HF_TOKEN"
fi
ls -lh "$CKPT_DIR"

# 4) CPU load-check: build the ViT + load the checkpoint (no forward pass)
cd "$HOME/MA"
SURGMOTION_REPO="$REPO" SM_CKPT="$CKPT_DIR/$CKPT_FILE" python - <<'PY'
import os, sys
sys.path.insert(0, os.environ["SURGMOTION_REPO"])
from models.encoder import build_surgmotion_encoder
enc = build_surgmotion_encoder(
    checkpoint=os.environ["SM_CKPT"],
    repo_path=os.environ["SURGMOTION_REPO"],
)
print("LOAD OK  embed_dim =", enc.embed_dim, " tubelet =", enc.tubelet_size)
PY

echo "SurgMotion setup complete. Run extraction with:"
echo "  sbatch -p major slurm/extract_surgmotion.sh all"
