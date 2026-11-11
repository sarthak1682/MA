#!/bin/bash
#SBATCH --job-name=test_train
#SBATCH --partition=major
#SBATCH --qos=major_student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/test_train_%j.log

set -e
export STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage
export HF_HOME=/nfs/data5/parikh/lewam_ood/hf_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:/Users/sarthak/.local/bin:/Users/sarthak/.gemini/antigravity/bin:/Users/sarthak/.antigravity-ide/antigravity-ide/bin:/Users/sarthak/.antigravity/antigravity/bin:/Users/sarthak/.elan/bin:/Library/Frameworks/Python.framework/Versions/3.8/bin:/Library/Frameworks/Python.framework/Versions/3.9/bin:/opt/homebrew/bin:/opt/homebrew/sbin:/Library/Frameworks/Python.framework/Versions/3.12/bin:/usr/local/bin:/System/Cryptexes/App/usr/bin:/usr/bin:/bin:/usr/sbin:/sbin:/var/run/com.apple.security.cryptexd/codex.system/bootstrap/usr/local/bin:/var/run/com.apple.security.cryptexd/codex.system/bootstrap/usr/bin:/var/run/com.apple.security.cryptexd/codex.system/bootstrap/usr/appleinternal/bin:/pkg/env/global/bin:/Library/TeX/texbin

python /nfs/data5/parikh/lewam_ood/lewam/scripts/train_lewam.py --config-name gr     dataset_path=/nfs/data5/parikh/lewam_ood/storage/datasets/tworoom.h5     run_name=test_policy_tworoom     data.source=h5 data.load_in_ram=false     train.w_dyn=0.0 train.w_reg=0.0     train.steps_per_epoch=5 train.epochs=1
