#!/bin/bash
#SBATCH --job-name=test_train_min
#SBATCH --partition=minor
#SBATCH --qos=minor_student_prio
#SBATCH --nodelist=worker-minor-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/test_train_min_%j.log

set -e
export STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage
export HF_HOME=/nfs/data5/parikh/lewam_ood/hf_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:$HOME/.local/bin:$PATH

python /nfs/data5/parikh/lewam_ood/lewam/scripts/train_lewam.py --config-name gr     dataset_path=/nfs/data5/parikh/lewam_ood/storage/datasets/tworoom.h5     run_name=test_policy_tworoom     data.source=h5 data.load_in_ram=false     train.w_dyn=0.0 train.w_reg=0.0     train.steps_per_epoch=5 train.epochs=1
