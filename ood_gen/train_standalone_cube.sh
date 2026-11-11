#!/bin/bash
#SBATCH --job-name=train_sp_cube
#SBATCH --partition=major
#SBATCH --qos=major_student
#SBATCH --nodelist=worker-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=12:00:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/train_sp_cube_%j.log

set -e
export STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage
export HF_HOME=/nfs/data5/parikh/lewam_ood/hf_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:$HOME/.local/bin:$PATH

python /nfs/data5/parikh/lewam_ood/lewam/scripts/train_lewam.py --config-name gr     dataset_path=/nfs/data5/parikh/lewam_ood/storage/datasets/cube_single_expert.h5     run_name=flow_policy_standalone_cube     data.source=h5 data.load_in_ram=false     train.w_dyn=0.0 train.w_reg=0.0     train.epochs=50 train.warmup_epochs=5     train.batch_size=128 train.lr=1.5e-4
