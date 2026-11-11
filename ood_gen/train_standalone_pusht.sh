#!/bin/bash
#SBATCH --job-name=train_sp_pusht
#SBATCH --partition=minor
#SBATCH --qos=minor_student_prio
#SBATCH --nodelist=worker-minor-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/train_sp_pusht_%j.log

set -e
export STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage
export HF_HOME=/nfs/data5/parikh/lewam_ood/hf_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:$HOME/.local/bin:$PATH

python /nfs/data5/parikh/lewam_ood/lewam/scripts/train_lewam.py --config-name gr     dataset_path=/nfs/data5/parikh/lewam_ood/storage/datasets/pusht_expert_train.h5     run_name=flow_policy_standalone_pusht     data.source=h5 data.load_in_ram=false     train.w_dyn=0.0 train.w_reg=0.0     train.encoder_checkpoint_chunks=2     train.epochs=50 train.warmup_epochs=5     train.batch_size=64 train.lr=1.5e-4
