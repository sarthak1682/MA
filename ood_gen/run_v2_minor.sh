#!/bin/bash
#SBATCH --job-name=lewm_v2_min
#SBATCH --partition=minor
#SBATCH --qos=minor_student_prio
#SBATCH --exclude=worker-minor-3,worker-minor-4,worker-minor-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/lewm_v2_minor_%j.log

set -e
export STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage
export ANYGOAL_HOME=/nfs/data5/parikh/lewam_ood/anygoal_home
export LEWM_SOURCE_ROOT=/nfs/data5/parikh/lewam_ood/anygoal_home/sources/lewm
export HF_HOME=/nfs/data5/parikh/lewam_ood/hf_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:$HOME/.local/bin:$PATH

CODE_DIR=/home/stud/parikh/MA/ood_gen
OUT_DIR=/nfs/data5/parikh/lewam_ood/results/planning_lewm_with_policy_v2_n150
mkdir -p "$OUT_DIR" /nfs/data5/parikh/lewam_ood/logs

for task in pusht tworoom cube; do
    python $CODE_DIR/eval_lewm_with_policy_v2.py --task "$task" --modes best_of_k cem_policy cem_zero grad best_of_k_rand --seed 0 --num-episodes 150 --output-root "$OUT_DIR"
done
