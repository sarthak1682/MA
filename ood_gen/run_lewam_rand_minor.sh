#!/bin/bash
#SBATCH --job-name=lewam_rand_min
#SBATCH --partition=minor
#SBATCH --qos=minor_student_prio
#SBATCH --exclude=worker-minor-3,worker-minor-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/lewam_rand_minor_%j.log

set -e
export STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage
export ANYGOAL_HOME=/nfs/data5/parikh/lewam_ood/anygoal_home
export LEWM_SOURCE_ROOT=/nfs/data5/parikh/lewam_ood/anygoal_home/sources/lewm
export HF_HOME=/nfs/data5/parikh/lewam_ood/hf_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:$HOME/.local/bin:$PATH

for task in pusht tworoom cube; do
    python /home/stud/parikh/MA/ood_gen/eval_lewam_planning.py --task "$task" --modes best_of_k_rand --seed 0 --num-episodes 150 --output-root /nfs/data5/parikh/lewam_ood/results/planning_n150
done
