#!/bin/bash
#SBATCH --job-name=lewam_rcube
#SBATCH --partition=minor
#SBATCH --qos=minor_student_prio
#SBATCH --nodelist=worker-minor-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=26G
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/lewam_rand_cube_%j.log

set -e
export STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage
export ANYGOAL_HOME=/nfs/data5/parikh/lewam_ood/anygoal_home
export LEWM_SOURCE_ROOT=/nfs/data5/parikh/lewam_ood/anygoal_home/sources/lewm
export HF_HOME=/nfs/data5/parikh/lewam_ood/hf_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:$HOME/.local/bin:$PATH

python /home/stud/parikh/MA/ood_gen/eval_lewam_planning.py --task cube --modes best_of_k_rand --seed 0 --num-episodes 150 --output-root /nfs/data5/parikh/lewam_ood/results/planning_n150
