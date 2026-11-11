#!/bin/bash
#SBATCH --job-name=ood_gen_n150
#SBATCH --partition=major
#SBATCH --qos=major_student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/ood_gen_n150_%j.log

set -e
export STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage
export ANYGOAL_HOME=/nfs/data5/parikh/lewam_ood/anygoal_home
export LEWM_SOURCE_ROOT=/nfs/data5/parikh/lewam_ood/anygoal_home/sources/lewm
export HF_HOME=/nfs/data5/parikh/lewam_ood/hf_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:$HOME/.local/bin:$PATH

OVERWRITE_FLAG=""
if [ "$1" == "--overwrite" ]; then
    OVERWRITE_FLAG="--overwrite"
    echo ">>> Running with --overwrite: will re-evaluate ALL episodes and tasks from scratch!"
fi

CODE_DIR=/home/stud/parikh/MA/ood_gen
RESULTS_LEWM=/nfs/data5/parikh/lewam_ood/results/planning_lewm_with_policy_n150
RESULTS_LEWAM=/nfs/data5/parikh/lewam_ood/results/planning_n150
mkdir -p "$RESULTS_LEWM" "$RESULTS_LEWAM" /nfs/data5/parikh/lewam_ood/logs

echo "=== Running N=150 Action Ablation Experiments on $(hostname) ==="
nvidia-smi

ID_TASKS="pusht tworoom cube"
OOD_TASKS="avoidt stackt pusht_antigoal tworoom_route cube_hop cube_diagonal"
ALL_TASKS="$ID_TASKS $OOD_TASKS"
MODES="policy best_of_k cem_policy cem_zero grad"
SEEDS="0"
NUM_EPISODES=150

# -------------------------------------------------------------
# Stage 1: LeWM + Policy Evaluation (N=150)
# -------------------------------------------------------------
echo "=========================================================="
echo " Stage 1: LeWM + Policy Evaluation (N=150 per task/mode)"
echo "=========================================================="
for seed in $SEEDS; do
    echo ">>> Starting LeWM Seed $seed (N=$NUM_EPISODES) ..."
    for task in $ALL_TASKS; do
        echo ">>> [LeWM + Policy] Task: $task | Seed: $seed | N: $NUM_EPISODES | Modes: $MODES"
        python $CODE_DIR/eval_lewm_with_policy.py \
            --task "$task" \
            --modes $MODES \
            --seed $seed \
            --num-episodes $NUM_EPISODES \
            --output-root $RESULTS_LEWM \
            $OVERWRITE_FLAG
    done
done

# -------------------------------------------------------------
# Stage 2: LeWAM Evaluation (N=150)
# -------------------------------------------------------------
echo "=========================================================="
echo " Stage 2: LeWAM Native Evaluation (N=150 per task/mode)"
echo "=========================================================="
for seed in $SEEDS; do
    echo ">>> Starting LeWAM Seed $seed (N=$NUM_EPISODES) ..."
    for task in $ALL_TASKS; do
        echo ">>> [LeWAM Native] Task: $task | Seed: $seed | N: $NUM_EPISODES | Modes: $MODES"
        python $CODE_DIR/eval_lewam_planning.py \
            --task "$task" \
            --modes $MODES \
            --seed $seed \
            --num-episodes $NUM_EPISODES \
            --output-root $RESULTS_LEWAM \
            $OVERWRITE_FLAG
    done
done

# -------------------------------------------------------------
# Stage 3: Regenerate Plots with N=150 95% CIs
# -------------------------------------------------------------
echo "=========================================================="
echo " Stage 3: Generating Publication Plots with N=150 95% CIs"
echo "=========================================================="
python $CODE_DIR/plot_comparison.py

echo "=== All N=150 Experiments and Plots Complete! ==="
