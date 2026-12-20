#!/bin/bash
# Day-1 Go / No-Go Gate Launcher (~1 GPU-day on madeira)
# Directly implements the green Go/No-Go Gate box in FINAL_CONT_OOD_JEPA_PROGRAM.pdf:
#   - Row 0a (Single-Task Slow SVReg on Push-T)
#   - Row 0b (CWM 1-step Residual Reuse, 0-train on base LeWM Push-T)
#   - Row 2  (Joint Oracle, alpha=0.0 vs alpha=0.1) on:
#       * Track B Split B1 (Push-T + Avoid-T + Stack-T ==> PushT-Antigoal)
#       * Track B Split B2 (Push-T + Avoid-T + Antigoal ==> Stack-T)
#       * Gate 1 TwoRoom check (alpha=0.0 vs alpha=0.1 wall/static-target R^2)
#
# Usage:
#   bash /home/stud/parikh/MA/ood_gen/run_day1_gate.sh          # submits to major
#   PARTITION=minor bash /home/stud/parikh/MA/ood_gen/run_day1_gate.sh
#   DRY_RUN=1 bash /home/stud/parikh/MA/ood_gen/run_day1_gate.sh
set -euo pipefail

CODE_DIR=/home/stud/parikh/MA/ood_gen
PARTITION=${PARTITION:-major}
SEED=${SEED:-0}
DRY_RUN=${DRY_RUN:-0}

if [ "$PARTITION" = "major" ]; then
  SLURM_FLAGS=(-p major --qos=major_student --cpus-per-task=4 --mem=16G --time=08:00:00)
  EXTRA_ENV=(BATCH=48 EPOCHS=35 STEPS=500)
else
  SLURM_FLAGS=(-p minor --qos=minor_student_prio --exclude=worker-minor-3,worker-minor-4 --cpus-per-task=4 --mem=24G --time=09:00:00)
  EXTRA_ENV=(BATCH=18 EPOCHS=35 STEPS=500)
fi

submit_job() {
  local name="$1"
  shift
  # Use `env ... sbatch` WITHOUT --export=..., which triggers Slurm BatchFlag=2 (get-user-env) failures on madeira
  local cmd=(env "SEED=${SEED}" "${EXTRA_ENV[@]}" "$@" sbatch "${SLURM_FLAGS[@]}" --job-name="$name" "$CODE_DIR/run_tg_cell.sbatch")
  if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY] ${cmd[*]}"
  else
    echo "[SUBMIT] ${cmd[*]}"
    "${cmd[@]}"
  fi
}

echo "=== Day-1 Go/No-Go Gate (partition=$PARTITION seed=$SEED) ==="

# 1. Row 0b: CWM Residual Reuse (0-train on base LeWM Push-T; fastest ~10 min!)
submit_job "tg_B1_r0b_cwm" ROW=0b_cwm TRACK=B1 ALPHA=0.0

# 2. Row 0a: Single-Task Slow SVReg on Push-T (evaluated on all 4 Push-T tasks)
submit_job "tg_B1_r0a_slow" ROW=0a_slow_svreg TRACK=B1 ALPHA=0.1

# 3. Row 2 (Joint Oracle) on Split B1 (alpha=0.0 vs alpha=0.1)
submit_job "tg_B1_r2_a00" ROW=2_joint_tg TRACK=B1 ALPHA=0.0
submit_job "tg_B1_r2_a01" ROW=2_joint_tg TRACK=B1 ALPHA=0.1

# 4. Row 2 (Joint Oracle) on Split B2 (alpha=0.1; primary zero-shot Stack-T test)
submit_job "tg_B2_r2_a01" ROW=2_joint_tg TRACK=B2 ALPHA=0.1

# 5. Gate 1 TwoRoom static layout/target R^2 check (alpha=0.0 vs alpha=0.1)
submit_job "tg_2r_r2_a00" ROW=2_joint_tg TRACK=gate_tworoom ALPHA=0.0 EPOCHS=25 STEPS=500
submit_job "tg_2r_r2_a01" ROW=2_joint_tg TRACK=gate_tworoom ALPHA=0.1 EPOCHS=25 STEPS=500

echo "=== All 7 Day-1 Gate jobs queued ==="
