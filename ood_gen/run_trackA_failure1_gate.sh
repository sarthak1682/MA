#!/bin/bash
# Track A Failure-I Gate Launcher (TwoRoom + Push-T + Cube)
# Decisive test of whether batch-pooled regularization (Row 1: LeWM / Slow SVReg) suffers
# multi-domain static collapse (eta_dyn -> 0) compared to per-task Safeguarded EC-SVReg (Row 2).
#
# Defaults to SKIP_EVAL=1 (train + all 4 diagnostics on tworoom, pusht, cube) so each job fits
# cleanly in a single 8h major slot; pass SKIP_EVAL=0 to also run full closed-loop planning.
#
# Usage:
#   DRY_RUN=1 bash /home/stud/parikh/MA/ood_gen/run_trackA_failure1_gate.sh
#   bash /home/stud/parikh/MA/ood_gen/run_trackA_failure1_gate.sh
#   INCLUDE_ABLATION=1 bash /home/stud/parikh/MA/ood_gen/run_trackA_failure1_gate.sh
set -euo pipefail

CODE_DIR=/home/stud/parikh/MA/ood_gen
PARTITION=${PARTITION:-major}
SEED=${SEED:-0}
DRY_RUN=${DRY_RUN:-0}
SKIP_EVAL=${SKIP_EVAL:-1}
INCLUDE_ABLATION=${INCLUDE_ABLATION:-0}
EVAL_TASKS_OVERRIDE=${EVAL_TASKS_OVERRIDE:-"tworoom pusht cube"}

if [ "$PARTITION" = "major" ]; then
  SLURM_FLAGS=(-p major --qos=major_student --cpus-per-task=4 --mem=24G --time=08:00:00)
  EXTRA_ENV=(BATCH=48 EPOCHS=30 STEPS=500)
else
  SLURM_FLAGS=(-p minor --qos=minor_student_prio --exclude=worker-minor-3,worker-minor-4 --cpus-per-task=4 --mem=24G --time=09:00:00)
  EXTRA_ENV=(BATCH=18 EPOCHS=30 STEPS=500)
fi

submit_job() {
  local name="$1"
  shift
  local cmd=(
    env
    "SEED=${SEED}"
    "SKIP_EVAL=${SKIP_EVAL}"
    "EVAL_TASKS_OVERRIDE=${EVAL_TASKS_OVERRIDE}"
    "${EXTRA_ENV[@]}"
    "$@"
    sbatch "${SLURM_FLAGS[@]}" --job-name="$name" "$CODE_DIR/run_tg_cell.sbatch"
  )
  if [ "$DRY_RUN" = "1" ]; then
    printf "[DRY]"; printf " %q" "${cmd[@]}"; echo
  else
    echo "[SUBMIT] ${cmd[*]}"
    "${cmd[@]}"
  fi
}

echo "=== Track A Failure-I Gate (partition=$PARTITION seed=$SEED skip_eval=$SKIP_EVAL) ==="

# Row 1a: Joint LeWM (pooled SIGReg — tests Failure I)
submit_job "tg_A_r1_lewm" ROW=1_joint_lewm TRACK=A ALPHA=0.0 JOINT_REG_SCOPE=pooled

# Row 1b: Joint Slow SVReg (pooled Slow SVReg — tests Failure I)
submit_job "tg_A_r1_slow" ROW=1_joint_slow_svreg TRACK=A ALPHA=0.1 JOINT_REG_SCOPE=pooled

# Row 2: Joint Gated Tangent + Safeguarded EC-SVReg (per-task floor, alpha=0.1)
submit_job "tg_A_r2_a01" ROW=2_joint_tg TRACK=A ALPHA=0.1 JOINT_REG_SCOPE=per_task

if [ "$INCLUDE_ABLATION" = "1" ]; then
  # Optional ablation: Row 2 with pooled EC-SVReg to isolate per-task vs pooled loophole on Track A
  submit_job "tg_A_r2_a01_pool" ROW=2_joint_tg TRACK=A ALPHA=0.1 JOINT_REG_SCOPE=pooled TAG_SUFFIX=_pooled
fi

echo "=== Done ==="
