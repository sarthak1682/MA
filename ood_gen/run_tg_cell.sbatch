#!/bin/bash
#SBATCH --job-name=tg_cell
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/tg_cell_%x_%j.log
#
# Runs a single TG-JEPA experiment cell (train + AnyGoal N=150 planning eval + 4 diagnostics).
# Usage (use `env ... sbatch` WITHOUT `--export=`, which triggers BatchFlag=2 failures on madeira):
#   env ROW=2_joint_tg TRACK=B1 ALPHA=0.1 SEED=0 \
#     sbatch -p major --qos=major_student --job-name=tg_B1_r2_a01 run_tg_cell.sbatch
#   env ROW=0b_cwm TRACK=B1 SEED=0 \
#     sbatch -p minor --qos=minor_student_prio --exclude=worker-minor-3,worker-minor-4 --job-name=tg_B1_r0b run_tg_cell.sbatch
set -euo pipefail

ROW=${ROW:?set ROW (0a_lewm, 0a_slow_svreg, 0b_cwm, 1_joint_lewm, 1_joint_slow_svreg, 2_joint_tg, 3_seq_finetune, 4_seq_er, 5_tg_jepa_unif, 5_tg_jepa_surprise)}
TRACK=${TRACK:-B1}
ALPHA=${ALPHA:-0.1}
SEED=${SEED:-0}
EPOCHS=${EPOCHS:-40}
SMALL_EPOCHS=${SMALL_EPOCHS:-25}
STEPS=${STEPS:-1000}
BATCH=${BATCH:-48}
REPLAY_CAP=${REPLAY_CAP:-2048}
ANCHOR_BUDGET=${ANCHOR_BUDGET:-}
W_REG=${W_REG:-0.05}
W_SMOOTH=${W_SMOOTH:-}
JOINT_REG_SCOPE=${JOINT_REG_SCOPE:-auto}
EVAL_TASKS_OVERRIDE=${EVAL_TASKS_OVERRIDE:-}
GAMMA=${GAMMA:-}
N_EP=${N_EP:-150}
MODES=${MODES:-"cem_zero best_of_k cem_policy grad"}
SKIP_EVAL=${SKIP_EVAL:-0}
SKIP_DIAG=${SKIP_DIAG:-0}
CF_STATES=${CF_STATES:-48}
INIT_CKPT=${INIT_CKPT:-}
EVAL_ONLY_CKPT=${EVAL_ONLY_CKPT:-}
TAG_SUFFIX=${TAG_SUFFIX:-}

CODE_DIR=/home/stud/parikh/MA/ood_gen
CKPT_ROOT=${CKPT_ROOT:-/nfs/data5/parikh/lewam_ood/storage/checkpoints/tg_jepa}
RES_ROOT=${RES_ROOT:-/nfs/data5/parikh/lewam_ood/results/tg_jepa}

export STABLEWM_HOME=${STABLEWM_HOME:-/nfs/data5/parikh/lewam_ood/storage}
export ANYGOAL_HOME=${ANYGOAL_HOME:-/nfs/data5/parikh/lewam_ood/anygoal_home}
export LEWM_SOURCE_ROOT=${LEWM_SOURCE_ROOT:-/nfs/data5/parikh/lewam_ood/anygoal_home/sources/lewm}
export HF_HOME=${HF_HOME:-/nfs/data5/parikh/lewam_ood/hf_cache}
export HDF5_USE_FILE_LOCKING=FALSE
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export HOME=${HOME:-/home/stud/parikh}
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:${HOME}/.local/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}

mkdir -p "$CKPT_ROOT" "$RES_ROOT" /nfs/data5/parikh/lewam_ood/logs

TAG="${TRACK}_${ROW}_a${ALPHA}_s${SEED}${TAG_SUFFIX}"
if [ -n "$ANCHOR_BUDGET" ]; then
  TAG="${TAG}_M${REPLAY_CAP}_anc${ANCHOR_BUDGET}"
fi
OUT_CKPT_DIR="$CKPT_ROOT/$TAG"
OUT_PLAN_DIR="$RES_ROOT/planning/$TAG"
OUT_DIAG_DIR="$RES_ROOT/diagnostics/$TAG"

echo "[tg_cell] TAG=$TAG host=$(hostname) CUDA=${CUDA_VISIBLE_DEVICES:-} date=$(date -Is)"

eval_tasks_for_track() {
  case "$1" in
    B1|B2) echo "pusht avoidt stackt pusht_antigoal" ;;
    B_cube) echo "cube cube_hop cube_diagonal" ;;
    A) echo "tworoom tworoom_route pusht avoidt stackt pusht_antigoal cube cube_hop cube_diagonal" ;;
    gate_tworoom) echo "tworoom tworoom_route" ;;
    *) echo "Unknown track: $1" >&2; exit 1 ;;
  esac
}

# shellcheck disable=SC2207
if [ -n "$EVAL_TASKS_OVERRIDE" ]; then
  EVAL_TASKS=($EVAL_TASKS_OVERRIDE)
else
  EVAL_TASKS=($(eval_tasks_for_track "$TRACK"))
fi

# Row 0b: CWM 1-step residual reuse (0-train on base pretrained LeWM checkpoint or optional BASE_CKPT)
if [ "$ROW" = "0b_cwm" ]; then
  BASE_CKPT=${BASE_CKPT:-}
  mkdir -p "$OUT_PLAN_DIR" "$OUT_DIAG_DIR"
  if [ "$SKIP_EVAL" != "1" ]; then
    for task in "${EVAL_TASKS[@]}"; do
      echo "[0b_cwm eval] task=$task base=${BASE_CKPT:-lewm-default}"
      EXTRA_ARGS=(--cwm-residual-reuse)
      if [ -n "$BASE_CKPT" ]; then
        EXTRA_ARGS+=(--jepa-ckpt "$BASE_CKPT")
      fi
      python "$CODE_DIR/eval_lewm_with_policy_v2.py" \
        --task "$task" \
        "${EXTRA_ARGS[@]}" \
        --modes $MODES \
        --seed "$SEED" \
        --num-episodes "$N_EP" \
        --output-root "$OUT_PLAN_DIR"
    done
  fi
  if [ "$SKIP_DIAG" != "1" ]; then
    DIAG_CKPT=${BASE_CKPT:-lewm:lewm-pusht}
    [ "$TRACK" = "B_cube" ] && DIAG_CKPT=${BASE_CKPT:-lewm:lewm-cube}
    [ "$TRACK" = "gate_tworoom" ] && DIAG_CKPT=${BASE_CKPT:-lewm:lewm-tworoom}
    python "$CODE_DIR/eval_tg_diagnostics.py" \
      --ckpts "$DIAG_CKPT" \
      --names "$TAG" \
      --tasks "${EVAL_TASKS[@]}" \
      --cf-states "$CF_STATES" \
      --output-dir "$OUT_DIAG_DIR"
  fi
  echo "[tg_cell done] $TAG date=$(date -Is)"
  exit 0
fi

# Train (Rows 0a, 1, 2, 3, 4, 5) unless EVAL_ONLY_CKPT is given
if [ -n "$EVAL_ONLY_CKPT" ]; then
  echo "[EVAL ONLY] Using $EVAL_ONLY_CKPT"
  mkdir -p "$OUT_CKPT_DIR"
  if [ "$(realpath "$EVAL_ONLY_CKPT")" != "$(realpath -m "$OUT_CKPT_DIR/jepa_best.pt")" ]; then
    cp -f "$EVAL_ONLY_CKPT" "$OUT_CKPT_DIR/jepa_best.pt"
  fi
elif [ ! -f "$OUT_CKPT_DIR/jepa_best.pt" ]; then
  TRAIN_ARGS=(
    --row "$ROW"
    --track "$TRACK"
    --output-dir "$OUT_CKPT_DIR"
    --epochs "$EPOCHS"
    --small-task-epochs "$SMALL_EPOCHS"
    --steps-per-epoch "$STEPS"
    --batch-size "$BATCH"
    --alpha "$ALPHA"
    --w-reg "$W_REG"
    --joint-reg-scope "$JOINT_REG_SCOPE"
    --replay-capacity "$REPLAY_CAP"
    --seed "$SEED"
  )
  [ -n "$W_SMOOTH" ] && TRAIN_ARGS+=(--w-smooth "$W_SMOOTH")
  [ -n "$GAMMA" ] && TRAIN_ARGS+=(--gamma "$GAMMA")
  [ -n "$ANCHOR_BUDGET" ] && TRAIN_ARGS+=(--anchor-budget "$ANCHOR_BUDGET")
  [ -n "$INIT_CKPT" ] && TRAIN_ARGS+=(--init-ckpt "$INIT_CKPT")

  python "$CODE_DIR/train_tg_jepa.py" "${TRAIN_ARGS[@]}"
else
  echo "[SKIP TRAIN] Found $OUT_CKPT_DIR/jepa_best.pt"
fi

# Closed-loop AnyGoal planning evaluation (N=150)
if [ "$SKIP_EVAL" != "1" ]; then
  CKPT="$OUT_CKPT_DIR/jepa_best.pt"
  for task in "${EVAL_TASKS[@]}"; do
    echo "[plan eval] task=$task ckpt=$CKPT"
    python "$CODE_DIR/eval_lewm_with_policy_v2.py" \
      --task "$task" \
      --jepa-ckpt "$CKPT" \
      --modes $MODES \
      --seed "$SEED" \
      --num-episodes "$N_EP" \
      --output-root "$OUT_PLAN_DIR"
  done
fi

# All 4 TG-JEPA Diagnostics (eta_dyn, probes/J/rho, Gauge Drift if sequential, CF action-contrast R^2)
if [ "$SKIP_DIAG" != "1" ]; then
  GAUGE_ARGS=()
  PHASE_CKPTS=()
  PHASE_TASKS=()
  for pdir in "$OUT_CKPT_DIR"/phase_[0-9][0-9]_*; do
    if [ -f "$pdir/jepa_best.pt" ]; then
      base_p=$(basename "$pdir")
      t_p="${base_p#phase_??_}"
      PHASE_CKPTS+=("$pdir/jepa_best.pt")
      PHASE_TASKS+=("$t_p")
    fi
  done
  if [ ${#PHASE_CKPTS[@]} -ge 2 ]; then
    GAUGE_ARGS=(--gauge-phases "${PHASE_CKPTS[@]}" --gauge-tasks "${PHASE_TASKS[@]}")
  fi

  python "$CODE_DIR/eval_tg_diagnostics.py" \
    --ckpts "$OUT_CKPT_DIR/jepa_best.pt" \
    --names "$TAG" \
    --tasks "${EVAL_TASKS[@]}" \
    --cf-states "$CF_STATES" \
    "${GAUGE_ARGS[@]}" \
    --output-dir "$OUT_DIAG_DIR"
fi

echo "[tg_cell done] $TAG date=$(date -Is)"
