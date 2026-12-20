# TG-JEPA Day-1 Gate — Handoff (2026-12-20)

Program spec: `ood_gen/FINAL_CONT_OOD_JEPA_PROGRAM.typ` / `.pdf` (Tangent Gauge-Anchored JEPA).
Day-1 Go/No-Go gate = Row 0a vs Row 0b (CWM) vs Row 2 (joint oracle, alpha 0 vs 0.1) on Track B Split B1/B2 + TwoRoom Gate 1.

## Status in one paragraph

Gate 1 (TwoRoom, alpha=0.1 keeps static layout) **passes**. Gate 2 (joint multi-skill beats single-task on held-out OOD) **nominally fails, but is not a fair test yet**: the joint models saw 2–9x less Push-T data than single-task Row 0a (and ~100x less than pretrained `lewm-pusht`). The one budget-robust signal favours joint training: cost-to-goal Spearman rho on held-out `pusht_antigoal` rises 0.23 (single-task) -> 0.55 (joint alpha=0) vs 0.62 (`lewm-pusht`). Failure is in dynamics (rollout MSE, agent localization), consistent with undertraining. Split B2 was never run.

## Pending job

- `1112293` `tg_B1_a01_eval` on `minor` (PD at handoff): eval-only of `B1_2_joint_tg_a0.1_s0_cont/jepa_best.pt`. Skips the 12 existing planning JSONs; runs `pusht_antigoal` (4 modes) + diagnostics. Output:
  - `/nfs/data5/parikh/lewam_ood/results/tg_jepa/planning/B1_2_joint_tg_a0.1_s0_cont/`
  - `/nfs/data5/parikh/lewam_ood/results/tg_jepa/diagnostics/B1_2_joint_tg_a0.1_s0_cont/tg_diagnostics.json`
  - log `/nfs/data5/parikh/lewam_ood/logs/tg_cell_tg_B1_a01_eval_1112293.log`
- Question it answers: does the alpha=0.1 joint model (5x more Push-T data than alpha=0) keep the high OOD rho **and** fix rollout MSE / agent R^2?

## Results (N=150 episodes, offset 25, seed 0; success rate %)

Split B1: train `pusht+avoidt+stackt`, held-out `pusht_antigoal`.

| Model | Task | cem_zero | best_of_k | cem_policy | grad |
|---|---|---:|---:|---:|---:|
| 0b CWM (`lewm-pusht`, frozen) | pusht | 64.0 | 96.7 | 98.7 | 98.7 |
| 0a Slow SVReg (pusht only) | pusht | 34.7 | 87.3 | 82.0 | 84.0 |
| 2 joint a=0.1 (ep 19+25) | pusht | 16.7 | 90.0 | 60.0 | 82.0 |
| 2 joint a=0.0 | pusht | 7.3 | 88.7 | 70.0 | 80.0 |
| 0b CWM | avoidt | 0.7 | 94.0 | 94.7 | 96.7 |
| 0a | avoidt | 0.7 | 46.0 | 37.3 | 48.0 |
| 2 joint a=0.1 | avoidt | 0.0 | 50.0 | 49.3 | 47.3 |
| 2 joint a=0.0 | avoidt | 0.0 | 47.3 | 40.7 | 40.7 |
| 0b CWM | stackt | 32.0 | 52.0 | 56.0 | 58.0 |
| 0a | stackt | 11.3 | 28.0 | 31.3 | 28.0 |
| 2 joint a=0.1 | stackt | 1.3 | 30.0 | 26.0 | 20.0 |
| 2 joint a=0.0 | stackt | 4.0 | 29.3 | 21.3 | 30.0 |
| 0b CWM | **pusht_antigoal (OOD)** | 49.3 | 72.0 | 66.0 | 72.0 |
| 0a | **pusht_antigoal (OOD)** | 26.7 | 55.3 | 56.7 | 56.0 |
| 2 joint a=0.1 | **pusht_antigoal (OOD)** | *job 1112293* | | | |
| 2 joint a=0.0 | **pusht_antigoal (OOD)** | 6.0 | 53.3 | 42.0 | 40.7 |

Diagnostics on `pusht_antigoal` (from `tg_diagnostics.json`):

| Model | cost-to-goal rho | 5-step MSE | agent_xy R^2 | block_resting R^2 |
|---|---:|---:|---:|---:|
| 0b `lewm-pusht` | 0.618 | 0.174 | 0.984 | 0.973 |
| 0a | 0.234 | 0.075 | 0.967 | 0.992 |
| 2 joint a=0.0 | **0.546** | 0.474 | 0.768 | 0.990 |

(`stackt` rho: 0a 0.386, joint a=0 0.699, lewm 0.725.) Joint a=0 `avoidt` eta_dyn = 0.002 (near-static latent; avoidt has only 2,859 train windows -> heavily repeated).

Gate 1 TwoRoom (25 ep x 500 steps, batch 18, minor):

| alpha | tworoom cem_zero | tworoom_route cem_zero | guided modes | tworoom 5-step MSE |
|---|---:|---:|---|---:|
| 0.0 | 88.0 | 86.7 | 99.3–100 | 0.0641 |
| 0.1 | 91.3 | 94.0 | 100 | 0.0028 |

## Training budgets (why Gate 2 is not yet fair)

| Model | grad steps | batch | Push-T windows | total windows |
|---|---:|---:|---:|---:|
| `lewm-pusht` (shipped config: 100 ep, bs 128, ViT-tiny) | ~1.3M | 128 | ~150M | ~150M |
| 0a (38 ep x 500) | 19,000 | 48 | 912k | 912k |
| 2 joint a=0.1 (19 ep x 1000 + 25 ep x 500, restarted cosine) | 31,500 | 48 (16/task) | 504k | 1.5M |
| 2 joint a=0.0 (35 ep x 500, minor 8 GB) | 17,500 | 18 (6/task) | 105k | 315k |

Joint sampling: `per_bs = batch_size // len(stream)` (equal per task) in `train_tg_jepa.py`. a=0.0 vs a=0.1 is confounded with batch size (18 vs 48) and data volume.

## What alpha is

`safeguarded_ec_svreg` in `modular_jepa/tg_losses.py`:
`R_alpha = (1-alpha) * SVReg((z_t - z_anc)/sqrt2) + alpha * SVReg(z_t)`.
First term = variance floor on within-episode changes (removes task/scene identity, blocks static-task-code collapse). Second = global floor that keeps static content (walls, untouched blocks). alpha=0: no pressure on static content. alpha=0.1: 10% global safeguard.

## Recommended next steps

1. Read `1112293` results (above). If a=0.1 keeps rho ~0.55+ on antigoal and has lower rollout MSE/higher agent R^2 than a=0, budget is the main issue.
2. Matched-budget pair on `major` (batch 48): retrain Row 0a to 504k Push-T windows (~21 ep x 500 steps, ~3.5 h on L40S) and compare to joint a=0.1; or extend joint to match 912k Push-T windows (~57k steps; chain via `INIT_CKPT`).
3. Split B2 (`pusht+avoidt+pusht_antigoal => stackt`), Row 2 a=0.1, never ran (`run_day1_gate.sh` entry `tg_B2_r2_a01`, 35 ep x 500, ~8 h).
4. Consider capping repeats of `avoidt` (tiny dataset) in joint sampling.

## Mechanistic Tier 1 (LeWM vs LeWAM), done

`/nfs/data5/parikh/lewam_ood/results/mechanistic_tier1/tier1_report.txt`. LeWAM roughly halves effective rank on every domain; simulator-fork counterfactual R^2 is 0.84–0.94 for both models on all Push-T tasks; 202-crop confound is small (<8%).

## How to run things (gotchas)

- Submit with **`env KEY=VAL ... sbatch ...` and no `--export=`**. Any `--export=ALL,...`/`NONE,...` from madeira gives `BatchFlag=2` -> `(user env retrieval failed requeued held)`. `run_day1_gate.sh` already does this.
- Cell script: `ood_gen/run_tg_cell.sbatch` (vars `ROW TRACK ALPHA SEED EPOCHS STEPS BATCH INIT_CKPT EVAL_ONLY_CKPT TAG_SUFFIX SKIP_EVAL SKIP_DIAG`). Planning eval auto-skips existing JSONs.
  Example eval-only:
  `env SEED=0 ROW=2_joint_tg TRACK=B1 ALPHA=0.1 TAG_SUFFIX=_cont EVAL_ONLY_CKPT=<ckpt> sbatch -p minor --qos=minor_student_prio --exclude=worker-minor-3,worker-minor-4 --cpus-per-task=4 --mem=16G --time=02:00:00 --job-name=x ood_gen/run_tg_cell.sbatch`
- `major_student` QOS = 1 running job per user. `minor`: exclude `worker-minor-3,4`; use `BATCH=18` on 8 GB cards. `stable_worldmodel` needs AVX-512 (SIGILL on login node `mafia`).
- Use checkpoint `jepa_best.pt` from runs after the composite-val fix; for `B1_2_joint_tg_a0.1_s0` (original) use `phase_joint/jepa_latest.pt`, its `jepa_best.pt` is stuck at epoch 1.
- **Git:** all TG-JEPA code (`train_tg_jepa.py`, `eval_tg_diagnostics.py`, `modular_jepa/tg_*.py`, `run_tg_cell.sbatch`, `run_day1_gate.sh`) is **untracked** on branch `ood-gen`. A `git stash -u` on Nov 22 removed it mid-run (killed job 1085324); it was restored from `stash@{0}^3`. Commit these files to avoid a repeat.

## Paths

- venv `/nfs/data5/parikh/lewam_ood/.venv/bin/python`; `STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage`
- checkpoints `/nfs/data5/parikh/lewam_ood/storage/checkpoints/tg_jepa/<TAG>/`
- results `/nfs/data5/parikh/lewam_ood/results/tg_jepa/{planning,diagnostics}/<TAG>/`
- logs `/nfs/data5/parikh/lewam_ood/logs/tg_cell_<jobname>_<jobid>.log`
