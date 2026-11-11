# Out-of-Distribution Generalization & Action Modeling Ablation (`ood-gen`)

This directory contains the complete experimental code to evaluate and disentangle whether the Out-of-Distribution (OOD) generalization gap on AnyGoal is driven by:
1. **Search-Space Truncation (Policy Prior):** Having candidate action proposals that keep search inside the valid continuous action manifold.
2. **Joint Action Modeling (MoT):** Training an end-to-end Mixture-of-Transformers joint action-world model.

---

## 1. The 5 Action Ablation Modes

Across all tasks (3 in-distribution, 6 OOD), we ablate 5 distinct action-selection / planning mechanisms:

| Mode | Mechanism | Prior Proposals | Optimizer Steps | Objective / Scoring |
| :--- | :--- | :---: | :---: | :--- |
| **`policy`** | Pure Reactive Policy Prior | 1 | 0 | Direct flow-matching generator $\pi_\theta(a \mid s_t, s_g)$, no dynamics evaluation. |
| **`best_of_k`** | Ranked Latent Selection | $K=32$ | 0 | Propose 32 candidate action chunks; rank by terminal latent distance $\|\hat{z}_k - z_g\|_2^2$. |
| **`cem_policy`** | Policy-Seeded Shooting | $K=32$ | 3 CEM iters | Seed Cross-Entropy Method with the best policy candidate and refine with dynamics. |
| **`grad`** | Differentiable Action Refinement | $K=32$ | 5 Adam steps | Backpropagate through differentiable dynamics $\nabla_a \|\hat{z}(a) - z_g\|_2^2$ from the best candidate. |
| **`cem_zero`** | Pure Unguided Dynamics Shooting | 0 | 3 CEM iters | Classical world-model planning initialized from Gaussian noise $\mathcal{N}(0, I)$ (pure LeWM baseline). |

---

## 2. Directory Layout & Key Files

* `eval_lewm_with_policy.py`: Hybrid controller pairing LeWAM flow-matching policy proposals with LeWM latent JEPA dynamics scoring and refinement.
* `eval_lewam_planning.py`: Native LeWAM closed-loop evaluation script for joint MoT world model planning.
* `plot_comparison.py`: Reads all evaluation JSONs and generates:
  * `plots/lewm_vs_lewam_comparison.png`: 3-pillar comparison (Pure LeWM vs. LeWM + Policy vs. LeWAM + Policy).
  * `plots/action_ablation_comparison.png`: 5-mode breakdown across all 9 tasks comparing LeWM and LeWAM.
* `run_all_experiments.sh`: Unified Slurm execution script.

---

## 3. How to Run

### Submit as a Slurm Batch Job on `madeira`:
```bash
sbatch /home/stud/parikh/MA/ood_gen/run_all_experiments.sh
```

### To re-run and overwrite all existing evaluations:
```bash
sbatch /home/stud/parikh/MA/ood_gen/run_all_experiments.sh --overwrite
```

### To regenerate plots only:
```bash
python /home/stud/parikh/MA/ood_gen/plot_comparison.py
```
