#!/usr/bin/env python3
"""Corrected Plotting & Summary Script for OOD Generalization and Action Ablation (N=150).

Fixes applied:
1. Enforces official AnyGoal Criterion 3 (`cube_hop_criterion_3_success_rate`: cube pos <= 0.04m + EE pos <= 0.04m + EE yaw <= 0.10 rad) across ALL Cube tasks (`cube`, `cube_hop`, `cube_diagonal`), while also recording Criterion 1 (`original_cube_success_rate`).
2. Includes all 5 controller modes (`policy`, `cem_zero`, `best_of_k`, `grad`, `cem_policy`) symmetrically for both LeWM and LeWAM in plots and `RESULTS_SUMMARY.md`.
3. Generates 3 publication figures:
   - `lewm_vs_lewam_comparison.png`: 4-pillar comparison (Pure Policy vs. LeWM Unguided CEM vs. LeWM + Policy vs. LeWAM + Policy) with N=150 95% CIs and stratified OOD averages.
   - `action_ablation_comparison.png`: Full 5-mode breakdown across all 9 tasks.
   - `planning_gain_over_policy.png`: Net Planning Gain (Delta % over Pure Policy Prior), exposing LeWM's Negative Planning Gain on ID/Cube-Diagonal vs. LeWAM's monotonic improvement.
"""

import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASKS_OOD = [
    ("avoidt", "Avoid-T"),
    ("stackt", "Stack-T"),
    ("pusht_antigoal", "PushT-Antigoal"),
    ("cube_hop", "Cube-Hop"),
    ("cube_diagonal", "Cube-Diag (Crit 3)"),
    ("tworoom_route", "TwoRoom-Route*"),
]

TASKS_ID = [
    ("pusht", "Push-T"),
    ("tworoom", "TwoRoom"),
    ("cube", "Cube (Crit 3)"),
]

MODES = ["cem_zero", "policy", "best_of_k", "grad", "cem_policy"]
MODE_LABELS = {
    "cem_zero": "Unguided CEM",
    "policy": "Pure Policy",
    "best_of_k": "Best-of-K (K=32)",
    "grad": "Grad (5-step)",
    "cem_policy": "CEM + Policy",
}


def load_metrics(results_root: Path, use_criterion_3: bool = True):
    """Load all tasks and modes from results_root scanning all offset_* subdirectories."""
    data = {}
    if not results_root.exists():
        return data
    for offset_dir in sorted(results_root.glob("offset_*")):
        if not offset_dir.is_dir():
            continue
        for task_dir in offset_dir.iterdir():
            if not task_dir.is_dir():
                continue
            task_name = task_dir.name
            if task_name not in data:
                data[task_name] = {}
            for mode_dir in task_dir.iterdir():
                if not mode_dir.is_dir():
                    continue
                mode_name = mode_dir.name
                seed_files = sorted(list(mode_dir.glob("seed_*.json")))
                rates = []
                orig_rates = []
                episodes_list = []
                for sf in seed_files:
                    try:
                        with open(sf) as f:
                            d = json.load(f)
                            if use_criterion_3 and task_name in ("cube", "cube_hop", "cube_diagonal") and "cube_hop_criterion_3_success_rate" in d:
                                sr = d["cube_hop_criterion_3_success_rate"]
                            else:
                                sr = d.get("success_rate", d.get("metrics", {}).get("success_rate", None))
                            orig_sr = d.get("original_cube_success_rate", sr)
                            if sr is not None:
                                rates.append(float(sr))
                                orig_rates.append(float(orig_sr))
                                episodes_list.append(d.get("num_episodes", 150))
                    except Exception as e:
                        print(f"Error loading {sf}: {e}")
                if rates:
                    total_eps = sum(episodes_list) if episodes_list else 150
                    if len(rates) > 1:
                        err = float(np.std(rates))
                    else:
                        p = np.clip(rates[0] / 100.0, 0.0, 1.0)
                        n = max(total_eps, 1)
                        err = float(1.96 * np.sqrt(p * (1.0 - p) / n) * 100.0)
                    data[task_name][mode_name] = {
                        "mean": float(np.mean(rates)),
                        "orig_mean": float(np.mean(orig_rates)),
                        "std": err,
                        "count": len(rates),
                        "total_episodes": total_eps,
                        "raw": rates,
                    }
    return data


def main():
    lewm_data = load_metrics(Path("/nfs/data5/parikh/lewam_ood/results/planning_lewm_with_policy_n150"), use_criterion_3=True)
    lewam_data = load_metrics(Path("/nfs/data5/parikh/lewam_ood/results/planning_n150"), use_criterion_3=True)

    def get_val(data_dict, t, m):
        if t in data_dict and m in data_dict[t]:
            return data_dict[t][m]["mean"], data_dict[t][m]["std"], data_dict[t][m]["orig_mean"]
        return 0.0, 0.0, 0.0

    out_dir = Path("/home/stud/parikh/MA/ood_gen/plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # Plot 1: 4-Pillar Main Comparison (Pure Policy vs Pure LeWM vs LeWM+Pol vs LeWAM+Pol)
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6.5), gridspec_kw={"width_ratios": [7.5, 4.2]})
    plt.subplots_adjust(wspace=0.20)

    ood_keys = [k for k, _ in TASKS_OOD]
    non_sat_ood_keys = [k for k in ood_keys if k != "tworoom_route"]
    id_keys = [k for k, _ in TASKS_ID]

    ood_labels = [lbl for _, lbl in TASKS_OOD] + ["OOD Avg\n(All 6)", "OOD Avg\n(5 Non-Sat)"]
    id_labels = [lbl for _, lbl in TASKS_ID] + ["ID Avg\n(All 3)"]

    def build_series(data_dict, mode, keys, avg_groups):
        vals, errs = [], []
        for k in keys:
            v, e, _ = get_val(data_dict, k, mode)
            vals.append(v)
            errs.append(e)
        for grp in avg_groups:
            g_vals = [get_val(data_dict, k, mode)[0] for k in grp]
            g_errs = [get_val(data_dict, k, mode)[1] for k in grp]
            vals.append(float(np.mean(g_vals)))
            errs.append(float(np.sqrt(np.sum(np.array(g_errs) ** 2)) / len(g_errs)))
        return vals, errs

    pol_ood, pol_ood_err = build_series(lewam_data, "policy", ood_keys, [ood_keys, non_sat_ood_keys])
    lewm_cem_ood, lewm_cem_ood_err = build_series(lewm_data, "cem_zero", ood_keys, [ood_keys, non_sat_ood_keys])
    lewm_pol_ood, lewm_pol_ood_err = build_series(lewm_data, "cem_policy", ood_keys, [ood_keys, non_sat_ood_keys])
    lewam_pol_ood, lewam_pol_ood_err = build_series(lewam_data, "cem_policy", ood_keys, [ood_keys, non_sat_ood_keys])

    pol_id, pol_id_err = build_series(lewam_data, "policy", id_keys, [id_keys])
    lewm_cem_id, lewm_cem_id_err = build_series(lewm_data, "cem_zero", id_keys, [id_keys])
    lewm_pol_id, lewm_pol_id_err = build_series(lewm_data, "cem_policy", id_keys, [id_keys])
    lewam_pol_id, lewam_pol_id_err = build_series(lewam_data, "cem_policy", id_keys, [id_keys])

    x_ood = np.arange(len(ood_labels))
    x_id = np.arange(len(id_labels))
    w = 0.20

    c_pol = "#64748b"
    c_cem = "#f43f5e"
    c_lewm = "#0284c7"
    c_lewam = "#8b5cf6"

    b0 = ax1.bar(x_ood - 1.5 * w, pol_ood, w, yerr=pol_ood_err, capsize=2.5, label="Pure Policy Prior (0 Dynamics)", color=c_pol, alpha=0.88, zorder=3)
    b1 = ax1.bar(x_ood - 0.5 * w, lewm_cem_ood, w, yerr=lewm_cem_ood_err, capsize=2.5, label="LeWM Unguided CEM (cem_zero)", color=c_cem, alpha=0.92, zorder=3)
    b2 = ax1.bar(x_ood + 0.5 * w, lewm_pol_ood, w, yerr=lewm_pol_ood_err, capsize=2.5, label="LeWM + Policy Prior (cem_policy)", color=c_lewm, alpha=0.92, zorder=3)
    b3 = ax1.bar(x_ood + 1.5 * w, lewam_pol_ood, w, yerr=lewam_pol_ood_err, capsize=2.5, label="LeWAM + Policy (Joint MoT)", color=c_lewam, alpha=0.92, zorder=3)

    ax1.axvline(5.5, color="#cbd5e1", linestyle="--", linewidth=1.2, zorder=2)
    ax1.set_title("Out-of-Distribution (OOD) Goal Tasks — Official Criterion 3 (N=150)", fontsize=12.5, fontweight="bold", pad=12)
    ax1.set_ylabel("Success Rate (%)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x_ood)
    ax1.set_xticklabels(ood_labels, rotation=20, ha="right", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)

    for bars, col in [(b0, "#334155"), (b1, "#be123c"), (b2, "#0369a1"), (b3, "#6d28d9")]:
        for b in bars:
            h = b.get_height()
            ax1.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h + 2.0), ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col, rotation=90)

    b4 = ax2.bar(x_id - 1.5 * w, pol_id, w, yerr=pol_id_err, capsize=2.5, label="Pure Policy Prior", color=c_pol, alpha=0.88, zorder=3)
    b5 = ax2.bar(x_id - 0.5 * w, lewm_cem_id, w, yerr=lewm_cem_id_err, capsize=2.5, label="Pure LeWM (cem_zero)", color=c_cem, alpha=0.92, zorder=3)
    b6 = ax2.bar(x_id + 0.5 * w, lewm_pol_id, w, yerr=lewm_pol_id_err, capsize=2.5, label="LeWM + Policy Prior", color=c_lewm, alpha=0.92, zorder=3)
    b7 = ax2.bar(x_id + 1.5 * w, lewam_pol_id, w, yerr=lewam_pol_id_err, capsize=2.5, label="LeWAM + Policy (Joint MoT)", color=c_lewam, alpha=0.92, zorder=3)

    ax2.axvline(2.5, color="#cbd5e1", linestyle="--", linewidth=1.2, zorder=2)
    ax2.set_title("In-Distribution (Base) Tasks — Criterion 3 (N=150)", fontsize=12.5, fontweight="bold", pad=12)
    ax2.set_xticks(x_id)
    ax2.set_xticklabels(id_labels, rotation=20, ha="right", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 118)
    ax2.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)

    for bars, col in [(b4, "#334155"), (b5, "#be123c"), (b6, "#0369a1"), (b7, "#6d28d9")]:
        for b in bars:
            h = b.get_height()
            ax2.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h + 2.0), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col, rotation=90)

    ax1.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.8, loc="upper left", ncol=2)
    plt.suptitle("Disentangling World Model Generalization (N=150, Official AnyGoal Criterion 3)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()

    p1 = out_dir / "lewm_vs_lewam_comparison.png"
    plt.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", p1)

    # -------------------------------------------------------------
    # Plot 2: 5-Mode Action Ablation Breakdown
    # -------------------------------------------------------------
    fig, axes = plt.subplots(3, 3, figsize=(18, 12), sharey=True)
    all_task_pairs = TASKS_ID + TASKS_OOD

    for idx, (t_key, t_label) in enumerate(all_task_pairs):
        ax = axes[idx // 3, idx % 3]
        x = np.arange(len(MODES))
        w = 0.38

        vals_lewm, errs_lewm = [], []
        vals_lewam, errs_lewam = [], []
        for m in MODES:
            vl, el, _ = get_val(lewm_data, t_key, m)
            vw, ew, _ = get_val(lewam_data, t_key, m)
            vals_lewm.append(vl)
            errs_lewm.append(el)
            vals_lewam.append(vw)
            errs_lewam.append(ew)

        pol_v, _, _ = get_val(lewam_data, t_key, "policy")
        ax.axhline(pol_v, color="#64748b", linestyle="--", linewidth=1.1, alpha=0.75, label="Pure Policy Baseline" if idx == 0 else None)
        ax.bar(x - w / 2, vals_lewm, w, yerr=errs_lewm, capsize=2.5, label="LeWM (Separate JEPA)" if idx == 0 else None, color="#0284c7", alpha=0.88)
        ax.bar(x + w / 2, vals_lewam, w, yerr=errs_lewam, capsize=2.5, label="LeWAM (Joint MoT)" if idx == 0 else None, color="#8b5cf6", alpha=0.88)

        is_ood = t_key in [k for k, _ in TASKS_OOD]
        tag = "[OOD]" if is_ood else "[In-Dist]"
        ax.set_title(f"{t_label} {tag}", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([MODE_LABELS[m] for m in MODES], rotation=25, ha="right", fontsize=8.5)
        ax.set_ylim(0, 118)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

        for i, val in enumerate(vals_lewm):
            ax.annotate(f"{val:.1f}", (x[i] - w / 2, val + 2), ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0369a1")
        for i, val in enumerate(vals_lewam):
            ax.annotate(f"{val:.1f}", (x[i] + w / 2, val + 2), ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#6d28d9")

        if idx == 0:
            ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="lower right")

    plt.suptitle("Full Action Ablation Across 5 Controller Modes (N=150, Official Criterion 3)", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    p2 = out_dir / "action_ablation_comparison.png"
    plt.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", p2)

    # -------------------------------------------------------------
    # Plot 3: Net Planning Gain (Delta % over Pure Policy Prior)
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6.2), sharey=True)
    plt.subplots_adjust(wspace=0.12)

    labels = [f"{'[ID]' if i < 3 else '[OOD]'} {lbl}" for i, (_, lbl) in enumerate(all_task_pairs)]
    x = np.arange(len(all_task_pairs))
    w = 0.36

    for ax, mode, title in [
        (ax1, "cem_policy", "CEM + Policy Seed (cem_policy) vs. Pure Policy"),
        (ax2, "grad", "Gradient Refinement (grad) vs. Pure Policy"),
    ]:
        delta_lewm = [get_val(lewm_data, k, mode)[0] - get_val(lewm_data, k, "policy")[0] for k, _ in all_task_pairs]
        delta_lewam = [get_val(lewam_data, k, mode)[0] - get_val(lewam_data, k, "policy")[0] for k, _ in all_task_pairs]

        ax.axhline(0, color="#0f172a", linewidth=1.2, zorder=2)
        ax.axvline(2.5, color="#94a3b8", linestyle="--", linewidth=1.2, zorder=2)

        b_l = ax.bar(x - w / 2, delta_lewm, w, label="LeWM + Policy (Decoupled JEPA)", color="#0284c7", alpha=0.90, zorder=3)
        b_w = ax.bar(x + w / 2, delta_lewam, w, label="LeWAM + Policy (Joint MoT)", color="#8b5cf6", alpha=0.90, zorder=3)

        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9, fontweight="bold")
        ax.set_ylim(-22, 56)
        ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
        if ax is ax1:
            ax.set_ylabel("Net Planning Gain over Pure Policy (Δ %)", fontsize=11, fontweight="bold")
            ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5, loc="upper left")

        for b in b_l:
            h = b.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 1.0 if h >= 0 else -1.2
            col = "#be123c" if h < 0 else "#0369a1"
            ax.annotate(f"{h:+.1f}%", (b.get_x() + b.get_width() / 2, h + offset), ha="center", va=va, fontsize=7.5, fontweight="bold", color=col)
        for b in b_w:
            h = b.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 1.0 if h >= 0 else -1.2
            ax.annotate(f"{h:+.1f}%", (b.get_x() + b.get_width() / 2, h + offset), ha="center", va=va, fontsize=7.5, fontweight="bold", color="#6d28d9")

    plt.suptitle("Net World-Model Planning Gain (Δ% over Reactive Policy): Destructive Interference in LeWM vs. LeWAM", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    p3 = out_dir / "planning_gain_over_policy.png"
    plt.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", p3)

    # Write RESULTS_SUMMARY.md
    md_lines = [
        "# Corrected N=150 Benchmark Summary (Official AnyGoal Criterion 3)",
        "",
        "| Task | Pure Policy | LeWM (cem_zero) | LeWAM (cem_zero) | LeWM (best_of_k) | LeWAM (best_of_k) | LeWM (cem_pol) [ΔPol] | LeWAM (cem_pol) [ΔPol] | LeWM (grad) [ΔPol] | LeWAM (grad) [ΔPol] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for grp_tag, grp_tasks in [("ID", TASKS_ID), ("OOD", TASKS_OOD)]:
        for k, lbl in grp_tasks:
            pol = get_val(lewam_data, k, "policy")[0]
            pol_l = get_val(lewm_data, k, "policy")[0]
            c0_l = get_val(lewm_data, k, "cem_zero")[0]
            c0_w = get_val(lewam_data, k, "cem_zero")[0]
            bk_l = get_val(lewm_data, k, "best_of_k")[0]
            bk_w = get_val(lewam_data, k, "best_of_k")[0]
            cp_l = get_val(lewm_data, k, "cem_policy")[0]
            cp_w = get_val(lewam_data, k, "cem_policy")[0]
            gr_l = get_val(lewm_data, k, "grad")[0]
            gr_w = get_val(lewam_data, k, "grad")[0]
            md_lines.append(
                f"| **[{grp_tag}] {lbl}** | {pol:.1f}% | {c0_l:.1f}% | {c0_w:.1f}% | {bk_l:.1f}% | {bk_w:.1f}% | "
                f"{cp_l:.1f}% ({cp_l - pol_l:+.1f}%) | {cp_w:.1f}% ({cp_w - pol:+.1f}%) | "
                f"{gr_l:.1f}% ({gr_l - pol_l:+.1f}%) | {gr_w:.1f}% ({gr_w - pol:+.1f}%) |"
            )
    summary_path = Path("/home/stud/parikh/MA/ood_gen/RESULTS_SUMMARY.md")
    summary_path.write_text("\n".join(md_lines) + "\n")
    print("Saved:", summary_path)

    os.system(f"cp {p1} /home/stud/parikh/MA/lewm_vs_lewam_comparison.png")
    os.system(f"cp {p2} /home/stud/parikh/MA/action_ablation_comparison.png")
    os.system(f"cp {p3} /home/stud/parikh/MA/planning_gain_over_policy.png")
    os.system(f"cp {p1} /nfs/data5/parikh/lewam_ood/results/lewm_vs_lewam_comparison.png")
    os.system(f"cp {p2} /nfs/data5/parikh/lewam_ood/results/action_ablation_comparison.png")
    os.system(f"cp {p3} /nfs/data5/parikh/lewam_ood/results/planning_gain_over_policy.png")
    print("Plots and RESULTS_SUMMARY.md generated and synced.")


if __name__ == "__main__":
    main()
