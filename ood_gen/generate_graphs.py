#!/usr/bin/env python3
"""Generate the clean final summary graph for LeWM vs. LeWAM (N=150, Protocol-Corrected v2)."""

import os
import shutil
import sys
import types
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_config")
try:
    import packaging.version  # noqa: F401
except ImportError:
    from distutils.version import LooseVersion
    pkg = types.ModuleType("packaging")
    pkg_ver = types.ModuleType("packaging.version")
    pkg_ver.parse = LooseVersion
    pkg_ver.Version = LooseVersion
    pkg.version = pkg_ver
    sys.modules["packaging"] = pkg
    sys.modules["packaging.version"] = pkg_ver
try:
    import zipp  # noqa: F401
except ImportError:
    zp = types.ModuleType("zipp")
    zp.Path = zipfile.Path
    sys.modules["zipp"] = zp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "/Users/sarthak/lewam/ood_graphs"
ARTIFACT_DIR = "/Users/sarthak/.gemini/antigravity/brain/e7b6f875-11e2-4f0f-9a08-f4452b76bcfa"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cbd5e1"
plt.rcParams["axes.linewidth"] = 0.9

N_EP = 150

def ci95(pct: float) -> float:
    p = np.clip(pct / 100.0, 0.0, 1.0)
    return float(1.96 * np.sqrt(p * (1.0 - p) / N_EP) * 100.0)

# Final N=150 Protocol-Corrected Dataset (Official Criterion 3)
OOD_TASKS = [
    ("avoidt", "Avoid-T"),
    ("stackt", "Stack-T"),
    ("pusht_antigoal", "PushT-Antigoal"),
    ("cube_hop", "Cube-Hop"),
    ("cube_diagonal", "Cube-Diagonal"),
    ("tworoom_route", "TwoRoom-Route"),
]

ID_TASKS = [
    ("pusht", "Push-T"),
    ("tworoom", "TwoRoom"),
    ("cube", "Cube"),
]

# Pure Policy (0 Dynamics)
POLICY = {
    "avoidt": 44.67, "stackt": 30.67, "pusht_antigoal": 52.67,
    "cube_hop": 34.67, "cube_diagonal": 82.00, "tworoom_route": 100.00,
    "pusht": 86.67, "tworoom": 98.67, "cube": 98.67,
}

# Pure LeWM (Unguided CEM, cem_zero)
LEWM_CEM_ZERO = {
    "avoidt": 0.00, "stackt": 32.67, "pusht_antigoal": 53.33,
    "cube_hop": 10.67, "cube_diagonal": 37.33, "tworoom_route": 56.00,
    "pusht": 66.00, "tworoom": 52.67, "cube": 28.67,
}

# LeWM + Policy (Protocol-Corrected v2, Grad / CEM)
LEWM_GUIDED = {
    "avoidt": 96.00, "stackt": 66.00, "pusht_antigoal": 74.00,
    "cube_hop": 52.00, "cube_diagonal": 80.67, "tworoom_route": 100.00,
    "pusht": 98.67, "tworoom": 100.00, "cube": 98.67,
}

# LeWAM + Policy (Joint MoT, Grad / CEM)
LEWAM_GUIDED = {
    "avoidt": 88.67, "stackt": 54.67, "pusht_antigoal": 70.67,
    "cube_hop": 49.33, "cube_diagonal": 93.33, "tworoom_route": 100.00,
    "pusht": 98.00, "tworoom": 100.00, "cube": 98.67,
}


def build_panel_data(task_list, data_dict):
    vals = [data_dict[k] for k, _ in task_list]
    errs = [ci95(v) for v in vals]
    avg = float(np.mean(vals))
    avg_err = float(np.sqrt(np.sum(np.array(errs) ** 2)) / len(errs))
    vals.append(avg)
    errs.append(avg_err)
    return vals, errs


def plot_final_simple():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.5, 5.8), gridspec_kw={"width_ratios": [7.0, 4.0]}
    )
    plt.subplots_adjust(wspace=0.18)

    ood_labels = [lbl for _, lbl in OOD_TASKS] + ["OOD Average"]
    id_labels = [lbl for _, lbl in ID_TASKS] + ["ID Average"]

    pol_ood, pol_ood_e = build_panel_data(OOD_TASKS, POLICY)
    c0_ood, c0_ood_e = build_panel_data(OOD_TASKS, LEWM_CEM_ZERO)
    lewm_ood, lewm_ood_e = build_panel_data(OOD_TASKS, LEWM_GUIDED)
    lewam_ood, lewam_ood_e = build_panel_data(OOD_TASKS, LEWAM_GUIDED)

    pol_id, pol_id_e = build_panel_data(ID_TASKS, POLICY)
    c0_id, c0_id_e = build_panel_data(ID_TASKS, LEWM_CEM_ZERO)
    lewm_id, lewm_id_e = build_panel_data(ID_TASKS, LEWM_GUIDED)
    lewam_id, lewam_id_e = build_panel_data(ID_TASKS, LEWAM_GUIDED)

    w = 0.20
    c_c0 = "#f43f5e"     # Rose: Unguided CEM
    c_pol = "#94a3b8"    # Slate: Pure Policy
    c_lewm = "#0284c7"   # Sky Blue: LeWM + Policy (Decoupled JEPA)
    c_lewam = "#7c3aed"  # Violet: LeWAM + Policy (Joint MoT)

    def draw_panel(ax, labels, s_c0, s_pol, s_lewm, s_lewam, title, sep_x):
        x = np.arange(len(labels))
        b0 = ax.bar(x - 1.5 * w, s_c0[0], w, yerr=s_c0[1], capsize=2.5, label="Pure LeWM (Unguided CEM)", color=c_c0, alpha=0.92, zorder=3)
        b1 = ax.bar(x - 0.5 * w, s_pol[0], w, yerr=s_pol[1], capsize=2.5, label="Pure Policy (No World Model)", color=c_pol, alpha=0.88, zorder=3)
        b2 = ax.bar(x + 0.5 * w, s_lewm[0], w, yerr=s_lewm[1], capsize=2.5, label="LeWM + Policy (Decoupled JEPA)", color=c_lewm, alpha=0.94, zorder=3)
        b3 = ax.bar(x + 1.5 * w, s_lewam[0], w, yerr=s_lewam[1], capsize=2.5, label="LeWAM + Policy (Joint MoT)", color=c_lewam, alpha=0.94, zorder=3)

        ax.axvline(sep_x, color="#94a3b8", linestyle="--", linewidth=1.2, zorder=2)
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12, color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=10, fontweight="bold", color="#1e293b")
        ax.set_ylim(0, 116)
        ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)

        for bars, col in [(b0, "#be123c"), (b1, "#475569"), (b2, "#0369a1"), (b3, "#5b21b6")]:
            for b in bars:
                h = b.get_height()
                ax.annotate(
                    f"{h:.0f}%",
                    (b.get_x() + b.get_width() / 2, h + 1.8),
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color=col,
                )

    draw_panel(
        ax1,
        ood_labels,
        (c0_ood, c0_ood_e),
        (pol_ood, pol_ood_e),
        (lewm_ood, lewm_ood_e),
        (lewam_ood, lewam_ood_e),
        "Out-of-Distribution (OOD) Tasks (N=150)",
        sep_x=5.5,
    )
    ax1.set_ylabel("Success Rate (%)", fontsize=11, fontweight="bold", color="#0f172a")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.2, loc="upper left", ncol=2)

    draw_panel(
        ax2,
        id_labels,
        (c0_id, c0_id_e),
        (pol_id, pol_id_e),
        (lewm_id, lewm_id_e),
        (lewam_id, lewam_id_e),
        "In-Distribution (ID) Tasks (N=150)",
        sep_x=2.5,
    )

    plt.suptitle(
        "Does Joint Action Modeling (L_action) Help World Models? — LeWM (78.1% OOD) vs. LeWAM (76.1% OOD)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
        color="#0f172a",
    )
    plt.tight_layout()

    out_p1 = os.path.join(OUT_DIR, "final_comparison.png")
    out_p2 = os.path.join(OUT_DIR, "lewm_vs_lewam_comparison.png")
    plt.savefig(out_p1, dpi=300, bbox_inches="tight")
    shutil.copyfile(out_p1, out_p2)
    if os.path.isdir(ARTIFACT_DIR):
        shutil.copyfile(out_p1, os.path.join(ARTIFACT_DIR, "final_comparison.png"))
    plt.close()
    print("Saved:", out_p1)


if __name__ == "__main__":
    plot_final_simple()
