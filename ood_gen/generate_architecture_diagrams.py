import sys
# Standard library shims for python 3.8
if "packaging" not in sys.modules:
    import types
    from distutils.version import LooseVersion
    pkg = types.ModuleType("packaging")
    ver = types.ModuleType("packaging.version")
    ver.Version = LooseVersion
    ver.parse = LooseVersion
    pkg.version = ver
    sys.modules["packaging"] = pkg
    sys.modules["packaging.version"] = ver

if "zipp" not in sys.modules:
    import types
    import zipfile
    z = types.ModuleType("zipp")
    z.Path = zipfile.Path
    sys.modules["zipp"] = z

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os
import shutil

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

def create_lewam_diagram(save_path):
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # Title
    ax.text(5, 6.6, "1. Joint State-Action World Model (LeWAM)", fontsize=15, fontweight="bold", ha="center", color="#1a1a2e")
    ax.text(5, 6.25, "Tightly coupled co-training: composite loss L_total = L_state + λ L_action", fontsize=11, ha="center", color="#4a4a5a", style="italic")

    # Input Box
    box_in = patches.FancyBboxPatch((0.5, 2.2), 2.0, 3.4, boxstyle="round,pad=0.2", ec="#4a5568", fc="#edf2f7", lw=1.5)
    ax.add_patch(box_in)
    ax.text(1.5, 5.2, "Inputs", fontsize=12, fontweight="bold", ha="center", color="#2d3748")
    ax.text(1.5, 4.4, "Current State (ot)\nGoal (og)", fontsize=10, ha="center", color="#2b6cb0", bbox=dict(boxstyle="round,pad=0.3", fc="#ebf8ff", ec="#3182ce", lw=1))
    ax.text(1.5, 2.8, "Action (at)\n+ Noise (ε)", fontsize=10, ha="center", color="#c53030", bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#e53e3e", lw=1))

    # Encoder
    box_enc = patches.FancyBboxPatch((3.0, 3.6), 1.2, 1.6, boxstyle="round,pad=0.15", ec="#2b6cb0", fc="#ebf8ff", lw=1.5)
    ax.add_patch(box_enc)
    ax.text(3.6, 4.5, "Vision\nEncoder", fontsize=10, fontweight="bold", ha="center", color="#2b6cb0")
    ax.text(3.6, 3.9, "zt, zg", fontsize=9, ha="center", color="#4a5568")

    # Big MoT Backbone
    box_mot = patches.FancyBboxPatch((4.7, 1.8), 2.5, 4.0, boxstyle="round,pad=0.25", ec="#6b46c1", fc="#faf5ff", lw=2)
    ax.add_patch(box_mot)
    ax.text(5.95, 5.4, "Mixture-of-Transformers\n(MoT Backbone)", fontsize=11, fontweight="bold", ha="center", color="#6b46c1")
    ax.text(5.95, 4.4, "Shared Cross-Attention\nBlocks", fontsize=9.5, ha="center", color="#4a5568")
    
    # Internal sub-blocks in MoT
    mot_sub1 = patches.FancyBboxPatch((5.0, 3.3), 1.9, 0.7, boxstyle="round,pad=0.1", ec="#805ad5", fc="#ffffff", lw=1)
    ax.add_patch(mot_sub1)
    ax.text(5.95, 3.65, "State Transformer", fontsize=9, ha="center", color="#553c9a", fontweight="semibold")

    mot_sub2 = patches.FancyBboxPatch((5.0, 2.3), 1.9, 0.7, boxstyle="round,pad=0.1", ec="#805ad5", fc="#ffffff", lw=1)
    ax.add_patch(mot_sub2)
    ax.text(5.95, 2.65, "Action Transformer", fontsize=9, ha="center", color="#553c9a", fontweight="semibold")

    # Arrow connections to MoT
    ax.annotate("", xy=(3.0, 4.5), xytext=(2.5, 4.5), arrowprops=dict(arrowstyle="->", color="#2b6cb0", lw=1.5))
    ax.annotate("", xy=(4.7, 4.5), xytext=(4.2, 4.5), arrowprops=dict(arrowstyle="->", color="#2b6cb0", lw=1.5))
    ax.annotate("", xy=(4.7, 2.8), xytext=(2.5, 2.8), arrowprops=dict(arrowstyle="->", color="#e53e3e", lw=1.5))

    # Output Heads
    box_dyn_head = patches.FancyBboxPatch((7.7, 4.3), 1.8, 1.3, boxstyle="round,pad=0.15", ec="#2b6cb0", fc="#ebf8ff", lw=1.5)
    ax.add_patch(box_dyn_head)
    ax.text(8.6, 5.15, "Dynamics Head", fontsize=10, fontweight="bold", ha="center", color="#2b6cb0")
    ax.text(8.6, 4.65, "Predicts: ẑ_{t+1}\nL_state = ||ẑ - z||²", fontsize=8.5, ha="center", color="#2c5282")

    box_act_head = patches.FancyBboxPatch((7.7, 2.0), 1.8, 1.4, boxstyle="round,pad=0.15", ec="#c53030", fc="#fff5f5", lw=1.5)
    ax.add_patch(box_act_head)
    ax.text(8.6, 2.95, "Flow Policy Head", fontsize=10, fontweight="bold", ha="center", color="#c53030")
    ax.text(8.6, 2.4, "Predicts: Flow v_θ\nL_act = ||v - v*||²", fontsize=8.5, ha="center", color="#9b2c2c")

    ax.annotate("", xy=(7.7, 5.0), xytext=(7.2, 4.5), arrowprops=dict(arrowstyle="->", color="#2b6cb0", lw=1.5))
    ax.annotate("", xy=(7.7, 2.7), xytext=(7.2, 2.7), arrowprops=dict(arrowstyle="->", color="#e53e3e", lw=1.5))

    # Bottom Composite Loss banner
    banner = patches.FancyBboxPatch((1.5, 0.4), 7.0, 0.9, boxstyle="round,pad=0.15", ec="#805ad5", fc="#f3e8ff", lw=1.5)
    ax.add_patch(banner)
    ax.text(5.0, 0.85, "Joint Optimization:   L_total = L_state + λ · L_action", fontsize=11, fontweight="bold", ha="center", color="#44337a")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")

def create_decoupled_diagram(save_path):
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # Title
    ax.text(5, 6.6, "2. Decoupled Architecture: LeWM + Plug-and-Play Policy", fontsize=15, fontweight="bold", ha="center", color="#1a1a2e")
    ax.text(5, 6.25, "Modular separation: policy provides search proposals; pure JEPA evaluates & refines", fontsize=11, ha="center", color="#4a4a5a", style="italic")

    # Module 1: Policy Prior (Top)
    box_pol = patches.FancyBboxPatch((0.5, 3.7), 4.0, 2.2, boxstyle="round,pad=0.2", ec="#e53e3e", fc="#fff5f5", lw=1.8)
    ax.add_patch(box_pol)
    ax.text(2.5, 5.45, "Module A: Flow Policy Prior π_θ", fontsize=11, fontweight="bold", ha="center", color="#c53030")
    ax.text(2.5, 4.8, "Trained on Offline Demonstrations\nvia Flow Matching (L_action)", fontsize=9, ha="center", color="#742a2a")
    ax.text(2.5, 4.05, "Generates K Action Candidate Sequences\n(Raw Physical Space: A = [a_1, ..., a_H])", fontsize=8.5, ha="center", color="#9b2c2c", fontweight="semibold")

    # Interface Arrow
    ax.annotate("", xy=(5.5, 4.8), xytext=(4.5, 4.8), arrowprops=dict(arrowstyle="->", color="#e53e3e", lw=2.5))
    ax.text(5.0, 5.15, "K Action\nProposals", fontsize=9, ha="center", color="#c53030", fontweight="bold")

    # Module 2: Pure World Model (Bottom)
    box_wm = patches.FancyBboxPatch((0.5, 0.8), 4.0, 2.4, boxstyle="round,pad=0.2", ec="#3182ce", fc="#ebf8ff", lw=1.8)
    ax.add_patch(box_wm)
    ax.text(2.5, 2.75, "Module B: Latent World Model (LeWM)", fontsize=11, fontweight="bold", ha="center", color="#2b6cb0")
    ax.text(2.5, 2.05, "Pure Latent JEPA Dynamics Model\nTrained strictly on L_state (L_action = 0)", fontsize=9, ha="center", color="#2c5282")
    ax.text(2.5, 1.3, "Predicts Latent Evolution: ẑ_{t+H} = f(z_t, A)\nZero co-training with policy head", fontsize=8.5, ha="center", color="#2b6cb0", fontweight="semibold")

    # Module 3: Test-Time Planner / Refiner (Right)
    box_plan = patches.FancyBboxPatch((5.8, 1.5), 3.8, 4.4, boxstyle="round,pad=0.2", ec="#2f855a", fc="#f0fff4", lw=2)
    ax.add_patch(box_plan)
    ax.text(7.7, 5.4, "Test-Time Controller", fontsize=12, fontweight="bold", ha="center", color="#22543d")
    ax.text(7.7, 5.0, "(Search-Space Truncation)", fontsize=9.5, ha="center", color="#276749", style="italic")

    # Step 1: Unroll
    box_step1 = patches.FancyBboxPatch((6.1, 3.8), 3.2, 0.9, boxstyle="round,pad=0.1", ec="#38a169", fc="#ffffff", lw=1.2)
    ax.add_patch(box_step1)
    ax.text(7.7, 4.4, "1. Latent Rollout & Scoring", fontsize=9, fontweight="bold", ha="center", color="#22543d")
    ax.text(7.7, 4.0, "Score: J(A) = ||ẑ_{t+H} - z_g||²", fontsize=8.5, ha="center", color="#2d3748")

    # Step 2: Refine / Pick
    box_step2 = patches.FancyBboxPatch((6.1, 2.5), 3.2, 1.0, boxstyle="round,pad=0.1", ec="#38a169", fc="#ffffff", lw=1.2)
    ax.add_patch(box_step2)
    ax.text(7.7, 3.15, "2. Action Refinement (Grad / CEM)", fontsize=9, fontweight="bold", ha="center", color="#22543d")
    ax.text(7.7, 2.7, "A* = A - η ∇_A ||ẑ_{t+H} - z_g||²", fontsize=8.5, ha="center", color="#2d3748")

    # Step 3: Execute
    box_step3 = patches.FancyBboxPatch((6.1, 1.7), 3.2, 0.6, boxstyle="round,pad=0.1", ec="#38a169", fc="#c6f6d5", lw=1.2)
    ax.add_patch(box_step3)
    ax.text(7.7, 1.95, "3. Execute Plan in Environment", fontsize=9, fontweight="bold", ha="center", color="#22543d")

    # Connect LeWM to Controller
    ax.annotate("", xy=(5.8, 2.0), xytext=(4.5, 2.0), arrowprops=dict(arrowstyle="->", color="#3182ce", lw=2.5))
    ax.text(5.15, 2.3, "Dynamics\nRollout", fontsize=8.5, ha="center", color="#2b6cb0", fontweight="bold")

    # Connect Refinement Gradient
    ax.annotate("", xy=(6.5, 3.5), xytext=(6.5, 3.8), arrowprops=dict(arrowstyle="<-", color="#276749", lw=1.5))

    # Bottom Takeaway banner
    banner = patches.FancyBboxPatch((1.0, 0.1), 8.0, 0.55, boxstyle="round,pad=0.1", ec="#2f855a", fc="#e6fffa", lw=1.2)
    ax.add_patch(banner)
    ax.text(5.0, 0.35, "Clean Modularity: Policy truncates the search space; LeWM refines physics.", fontsize=9.5, fontweight="bold", ha="center", color="#234e52")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    out_dir = "/Users/sarthak/lewam/ood_graphs"
    brain_dir = "/Users/sarthak/.gemini/antigravity/brain/e7b6f875-11e2-4f0f-9a08-f4452b76bcfa"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(brain_dir, exist_ok=True)

    lewam_p = os.path.join(out_dir, "architecture_lewam.png")
    decoupled_p = os.path.join(out_dir, "architecture_decoupled.png")
    
    create_lewam_diagram(lewam_p)
    create_decoupled_diagram(decoupled_p)

    shutil.copy(lewam_p, os.path.join(brain_dir, "architecture_lewam.png"))
    shutil.copy(decoupled_p, os.path.join(brain_dir, "architecture_decoupled.png"))
