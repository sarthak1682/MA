import glob
import json
import subprocess
from pathlib import Path

for p in sorted(glob.glob("/nfs/data5/parikh/lewam_ood/results/planning_lewm_with_policy_v2_n150/offset_25/cube*/*/seed_0.json")):
    d = json.load(open(p))
    t = d["task"]
    m = d["mode"]
    c3 = d.get("cube_hop_criterion_3_success_rate", 0.0)
    orig = d.get("original_cube_success_rate", 0.0)
    print(f"{t:14s} | {m:15s} | c3={c3:6.2f}% | orig={orig:6.2f}%")

p_lewam = Path("/home/stud/parikh/MA/ood_gen/eval_lewam_planning.py")
txt = p_lewam.read_text()
if "best_of_k_rand" not in txt:
    txt = txt.replace('"best_of_k",', '"best_of_k",\n    "best_of_k_rand",')
    txt = txt.replace(
        'if mode == "best_of_k":\n        base["plan_mode"] = "best_of_k"',
        'if mode == "best_of_k":\n        base["plan_mode"] = "best_of_k"\n    elif mode == "best_of_k_rand":\n        base["plan_mode"] = "best_of_k"\n        base["plan_random_candidates"] = True',
    )
if 'elif task_name == "cube_hop" and "cube_hop_criterion_3" in metrics:' in txt:
    txt = txt.replace(
        'elif task_name == "cube_hop" and "cube_hop_criterion_3" in metrics:',
        'elif task_name in ("cube", "cube_hop", "cube_diagonal") and "cube_hop_criterion_3" in metrics:',
    )
p_lewam.write_text(txt)

maj_sh = Path("/home/stud/parikh/MA/ood_gen/run_lewam_rand_major.sh")
maj_sh.write_text("""#!/bin/bash
#SBATCH --job-name=lewam_rand_maj
#SBATCH --partition=major
#SBATCH --qos=major_student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/lewam_rand_major_%j.log

set -e
export STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage
export ANYGOAL_HOME=/nfs/data5/parikh/lewam_ood/anygoal_home
export LEWM_SOURCE_ROOT=/nfs/data5/parikh/lewam_ood/anygoal_home/sources/lewm
export HF_HOME=/nfs/data5/parikh/lewam_ood/hf_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:$HOME/.local/bin:$PATH

for task in avoidt stackt pusht_antigoal cube_hop cube_diagonal tworoom_route; do
    python /home/stud/parikh/MA/ood_gen/eval_lewam_planning.py --task "$task" --modes best_of_k_rand --seed 0 --num-episodes 150 --output-root /nfs/data5/parikh/lewam_ood/results/planning_n150
done
""")
maj_sh.chmod(0o755)

min_sh = Path("/home/stud/parikh/MA/ood_gen/run_lewam_rand_minor.sh")
min_sh.write_text("""#!/bin/bash
#SBATCH --job-name=lewam_rand_min
#SBATCH --partition=minor
#SBATCH --qos=minor_student_prio
#SBATCH --exclude=worker-minor-3,worker-minor-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/data5/parikh/lewam_ood/logs/lewam_rand_minor_%j.log

set -e
export STABLEWM_HOME=/nfs/data5/parikh/lewam_ood/storage
export ANYGOAL_HOME=/nfs/data5/parikh/lewam_ood/anygoal_home
export LEWM_SOURCE_ROOT=/nfs/data5/parikh/lewam_ood/anygoal_home/sources/lewm
export HF_HOME=/nfs/data5/parikh/lewam_ood/hf_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PATH=/nfs/data5/parikh/lewam_ood/.venv/bin:$HOME/.local/bin:$PATH

for task in pusht tworoom cube; do
    python /home/stud/parikh/MA/ood_gen/eval_lewam_planning.py --task "$task" --modes best_of_k_rand --seed 0 --num-episodes 150 --output-root /nfs/data5/parikh/lewam_ood/results/planning_n150
done
""")
min_sh.chmod(0o755)

subprocess.run(["sbatch", str(maj_sh)], check=True)
subprocess.run(["sbatch", str(min_sh)], check=True)
