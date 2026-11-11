#!/usr/bin/env python3
"""Evaluate LeWAM closed-loop control (Policy, Best-of-K, Grad, Steer, CEM) on AnyGoal base and OOD tasks."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import time
from pathlib import Path

import anygoal  # noqa: F401 - registers AnyGoal environments
import h5py
import numpy as np
import stable_worldmodel as swm
import stable_worldmodel.data.formats.hdf5  # noqa: F401
import torch
from anygoal.envs.cube_hop.env import (
    add_cube_evaluation_metrics,
    prepare_cube_evaluation,
)
from anygoal.resources import resource_path
from lewam import views as lewam_views
from lewam.eval.build import build_policy
from lewam.eval.episodes import get_dataset, img_transform, sample_eval_episodes
from lewam.eval.loaders import load_lewam
from omegaconf import OmegaConf

ENV_MODULES = {
    "swm/RoboMimicGC-v0": "lewam.envs.robomimic_gc_env",
    "swm/OGBCube-v0": "lewam.envs.cube_env",
    "swm/DexMimicGen-v0": "lewam.envs.dexmimicgen_env",
    "swm/ReacherVisibleTargetDMControl-v0": "lewam.envs.reacher_visible_target_env",
    "swm/OGBScene-v0": "lewam.envs.scene_env",
    "swm/OGBPuzzle-v0": "lewam.envs.puzzle_env",
    "swm/PointMaze-v0": "lewam.envs.pointmaze_env",
}

TASK_MAP = {
    "tworoom": ("tworoom", "tworoom.yaml", "lewam-tworoom"),
    "tworoom_route": ("tworoom", "tworoom_route.yaml", "lewam-tworoom"),
    "pusht": ("pusht", "pusht.yaml", "lewam-pusht"),
    "avoidt": ("pusht", "avoidt.yaml", "lewam-pusht"),
    "avoidt_fresh60": ("pusht", "avoidt.yaml", "lewam-pusht"),
    "stackt": ("pusht", "stackt.yaml", "lewam-pusht"),
    "pusht_antigoal": ("pusht", "push_t_antigoal.yaml", "lewam-pusht"),
    "cube": ("cube", "cube.yaml", "lewam-cube"),
    "cube_hop": ("cube", "cube_hop.yaml", "lewam-cube"),
    "cube_diagonal": ("cube", "cube_diagonal.yaml", "lewam-cube"),
}

MODES = (
    "policy",
    "best_of_k",
    "best_of_k_rand",
    "grad",
    "cem_policy",
    "cem_zero",
    "cem_zero_h5",
    "steer",
)


def make_eval_cfg(mode: str, goal_offset: int, eval_budget: int, num_eval: int, img_size: int = 224):
    """Build an OmegaConf eval config matching lewam/configs/eval/base.yaml."""
    base = {
        "num_eval": num_eval,
        "goal_offset_steps": goal_offset,
        "eval_budget": eval_budget,
        "img_size": img_size,
        "full_traj": False,
        "task_only": False,
        "random_start": True,
        "min_episode_len": 0,
        "mode": "lewam_policy" if mode == "policy" else "lewam_plan",
        "h0": None,
        "exec_actions": 0,
        "plan_mode": "grad",
        "num_proposals": 32,
        "rollout_steps": 1,
        "plan_random_candidates": False,
        "plan_goal_time": True,
        "grad_steps": 5,
        "grad_lr": 0.05,
        "grad_clip": 10.0,
        "grad_tr": 0.0,
        "grad_action_clip": 3.0,
        "grad_all_k": True,
        "steer_steps": 5,
        "steer_lr": 0.02,
        "steer_max_bias": 0.3,
        "steer_k": 0,
        "steer_env_batch": 25,
        "cem_iters": 3,
        "cem_elites": 6,
        "cem_std": 0.5,
        "cem_init": "policy",
    }
    if mode == "best_of_k":
        base["plan_mode"] = "best_of_k"
    elif mode == "best_of_k_rand":
        base["plan_mode"] = "best_of_k"
        base["plan_random_candidates"] = True
    elif mode == "grad":
        base["plan_mode"] = "grad"
    elif mode == "steer":
        base["plan_mode"] = "steer"
    elif mode == "cem_policy":
        base["plan_mode"] = "cem"
        base["cem_init"] = "policy"
    elif mode == "cem_zero":
        base["plan_mode"] = "cem"
        base["cem_init"] = "zero"
    elif mode == "cem_zero_h5":
        base["plan_mode"] = "cem"
        base["cem_init"] = "zero"
        base["rollout_steps"] = 5
        base["num_proposals"] = 300
        base["cem_iters"] = 30
        base["cem_elites"] = 30
        base["cem_std"] = 1.0
    return OmegaConf.create(base)


def run_task(
    task_name: str,
    modes: list[str],
    args: argparse.Namespace,
    model_cache: dict[str, tuple[object, dict]],
) -> None:
    base_family, yaml_name, ckpt_name = TASK_MAP[task_name]
    task_cfg = OmegaConf.load(resource_path("plan", "lewm", yaml_name))

    if task_name == "avoidt_fresh60":
        dataset_name = "avoidt_fresh60"
    else:
        dataset_name = args.dataset_name or str(task_cfg.eval.dataset_name)
    goal_offset = args.goal_offset or int(task_cfg.eval.goal_offset_steps)
    eval_budget = args.eval_budget or int(task_cfg.eval.eval_budget)
    if goal_offset >= 50 and eval_budget < goal_offset:
        eval_budget = 2 * goal_offset
    img_size = int(task_cfg.eval.get("img_size", 224))

    pending_modes = []
    for mode in modes:
        out_path = args.output_root / f"offset_{goal_offset}" / task_name / mode / f"seed_{args.seed}.json"
        if out_path.is_file() and not args.overwrite:
            data = json.loads(out_path.read_text())
            print(
                f"[SKIP - ALREADY DONE] task={task_name} mode={mode} seed={args.seed} "
                f"offset={goal_offset}: success_rate={data['success_rate']:.2f}%",
                flush=True,
            )
        else:
            pending_modes.append(mode)

    if not pending_modes:
        return

    world_cfg = OmegaConf.to_container(task_cfg.world, resolve=False)
    env_name = str(world_cfg["env_name"])
    if env_name in ENV_MODULES:
        importlib.import_module(ENV_MODULES[env_name])

    world_cfg["num_envs"] = args.num_episodes
    world_cfg["max_episode_steps"] = 2 * eval_budget

    if ckpt_name not in model_cache:
        model, model_cfg = load_lewam(ckpt_name, which="best")
        model = model.to(args.device).eval().requires_grad_(False)
        model_cache[ckpt_name] = (model, model_cfg)
    model, model_cfg = model_cache[ckpt_name]

    h5_path = args.storage_root / "datasets" / f"{dataset_name}.h5"
    with h5py.File(h5_path, "r") as h5:
        available_keys = set(h5.keys())
    raw_keys = list(task_cfg.dataset.get("keys_to_cache", ["action"]))
    keys_to_cache = [k for k in dict.fromkeys(["action", *raw_keys]) if k in available_keys]

    print(f"[Loading Dataset] task={task_name} dataset={dataset_name} keys={keys_to_cache} ...", flush=True)
    dataset = get_dataset(dataset_name, keys_to_cache=keys_to_cache, cache_dir=str(args.storage_root))

    episodes, starts, goal_offsets = sample_eval_episodes(
        dataset,
        num_eval=args.num_episodes,
        seed=args.seed,
        goal_offset_steps=goal_offset,
        full_traj=False,
        random_start=True,
        min_episode_len=0,
    )

    extra_views = lewam_views.extra_cameras(lewam_views.columns(model_cfg.get("views")))
    world = swm.World(
        **world_cfg,
        image_shape=(img_size, img_size),
        **({"extra_views": extra_views} if extra_views else {}),
    )

    raw_callables = OmegaConf.to_container(task_cfg.eval.get("callables"), resolve=True)
    callables = prepare_cube_evaluation(world, raw_callables)
    transform = {"pixels": img_transform(img_size), "goal": img_transform(img_size)}

    for mode in pending_modes:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        eval_cfg = make_eval_cfg(mode, goal_offset, eval_budget, args.num_episodes, img_size)
        if task_name in ("cube_hop", "cube_diagonal", "cube") and mode == "grad":
            eval_cfg.num_proposals = 16
        policy = build_policy(eval_cfg, model, model_cfg, args.seed, transform, goal_offsets)
        world.set_policy(policy)

        t0 = time.perf_counter()
        metrics = world.evaluate(
            dataset=dataset,
            start_steps=starts,
            goal_offset=goal_offset,
            eval_budget=eval_budget,
            episodes_idx=episodes,
            callables=callables,
            video=None,
        )
        elapsed = time.perf_counter() - t0
        raw_sr = metrics.get("success_rate")
        metrics = add_cube_evaluation_metrics(world, metrics)

        if task_name == "cube_hop" and "cube_hop_criterion_3" in metrics:
            success_rate = float(metrics["cube_hop_criterion_3"]["success_rate"])
        elif "success_rate" in metrics:
            success_rate = float(metrics["success_rate"])
        elif "original_cube_criterion" in metrics:
            success_rate = float(metrics["original_cube_criterion"]["success_rate"])
        else:
            success_rate = float(raw_sr)

        summary = {
            "task": task_name,
            "base_family": base_family,
            "env_name": env_name,
            "dataset_name": dataset_name,
            "checkpoint": str(args.storage_root / "checkpoints" / ckpt_name / "lewam_best.pt"),
            "mode": mode,
            "seed": args.seed,
            "num_episodes": args.num_episodes,
            "goal_offset_steps": goal_offset,
            "eval_budget": eval_budget,
            "success_rate": success_rate,
            "elapsed_sec": elapsed,
            "sec_per_episode": elapsed / max(args.num_episodes, 1),
        }
        if "original_cube_criterion" in metrics:
            summary["original_cube_success_rate"] = float(metrics["original_cube_criterion"]["success_rate"])
        if "cube_hop_criterion_3" in metrics:
            summary["cube_hop_criterion_3_success_rate"] = float(metrics["cube_hop_criterion_3"]["success_rate"])
        if "cube_final_errors" in metrics:
            summary["cube_final_errors_mean"] = {
                k: float(np.nanmean(v)) for k, v in metrics["cube_final_errors"].items()
            }
        for k, v in metrics.items():
            if k == "success_rate":
                continue
            if isinstance(v, (int, float, np.floating, np.integer)):
                summary[k] = float(v)
            elif isinstance(v, np.ndarray) and v.ndim <= 1:
                summary[f"{k}_mean"] = float(np.nanmean(v))

        out_dir = args.output_root / f"offset_{goal_offset}" / task_name / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"seed_{args.seed}.json"
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"[DONE] task={task_name} mode={mode} seed={args.seed} "
            f"offset={goal_offset}: success_rate={success_rate:.2f}% ({elapsed:.1f}s) -> {out_path}",
            flush=True,
        )

    try:
        world.close()
    except Exception:
        pass
    del dataset, world
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASK_MAP), default=None)
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASK_MAP), default=None)
    parser.add_argument("--mode", choices=MODES, default=None)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--goal-offset", type=int, default=None)
    parser.add_argument("--eval-budget", type=int, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=Path("/nfs/data5/parikh/lewam_ood/storage"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/nfs/data5/parikh/lewam_ood/results/planning"),
    )
    args = parser.parse_args()

    os.environ["STABLEWM_HOME"] = str(args.storage_root)
    tasks = args.tasks if args.tasks else ([args.task] if args.task else list(TASK_MAP))
    modes = args.modes if args.modes else ([args.mode] if args.mode else list(MODES))

    model_cache: dict[str, tuple[object, dict]] = {}
    for task_name in tasks:
        run_task(task_name, modes, args, model_cache)

    # Also ensure cube_hop (offset=25) is completed in the same job if this was the offset=100 stage
    if args.goal_offset == 100:
        args.goal_offset = 25
        run_task("cube_hop", modes, args, model_cache)


if __name__ == "__main__":
    main()
