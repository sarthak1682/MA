#!/usr/bin/env python3
"""Ablation: Evaluate LeWM Latent Dynamics paired with LeWAM's Policy Prior.

Tests whether the OOD performance gap on AnyGoal is driven by:
(1) Search-space truncation (having a policy prior to propose valid candidates)
vs.
(2) Joint Action-World Model representation (MoT co-training).

Modes evaluated:
- policy: LeWAM flow-matching policy prior alone (no world model scoring)
- best_of_k: K=32 policy proposals scored by LeWM latent dynamics (||z_hat^LeWM - z_goal^LeWM||^2)
- cem_policy: 3 iterations of CEM with LeWM dynamics seeded by the best policy proposal
- cem_zero: CEM with LeWM dynamics initialized from zero (reproducing AnyGoal pure LeWM)
- grad: Adam gradient descent on policy proposal through differentiable LeWM dynamics
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import anygoal  # noqa: F401 - registers AnyGoal environments
import h5py
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import stable_worldmodel.data.formats.hdf5  # noqa: F401
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from anygoal.envs.cube_hop.env import (
    add_cube_evaluation_metrics,
    prepare_cube_evaluation,
)
from anygoal.resources import resource_path
from anygoal.runners.plan.planning_lewm import load_lewm_cost_model
from lewam import views as lewam_views
from lewam.eval.episodes import get_dataset, img_transform, sample_eval_episodes
from lewam.eval.loaders import load_lewam
from lewam.eval.policy import LeWAMPolicy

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
    "tworoom": ("tworoom", "tworoom.yaml", "lewam-tworoom", "lewm-tworoom"),
    "tworoom_route": ("tworoom", "tworoom_route.yaml", "lewam-tworoom", "lewm-tworoom"),
    "pusht": ("pusht", "pusht.yaml", "lewam-pusht", "lewm-pusht"),
    "avoidt": ("pusht", "avoidt.yaml", "lewam-pusht", "lewm-pusht"),
    "avoidt_fresh60": ("pusht", "avoidt.yaml", "lewam-pusht", "lewm-pusht"),
    "stackt": ("pusht", "stackt.yaml", "lewam-pusht", "lewm-pusht"),
    "pusht_antigoal": ("pusht", "push_t_antigoal.yaml", "lewam-pusht", "lewm-pusht"),
    "cube": ("cube", "cube.yaml", "lewam-cube", "lewm-cube"),
    "cube_hop": ("cube", "cube_hop.yaml", "lewam-cube", "lewm-cube"),
    "cube_diagonal": ("cube", "cube_diagonal.yaml", "lewam-cube", "lewm-cube"),
}

MODES = (
    "policy",
    "best_of_k",
    "cem_policy",
    "cem_zero",
    "grad",
)


class LeWMWithPolicyPlanner(LeWAMPolicy):
    """Hybrid Controller: LeWAM Flow-Matching Policy Prior + LeWM Latent Dynamics Evaluator."""

    def __init__(
        self,
        lewam_model,
        lewm_model,
        lewam_cfg: dict,
        plan_mode: str = "best_of_k",
        num_proposals: int = 32,
        cem_iters: int = 3,
        cem_elites: int = 6,
        cem_std: float = 0.5,
        grad_steps: int = 5,
        grad_lr: float = 0.05,
        *args,
        **kwargs,
    ):
        super().__init__(lewam_model, lewam_cfg, *args, **kwargs)
        self.lewm_model = lewm_model.eval()
        self.plan_mode = plan_mode
        self.num_proposals = num_proposals
        self.cem_iters = cem_iters
        self.cem_elites = cem_elites
        self.cem_std = cem_std
        self.grad_steps = grad_steps
        self.grad_lr = grad_lr
        self.type = f"lewm_with_policy_{plan_mode}"
        print(f"[LeWM+Policy] Initialized mode={plan_mode} K={num_proposals} iters={cem_iters}", flush=True)

    def _repeated_goal_inputs(self, z_goal: torch.Tensor, h_norm: torch.Tensor | None, repeat: int) -> dict:
        """The policy's goal inputs with each env's row repeated `repeat` times."""
        if not getattr(self.model, "goal_cond", True):
            return {}
        return dict(
            z_goal=z_goal.repeat_interleave(repeat, 0),
            h_norm=h_norm.repeat_interleave(repeat, 0) if h_norm is not None else None,
        )

    def _score_candidates_with_lewm(
        self,
        candidates: torch.Tensor,
        z_t: torch.Tensor,
        z_g: torch.Tensor,
        n_envs: int,
        k_proposals: int,
    ) -> torch.Tensor:
        """Score candidate action chunks via LeWM latent forward prediction.

        candidates: (n_envs, k_proposals, fs, action_dim)
        z_t: (n_envs, 1, embed_dim)
        z_g: (n_envs, 1, embed_dim)
        Returns:
            cost: (n_envs, k_proposals)
        """
        fs = self.frameskip
        action_dim = self.action_dim
        cand_flat = candidates.reshape(n_envs * k_proposals, 1, fs * action_dim)
        act_emb = self.lewm_model.action_encoder(cand_flat)
        z_hist = z_t.repeat_interleave(k_proposals, 0)
        pred_z = self.lewm_model.predict(z_hist, act_emb)[:, -1:]
        zg_rep = z_g.repeat_interleave(k_proposals, 0)
        cost = ((pred_z - zg_rep) ** 2).sum(dim=-1).squeeze(-1).view(n_envs, k_proposals)
        return cost

    def _propose(
        self,
        info_dict: dict,
        replan: list[int],
        history: torch.Tensor,
        history_pad: torch.Tensor,
    ) -> torch.Tensor:
        n_envs = len(replan)
        num_proposals = self.num_proposals
        fs = self.frameskip
        action_dim = self.action_dim
        generator = self._flow_generator(self.device)

        # 1. Pure Policy Prior Mode: directly sample 1 chunk
        if self.plan_mode == "policy":
            goal = {}
            if self.goal_type != "none":
                goal = dict(z_goal=self._goal_latents(info_dict, replan), h_norm=self._h_norm(replan))
            actions = self.model.predict_actions(history, history_pad, generator=generator, **goal)
            return actions[:, :self.num_exec_actions]

        # 2. Extract and encode current observation and goal with LeWM
        pixels_t = torch.stack([self._frames[i][int(self._step[i])] for i in replan]).to(self.device)
        if pixels_t.ndim == 5:
            pixels_t = pixels_t[:, 0]  # first view if multi-view
        if pixels_t.ndim == 4:
            pixels_t = pixels_t.unsqueeze(1)  # (n_envs, 1, C, H, W)

        pixels_g = info_dict["goal"][replan].to(self.device)
        if pixels_g.ndim == 5:
            pixels_g = pixels_g[:, 0]
        if pixels_g.ndim == 4:
            pixels_g = pixels_g.unsqueeze(1)  # (n_envs, 1, C, H, W)

        with torch.no_grad():
            z_t = self.lewm_model.encode({"pixels": pixels_t})["emb"]  # (n_envs, 1, embed_dim)
            z_g = self.lewm_model.encode({"pixels": pixels_g})["emb"]  # (n_envs, 1, embed_dim)

        # 3. Handle CEM-Zero (pure dynamics search without policy prior)
        if self.plan_mode == "cem_zero":
            with torch.no_grad():
                mean = torch.zeros(n_envs, fs, action_dim, device=self.device)
                best_plan = mean.clone()
                best_cost = torch.full((n_envs,), float("inf"), device=self.device)
                std = torch.full_like(mean, self.cem_std)
                for _ in range(self.cem_iters):
                    noise = torch.randn(n_envs, num_proposals, fs, action_dim, device=self.device, generator=generator)
                    candidates = mean.unsqueeze(1) + std.unsqueeze(1) * noise
                    candidates[:, 0] = mean
                    cost = self._score_candidates_with_lewm(candidates, z_t, z_g, n_envs, num_proposals)
                    round_cost, round_cheapest = cost.min(dim=1)
                    better = round_cost < best_cost
                    best_plan[better] = candidates[torch.arange(n_envs), round_cheapest][better]
                    best_cost = torch.minimum(round_cost, best_cost)
                    elites_idx = cost.topk(min(self.cem_elites, num_proposals), dim=1, largest=False).indices
                    elites = candidates[torch.arange(n_envs)[:, None], elites_idx]
                    mean = elites.mean(dim=1)
                    std = elites.std(dim=1, correction=0).clamp_min(0.02)
                return best_plan

        # 4. Generate K candidate chunks from LeWAM policy prior
        z_goal = self._goal_latents(info_dict, replan)
        h_norm = self._h_norm(replan)
        history_rep = history.repeat_interleave(num_proposals, 0)
        pad_rep = history_pad.repeat_interleave(num_proposals, 0)
        goal_rep = self._repeated_goal_inputs(z_goal, h_norm, num_proposals)

        with torch.no_grad():
            cand_actions = self.model.predict_actions(history_rep, pad_rep, generator=generator, **goal_rep)
            # cand_actions: (n_envs * num_proposals, num_actions_pred, action_dim)
            cand_actions = cand_actions[:, :fs].view(n_envs, num_proposals, fs, action_dim)

        # 5. Best-of-K: rank policy proposals with LeWM dynamics
        if self.plan_mode == "best_of_k":
            with torch.no_grad():
                cost = self._score_candidates_with_lewm(cand_actions, z_t, z_g, n_envs, num_proposals)
                cheapest = cost.argmin(dim=1)
                best_plan = cand_actions[torch.arange(n_envs), cheapest]
                return best_plan

        # 6. CEM-Policy: warm-start CEM with best policy candidate and refine with LeWM
        if self.plan_mode == "cem_policy":
            with torch.no_grad():
                cost = self._score_candidates_with_lewm(cand_actions, z_t, z_g, n_envs, num_proposals)
                cheapest = cost.argmin(dim=1)
                mean = cand_actions[torch.arange(n_envs), cheapest].clone()
                best_plan = mean.clone()
                best_cost = cost[torch.arange(n_envs), cheapest].clone()
                std = torch.full_like(mean, self.cem_std)

                for _ in range(self.cem_iters):
                    noise = torch.randn(n_envs, num_proposals, fs, action_dim, device=self.device, generator=generator)
                    candidates = mean.unsqueeze(1) + std.unsqueeze(1) * noise
                    candidates[:, 0] = mean
                    c_cost = self._score_candidates_with_lewm(candidates, z_t, z_g, n_envs, num_proposals)
                    round_cost, round_cheapest = c_cost.min(dim=1)
                    better = round_cost < best_cost
                    best_plan[better] = candidates[torch.arange(n_envs), round_cheapest][better]
                    best_cost = torch.minimum(round_cost, best_cost)
                    elites_idx = c_cost.topk(min(self.cem_elites, num_proposals), dim=1, largest=False).indices
                    elites = candidates[torch.arange(n_envs)[:, None], elites_idx]
                    mean = elites.mean(dim=1)
                    std = elites.std(dim=1, correction=0).clamp_min(0.02)
                return best_plan

        # 7. Grad: gradient descent on the best policy proposal through LeWM
        if self.plan_mode == "grad":
            with torch.no_grad():
                cost = self._score_candidates_with_lewm(cand_actions, z_t, z_g, n_envs, num_proposals)
                cheapest = cost.argmin(dim=1)
                warm_plan = cand_actions[torch.arange(n_envs), cheapest].clone()

            plan = warm_plan.clone().requires_grad_(True)
            optimizer = torch.optim.Adam([plan], lr=self.grad_lr)
            best_plan = warm_plan.clone()
            best_cost = cost[torch.arange(n_envs), cheapest].clone()
            zg_rep = z_g.repeat_interleave(1, 0)
            zt_rep = z_t.repeat_interleave(1, 0)

            with torch.enable_grad():
                for it in range(self.grad_steps + 1):
                    cand_flat = plan.reshape(n_envs, 1, fs * action_dim)
                    act_emb = self.lewm_model.action_encoder(cand_flat)
                    pred_z = self.lewm_model.predict(zt_rep, act_emb)[:, -1:]
                    g_cost = ((pred_z - zg_rep) ** 2).sum(dim=-1).squeeze(-1)
                    with torch.no_grad():
                        better = g_cost < best_cost
                        best_plan[better] = plan.detach()[better]
                        best_cost = torch.minimum(g_cost.detach(), best_cost)
                    if it == self.grad_steps:
                        break
                    loss = g_cost.sum()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            return best_plan.detach()

        raise ValueError(f"Unknown plan_mode: {self.plan_mode}")


def run_ablation_task(
    task_name: str,
    modes: list[str],
    args: argparse.Namespace,
    model_cache: dict[str, tuple[object, dict]],
    lewm_cache: dict[str, object],
) -> None:
    base_family, yaml_name, lewam_ckpt, lewm_ckpt = TASK_MAP[task_name]
    task_cfg = OmegaConf.load(resource_path("plan", "lewm", yaml_name))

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

    # Load LeWAM policy model
    if lewam_ckpt not in model_cache:
        print(f"[Loading LeWAM] {lewam_ckpt} ...", flush=True)
        model, model_cfg = load_lewam(lewam_ckpt, which="best")
        model = model.to(args.device).eval().requires_grad_(False)
        model_cache[lewam_ckpt] = (model, model_cfg)
    lewam_model, lewam_model_cfg = model_cache[lewam_ckpt]

    # Load LeWM dynamics model
    if lewm_ckpt not in lewm_cache:
        print(f"[Loading LeWM] {lewm_ckpt} ...", flush=True)
        lewm_yaml = OmegaConf.load(resource_path("plan", "lewm", f"{base_family}.yaml"))
        lewm_weights = args.storage_root / "checkpoints" / lewm_ckpt / "weights.pt"
        lewm_yaml.model.checkpoint = str(lewm_weights)
        lewm_model = load_lewm_cost_model(lewm_yaml, "")
        lewm_model = lewm_model.to(args.device).eval().requires_grad_(False)
        lewm_cache[lewm_ckpt] = lewm_model
    lewm_model = lewm_cache[lewm_ckpt]

    # Load Dataset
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

    extra_views = lewam_views.extra_cameras(lewam_views.columns(lewam_model_cfg.get("views")))
    world = swm.World(
        **world_cfg,
        image_shape=(img_size, img_size),
        **({"extra_views": extra_views} if extra_views else {}),
    )

    raw_callables = OmegaConf.to_container(task_cfg.eval.get("callables"), resolve=True)
    callables = prepare_cube_evaluation(world, raw_callables)
    transform = {"pixels": img_transform(img_size), "goal": img_transform(img_size)}

    frameskip = int(lewam_model_cfg["fs"])
    h0 = (np.asarray(goal_offsets, np.float64) / frameskip if goal_offsets is not None
          else float(goal_offset) / frameskip)

    for mode in pending_modes:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        policy = LeWMWithPolicyPlanner(
            lewam_model=lewam_model,
            lewm_model=lewm_model,
            lewam_cfg=lewam_model_cfg,
            plan_mode=mode,
            num_proposals=args.num_proposals,
            cem_iters=args.cem_iters,
            cem_elites=args.cem_elites,
            cem_std=args.cem_std,
            frameskip=frameskip,
            action_dim=int(lewam_model_cfg["action_raw_dim"]),
            h0=h0,
            transform=transform,
            flow_seed=args.seed,
        )
        world.set_policy(policy)

        print(f"\n>>> Running Ablation: task={task_name} mode={mode} seed={args.seed} episodes={args.num_episodes} ...", flush=True)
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
            "lewam_checkpoint": str(args.storage_root / "checkpoints" / lewam_ckpt / "lewam_best.pt"),
            "lewm_checkpoint": str(args.storage_root / "checkpoints" / lewm_ckpt / "weights.pt"),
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
        for k, v in metrics.items():
            if k == "success_rate":
                continue
            if isinstance(v, (int, float, np.floating, np.integer)):
                summary[k] = float(v)

        out_dir = args.output_root / f"offset_{goal_offset}" / task_name / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"seed_{args.seed}.json"
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"[DONE ABLATION] task={task_name} mode={mode} seed={args.seed} "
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
    parser.add_argument("--task", choices=sorted(TASK_MAP), default="avoidt")
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASK_MAP), default=None)
    parser.add_argument("--mode", choices=MODES, default=None)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--goal-offset", type=int, default=None)
    parser.add_argument("--eval-budget", type=int, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--num-proposals", type=int, default=32)
    parser.add_argument("--cem-iters", type=int, default=3)
    parser.add_argument("--cem-elites", type=int, default=6)
    parser.add_argument("--cem-std", type=float, default=0.5)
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
        default=Path("/nfs/data5/parikh/lewam_ood/results/planning_lewm_with_policy"),
    )
    args = parser.parse_args()

    os.environ["STABLEWM_HOME"] = str(args.storage_root)
    tasks = args.tasks if args.tasks else [args.task]
    modes = args.modes if args.modes else ([args.mode] if args.mode else list(MODES))

    model_cache: dict[str, tuple[object, dict]] = {}
    lewm_cache: dict[str, object] = {}

    for task_name in tasks:
        run_ablation_task(task_name, modes, args, model_cache, lewm_cache)


if __name__ == "__main__":
    main()
