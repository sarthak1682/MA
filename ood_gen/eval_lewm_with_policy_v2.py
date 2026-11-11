#!/usr/bin/env python3
"""Protocol-Corrected Ablation (v2): Evaluate LeWM Latent Dynamics paired with LeWAM's Policy Prior.

Fixes all 4 protocol bugs identified in the Adversarial Scientific Audit of `eval_lewm_with_policy.py`:
1. Multi-Step Autoregressive Horizon (`rollout_steps = 5` blocks = 25 steps to `steps_to_goal`) & Exact Goal-Time Scoring:
   - Previously, `eval_lewm_with_policy.py` misinterpreted `rollout_steps=1` literally and only unrolled 1 block (5 steps), comparing z_hat_{t+5} directly to z_{t+25}.
   - Now matches `LeWAMPlanner`: unrolls `n_dyn_steps = min(rollout_steps, steps_to_goal)` blocks (up to 5 blocks = 25 env steps) and scores the predicted state at `goal_step_idx = steps_to_goal - 1`.
2. Full 3-Frame History Window (`history_size = 3`) in LeWM `ARPredictor`:
   - Previously, only 1 single frame (`pixels_t`) was passed to `lewm_model.predict`.
   - Now encodes up to 3 context frames `[t-10, t-5, t]` + 2 past executed action blocks `[a_{t-10:t-5}, a_{t-5:t}]` matching `JEPA.rollout` in `jepa.py`.
3. Symmetric `grad` Mode (`grad_all_k=True`, `grad_clip=10.0`, `grad_action_clip=3.0`):
   - Matches `LeWAMPlanner._gradient_plan` by refining all K=32 candidate plans in parallel with gradient clipping and [-3, 3] z-score action bounds.
4. Official AnyGoal Criterion 3 Across All Cube Tasks (`cube`, `cube_hop`, `cube_diagonal`):
   - Enforces `cube_hop_criterion_3` (cube pos <= 0.04m + EE pos <= 0.04m + EE yaw <= 0.10 rad) across all Cube tasks instead of falling back to Criterion 1 on `cube` and `cube_diagonal`.
5. Adds `best_of_k_rand` (K=32 random Gaussian proposals scored by multi-step LeWM) and `cem_zero_high` (K=300, iters=30) for clean search-space vs. dynamics disentanglement.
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
    "best_of_k_rand",
    "cem_zero_high",
)


class LeWMWithPolicyPlannerV2(LeWAMPolicy):
    """Protocol-Corrected Hybrid Controller: Multi-Step LeWAM Policy Proposals + 3-Frame Multi-Step LeWM JEPA Evaluator."""

    def __init__(
        self,
        lewam_model,
        lewm_model,
        lewam_cfg: dict,
        plan_mode: str = "best_of_k",
        num_proposals: int = 32,
        rollout_steps: int = 1,
        plan_goal_time: bool = True,
        cem_iters: int = 3,
        cem_elites: int = 6,
        cem_std: float = 0.5,
        grad_steps: int = 5,
        grad_lr: float = 0.05,
        grad_clip: float = 10.0,
        grad_action_clip: float = 3.0,
        grad_all_k: bool = True,
        lewm_history_size: int = 3,
        *args,
        **kwargs,
    ):
        super().__init__(lewam_model, lewam_cfg, *args, **kwargs)
        self.lewm_model = lewm_model.eval()
        self.plan_mode = plan_mode
        self.num_proposals = 300 if plan_mode == "cem_zero_high" else num_proposals
        self.cem_iters = 30 if plan_mode == "cem_zero_high" else cem_iters
        self.cem_elites = 30 if plan_mode == "cem_zero_high" else cem_elites
        self.cem_std = cem_std
        self.grad_steps = grad_steps
        self.grad_lr = grad_lr
        self.grad_clip = grad_clip
        self.grad_action_clip = grad_action_clip
        self.grad_all_k = grad_all_k
        self.plan_goal_time = plan_goal_time
        self.lewm_history_size = lewm_history_size

        # Match LeWAMPlanner: rollout_steps <= 1 means full goal horizon at episode start (e.g. 25 / 5 = 5 blocks)
        self.rollout_steps = (
            rollout_steps
            if rollout_steps > 1
            else max(1, int(round(float(np.max(np.asarray(self.h0, dtype=float))))))
        )
        self._past_act_blocks: dict[int, list[torch.Tensor]] = {}
        self._past_lewm_embs: dict[int, list[torch.Tensor]] = {}
        self.type = f"lewm_with_policy_v2_{plan_mode}"
        print(
            f"[LeWM+Policy V2] mode={plan_mode} K={self.num_proposals} rollout_steps={self.rollout_steps} "
            f"HS={self.lewm_history_size} cem_iters={self.cem_iters} grad_all_k={self.grad_all_k}",
            flush=True,
        )

    def _next_latent(self, z_imag: torch.Tensor) -> torch.Tensor:
        if self.model.num_views == 1:
            return z_imag[:, :1]
        return z_imag.view(z_imag.shape[0], self.model.num_views, self.model.num_states_pred, -1)[:, :, :1]

    @staticmethod
    def _slide_history(history: torch.Tensor, history_pad: torch.Tensor, next_latent: torch.Tensor):
        time_axis = history.dim() - 2
        history = torch.cat([history.narrow(time_axis, 1, history.shape[time_axis] - 1), next_latent], dim=time_axis)
        return history, torch.cat([history_pad[:, 1:], torch.zeros_like(history_pad[:, :1])], dim=1)

    def _goal_step_idx(self, steps_to_goal: torch.Tensor | None) -> torch.Tensor | None:
        if not self.plan_goal_time or steps_to_goal is None:
            return None
        return steps_to_goal.round().clamp(min=1.0, max=float(self.rollout_steps)).long() - 1

    def _dyn_steps_needed(self, steps_to_goal: torch.Tensor | None) -> int:
        if not self.plan_goal_time or steps_to_goal is None:
            return self.rollout_steps
        steps_to_last_goal = int(self._goal_step_idx(steps_to_goal).max().item()) + 1
        return max(1, min(self.rollout_steps, steps_to_last_goal))

    def _goal_inputs(self, z_goal: torch.Tensor, steps_to_goal: torch.Tensor | None, step: int, num_rows: int) -> dict:
        if not getattr(self.model, "goal_cond", True):
            return {}
        if steps_to_goal is None:
            h_norm = torch.zeros(num_rows, device=self.device)
        else:
            h_norm = (steps_to_goal - step).clamp(min=1.0).clamp(max=float(self.H_max)) / float(self.H_max)
        return dict(z_goal=z_goal, h_norm=h_norm)

    def _generate_multi_step_policy_proposals(
        self,
        history: torch.Tensor,
        history_pad: torch.Tensor,
        z_goal: torch.Tensor,
        steps_to_goal: torch.Tensor,
        n_envs: int,
        k_proposals: int,
        n_dyn_steps: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Generate K multi-step candidate action plans (n_envs, K, n_dyn_steps, fs, action_dim) from LeWAM policy prior."""
        fs = self.frameskip
        num_rows = n_envs * k_proposals
        history_rep = history.repeat_interleave(k_proposals, 0)
        pad_rep = history_pad.repeat_interleave(k_proposals, 0)
        goal_rep = z_goal.repeat_interleave(k_proposals, 0)
        steps_rep = steps_to_goal.repeat_interleave(k_proposals, 0)

        actions_per_step = []
        with torch.no_grad():
            for step in range(n_dyn_steps):
                action_noise = self.model.sample_action_noise(num_rows, self.device, generator)
                state_noise = (
                    self.model.sample_state_noise(num_rows, self.device, generator)
                    if self.model.state_head == "flow"
                    else None
                )
                actions = self.model.predict_actions(
                    history_rep,
                    pad_rep,
                    action_noise=action_noise,
                    **self._goal_inputs(goal_rep, steps_rep, step, num_rows),
                )[:, :fs]
                actions_per_step.append(actions)
                if step + 1 < n_dyn_steps:
                    pred_states = self.model.predict_states(history_rep, pad_rep, actions, state_noise=state_noise)
                    next_latent = self._next_latent(pred_states)
                    history_rep, pad_rep = self._slide_history(history_rep, pad_rep, next_latent)

        # Shape: (n_envs, k_proposals, n_dyn_steps, fs, action_dim)
        return torch.stack(actions_per_step, dim=1).view(n_envs, k_proposals, n_dyn_steps, fs, self.action_dim)

    def _encode_lewm_context_and_goal(self, info_dict: dict, replan: list[int]):
        """Encode current frame per replanning env, append to HS=3 LeWM embedding history, and encode goal."""
        hs = self.lewm_history_size

        for env_i in replan:
            if int(self._step[env_i]) == 0:
                self._past_act_blocks[env_i] = []
                self._past_lewm_embs[env_i] = []

        pixels_t = torch.stack([self._frames[i][int(self._step[i])] for i in replan]).to(self.device)
        if pixels_t.ndim == 5:
            pixels_t = pixels_t[:, 0]
        if pixels_t.ndim == 4:
            pixels_t = pixels_t.unsqueeze(1)  # (n_envs, 1, C, H, W)

        pixels_g = info_dict["goal"][replan].to(self.device)
        if pixels_g.ndim == 5:
            pixels_g = pixels_g[:, 0]
        if pixels_g.ndim == 4:
            pixels_g = pixels_g.unsqueeze(1)  # (n_envs, 1, C, H, W)

        with torch.no_grad():
            z_cur = self.lewm_model.encode({"pixels": pixels_t})["emb"][:, 0]  # (n_envs, D)
            z_g = self.lewm_model.encode({"pixels": pixels_g})["emb"][:, 0]  # (n_envs, D)

        for row_idx, env_i in enumerate(replan):
            self._past_lewm_embs.setdefault(env_i, []).append(z_cur[row_idx].detach())

        min_past = min(len(self._past_act_blocks.get(env_i, [])) for env_i in replan)
        min_embs = min(len(self._past_lewm_embs.get(env_i, [])) for env_i in replan)
        num_past = min(hs - 1, min_past, min_embs - 1)

        z_hist_list = []
        past_acts_per_env = []
        for env_i in replan:
            z_hist_list.append(torch.stack(self._past_lewm_embs[env_i][-(num_past + 1) :], dim=0))
            if num_past > 0:
                past_acts_per_env.append(torch.stack(self._past_act_blocks[env_i][-num_past:], dim=0))

        z_hist_init = torch.stack(z_hist_list, dim=0).to(self.device)  # (n_envs, num_past + 1, D)
        past_act_blocks = (
            torch.stack(past_acts_per_env, dim=0).to(self.device) if num_past > 0 else None
        )  # (n_envs, num_past, fs, action_dim)

        return z_hist_init, past_act_blocks, z_g

    def _rollout_lewm_cost(
        self,
        candidates: torch.Tensor,
        z_hist_init: torch.Tensor,
        past_act_blocks: torch.Tensor | None,
        z_g: torch.Tensor,
        goal_step_idx: torch.Tensor | None,
        n_envs: int,
        k_proposals: int,
    ) -> torch.Tensor:
        """Rollout LeWM ARPredictor autoregressively over `n_dyn_steps` with 3-frame sliding window.

        Args:
            candidates: (n_envs, k_proposals, n_dyn_steps, fs, action_dim)
            z_hist_init: (n_envs, H_init, D) where H_init = num_past + 1 (1..3)
            past_act_blocks: (n_envs, num_past, fs, action_dim) or None
            z_g: (n_envs, D)
            goal_step_idx: (n_envs * k_proposals,) index of goal step per row
        Returns:
            cost: (n_envs, k_proposals)
        """
        fs = self.frameskip
        action_dim = self.action_dim
        hs = self.lewm_history_size
        n_dyn_steps = candidates.shape[2]
        num_rows = n_envs * k_proposals

        emb = z_hist_init.repeat_interleave(k_proposals, dim=0)  # (num_rows, H_init, D)
        cand_flat = candidates.reshape(num_rows, n_dyn_steps, fs * action_dim)

        if past_act_blocks is not None and past_act_blocks.shape[1] > 0:
            past_flat = past_act_blocks.reshape(n_envs, -1, fs * action_dim).repeat_interleave(k_proposals, dim=0)
            all_act_flat = torch.cat([past_flat, cand_flat], dim=1)  # (num_rows, num_past + n_dyn_steps, fs*action_dim)
            num_past = past_act_blocks.shape[1]
        else:
            all_act_flat = cand_flat
            num_past = 0

        all_act_emb = self.lewm_model.action_encoder(all_act_flat)  # (num_rows, num_past + n_dyn_steps, A_emb)

        latents_per_step = []
        for step in range(n_dyn_steps):
            act_seq = all_act_emb[:, : num_past + step + 1]
            emb_trunc = emb[:, -hs:]
            act_trunc = act_seq[:, -hs:]
            pred_z = self.lewm_model.predict(emb_trunc, act_trunc)[:, -1:]  # (num_rows, 1, D)
            latents_per_step.append(pred_z[:, 0])
            if step + 1 < n_dyn_steps:
                emb = torch.cat([emb, pred_z], dim=1)

        pred_states_per_step = torch.stack(latents_per_step, dim=1)  # (num_rows, n_dyn_steps, D)
        if goal_step_idx is None:
            state_at_goal = pred_states_per_step[:, -1]
        else:
            state_at_goal = pred_states_per_step[torch.arange(num_rows, device=self.device), goal_step_idx]

        zg_rep = z_g.repeat_interleave(k_proposals, dim=0)
        # Mean squared distance matching LeWAMPlanner._goal_cost (equivalent ranking to sum, better scaled for Adam lr=0.05)
        cost = ((state_at_goal - zg_rep) ** 2).mean(dim=-1).view(n_envs, k_proposals)
        return cost

    def _record_executed_block(self, replan: list[int], exec_actions: torch.Tensor) -> torch.Tensor:
        """Store executed action block (fs, action_dim) in _past_act_blocks for 3-frame LeWM history."""
        for row_idx, env_i in enumerate(replan):
            self._past_act_blocks.setdefault(env_i, []).append(exec_actions[row_idx, : self.frameskip].detach().clone())
        return exec_actions[:, : self.frameskip]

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
            return actions[:, : self.num_exec_actions]

        steps_left = np.maximum(self._steps_left[replan], 1.0)
        steps_to_goal = torch.tensor(steps_left, device=self.device, dtype=torch.float32)
        n_dyn_steps = self._dyn_steps_needed(steps_to_goal)
        goal_step_idx_single = self._goal_step_idx(steps_to_goal)
        goal_step_idx_rep = (
            goal_step_idx_single.repeat_interleave(num_proposals, dim=0)
            if goal_step_idx_single is not None
            else None
        )

        # 2. Encode 3-frame LeWM context and goal
        z_hist_init, past_act_blocks, z_g = self._encode_lewm_context_and_goal(info_dict, replan)

        # 3. CEM-Zero / CEM-Zero-High (pure multi-step dynamics search without policy prior)
        if self.plan_mode in ("cem_zero", "cem_zero_high"):
            with torch.no_grad():
                mean = torch.zeros(n_envs, n_dyn_steps, fs, action_dim, device=self.device)
                best_plan = mean.clone()
                best_cost = torch.full((n_envs,), float("inf"), device=self.device)
                std = torch.full_like(mean, self.cem_std)
                env_rows = torch.arange(n_envs, device=self.device)
                for _ in range(self.cem_iters):
                    noise = torch.randn(
                        n_envs, num_proposals, n_dyn_steps, fs, action_dim, device=self.device, generator=generator
                    )
                    candidates = mean.unsqueeze(1) + std.unsqueeze(1) * noise
                    candidates[:, 0] = mean
                    cost = self._rollout_lewm_cost(
                        candidates, z_hist_init, past_act_blocks, z_g, goal_step_idx_rep, n_envs, num_proposals
                    )
                    round_cost, round_cheapest = cost.min(dim=1)
                    better = round_cost < best_cost
                    best_plan[better] = candidates[env_rows, round_cheapest][better]
                    best_cost = torch.minimum(round_cost, best_cost)
                    elites_idx = cost.topk(min(self.cem_elites, num_proposals), dim=1, largest=False).indices
                    elites = candidates[env_rows[:, None], elites_idx]
                    mean = elites.mean(dim=1)
                    std = elites.std(dim=1, correction=0).clamp_min(0.02)
                return self._record_executed_block(replan, best_plan[:, 0])

        # 4. Best-of-K Random Gaussian Candidates (Pure Ranking Control without Policy Prior)
        if self.plan_mode == "best_of_k_rand":
            with torch.no_grad():
                cand_actions = torch.randn(
                    n_envs, num_proposals, n_dyn_steps, fs, action_dim, device=self.device, generator=generator
                )
                cost = self._rollout_lewm_cost(
                    cand_actions, z_hist_init, past_act_blocks, z_g, goal_step_idx_rep, n_envs, num_proposals
                )
                cheapest = cost.argmin(dim=1)
                best_plan = cand_actions[torch.arange(n_envs, device=self.device), cheapest]
                return self._record_executed_block(replan, best_plan[:, 0])

        # 5. Generate K multi-step candidate plans from LeWAM policy prior
        z_goal = self._goal_latents(info_dict, replan)
        cand_actions = self._generate_multi_step_policy_proposals(
            history, history_pad, z_goal, steps_to_goal, n_envs, num_proposals, n_dyn_steps, generator
        )

        # 6. Best-of-K: rank multi-step policy proposals with 3-frame multi-step LeWM dynamics
        if self.plan_mode == "best_of_k":
            with torch.no_grad():
                cost = self._rollout_lewm_cost(
                    cand_actions, z_hist_init, past_act_blocks, z_g, goal_step_idx_rep, n_envs, num_proposals
                )
                cheapest = cost.argmin(dim=1)
                best_plan = cand_actions[torch.arange(n_envs, device=self.device), cheapest]
                return self._record_executed_block(replan, best_plan[:, 0])

        # 7. CEM-Policy: warm-start multi-step CEM with best policy rollout and refine with LeWM
        if self.plan_mode == "cem_policy":
            with torch.no_grad():
                env_rows = torch.arange(n_envs, device=self.device)
                cost = self._rollout_lewm_cost(
                    cand_actions, z_hist_init, past_act_blocks, z_g, goal_step_idx_rep, n_envs, num_proposals
                )
                cheapest = cost.argmin(dim=1)
                mean = cand_actions[env_rows, cheapest].clone()
                best_plan = mean.clone()
                best_cost = cost[env_rows, cheapest].clone()
                std = torch.full_like(mean, self.cem_std)

                for _ in range(self.cem_iters):
                    noise = torch.randn(
                        n_envs, num_proposals, n_dyn_steps, fs, action_dim, device=self.device, generator=generator
                    )
                    candidates = mean.unsqueeze(1) + std.unsqueeze(1) * noise
                    candidates[:, 0] = mean
                    c_cost = self._rollout_lewm_cost(
                        candidates, z_hist_init, past_act_blocks, z_g, goal_step_idx_rep, n_envs, num_proposals
                    )
                    round_cost, round_cheapest = c_cost.min(dim=1)
                    better = round_cost < best_cost
                    best_plan[better] = candidates[env_rows, round_cheapest][better]
                    best_cost = torch.minimum(round_cost, best_cost)
                    elites_idx = c_cost.topk(min(self.cem_elites, num_proposals), dim=1, largest=False).indices
                    elites = candidates[env_rows[:, None], elites_idx]
                    mean = elites.mean(dim=1)
                    std = elites.std(dim=1, correction=0).clamp_min(0.02)
                return self._record_executed_block(replan, best_plan[:, 0])

        # 8. Grad: Symmetric multi-step gradient refinement (grad_all_k=True, grad_clip=10.0, action_clip=3.0)
        if self.plan_mode == "grad":
            env_rows = torch.arange(n_envs, device=self.device)
            with torch.no_grad():
                init_cost_mat = self._rollout_lewm_cost(
                    cand_actions, z_hist_init, past_act_blocks, z_g, goal_step_idx_rep, n_envs, num_proposals
                )

            if self.grad_all_k:
                best_plans_list = []
                env_batch = 25
                for start_e in range(0, n_envs, env_batch):
                    end_e = min(n_envs, start_e + env_batch)
                    b_envs = end_e - start_e
                    sl = slice(start_e, end_e)
                    b_cand = cand_actions[sl].clone().detach()
                    b_z_hist = z_hist_init[sl]
                    b_past_act = past_act_blocks[sl] if past_act_blocks is not None else None
                    b_z_g = z_g[sl]
                    b_goal_idx = (
                        goal_step_idx_single[sl].repeat_interleave(num_proposals, dim=0)
                        if goal_step_idx_single is not None
                        else None
                    )

                    plan = b_cand.clone().requires_grad_(True)
                    best_plan_k = b_cand.clone()
                    best_cost_k = init_cost_mat[sl].clone().detach()
                    optimizer = torch.optim.Adam([plan], lr=self.grad_lr)

                    with torch.enable_grad():
                        for it in range(self.grad_steps + 1):
                            g_cost_mat = self._rollout_lewm_cost(
                                plan, b_z_hist, b_past_act, b_z_g, b_goal_idx, b_envs, num_proposals
                            )
                            with torch.no_grad():
                                better = g_cost_mat < best_cost_k
                                best_plan_k[better] = plan.detach()[better]
                                best_cost_k = torch.minimum(g_cost_mat.detach(), best_cost_k)
                            if it == self.grad_steps:
                                break
                            loss = g_cost_mat.sum()
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            if self.grad_clip > 0:
                                torch.nn.utils.clip_grad_norm_([plan], self.grad_clip)
                            optimizer.step()
                            if self.grad_action_clip > 0:
                                with torch.no_grad():
                                    plan.clamp_(-self.grad_action_clip, self.grad_action_clip)

                    b_rows = torch.arange(b_envs, device=self.device)
                    cheapest = best_cost_k.argmin(dim=1)
                    best_plans_list.append(best_plan_k[b_rows, cheapest])

                best_plan = torch.cat(best_plans_list, dim=0)
                return self._record_executed_block(replan, best_plan[:, 0])
            else:
                cheapest = init_cost_mat.argmin(dim=1)
                warm_plan = cand_actions[env_rows, cheapest].unsqueeze(1).clone().detach()
                plan = warm_plan.clone().requires_grad_(True)
                best_plan = warm_plan.clone()
                best_cost = init_cost_mat[env_rows, cheapest].clone()
                optimizer = torch.optim.Adam([plan], lr=self.grad_lr)
                with torch.enable_grad():
                    for it in range(self.grad_steps + 1):
                        g_cost = self._rollout_lewm_cost(
                            plan, z_hist_init, past_act_blocks, z_g, goal_step_idx_single, n_envs, 1
                        ).squeeze(1)
                        with torch.no_grad():
                            better = g_cost < best_cost
                            best_plan[better] = plan.detach()[better]
                            best_cost = torch.minimum(g_cost.detach(), best_cost)
                        if it == self.grad_steps:
                            break
                        optimizer.zero_grad(set_to_none=True)
                        g_cost.sum().backward()
                        if self.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_([plan], self.grad_clip)
                        optimizer.step()
                        if self.grad_action_clip > 0:
                            with torch.no_grad():
                                plan.clamp_(-self.grad_action_clip, self.grad_action_clip)
                return self._record_executed_block(replan, best_plan.squeeze(1)[:, 0])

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

    if lewam_ckpt not in model_cache:
        print(f"[Loading LeWAM] {lewam_ckpt} ...", flush=True)
        model, model_cfg = load_lewam(lewam_ckpt, which="best")
        model = model.to(args.device).eval().requires_grad_(False)
        model_cache[lewam_ckpt] = (model, model_cfg)
    lewam_model, lewam_model_cfg = model_cache[lewam_ckpt]

    if lewm_ckpt not in lewm_cache:
        print(f"[Loading LeWM] {lewm_ckpt} ...", flush=True)
        lewm_yaml = OmegaConf.load(resource_path("plan", "lewm", f"{base_family}.yaml"))
        lewm_weights = args.storage_root / "checkpoints" / lewm_ckpt / "weights.pt"
        lewm_yaml.model.checkpoint = str(lewm_weights)
        lewm_model = load_lewm_cost_model(lewm_yaml, "")
        lewm_model = lewm_model.to(args.device).eval().requires_grad_(False)
        lewm_cache[lewm_ckpt] = lewm_model
    lewm_model = lewm_cache[lewm_ckpt]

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
    h0 = (
        np.asarray(goal_offsets, np.float64) / frameskip
        if goal_offsets is not None
        else float(goal_offset) / frameskip
    )

    for mode in pending_modes:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        policy = LeWMWithPolicyPlannerV2(
            lewam_model=lewam_model,
            lewm_model=lewm_model,
            lewam_cfg=lewam_model_cfg,
            plan_mode=mode,
            num_proposals=args.num_proposals,
            rollout_steps=args.rollout_steps,
            cem_iters=args.cem_iters,
            cem_elites=args.cem_elites,
            cem_std=args.cem_std,
            grad_steps=args.grad_steps,
            grad_lr=args.grad_lr,
            grad_all_k=args.grad_all_k,
            frameskip=frameskip,
            action_dim=int(lewam_model_cfg["action_raw_dim"]),
            h0=h0,
            transform=transform,
            flow_seed=args.seed,
        )
        world.set_policy(policy)

        print(
            f"\n>>> Running V2 Ablation: task={task_name} mode={mode} seed={args.seed} episodes={args.num_episodes} ...",
            flush=True,
        )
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

        # Official AnyGoal Criterion 3 across ALL Cube tasks (`cube`, `cube_hop`, `cube_diagonal`)
        if task_name in ("cube", "cube_hop", "cube_diagonal") and "cube_hop_criterion_3" in metrics:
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
            "protocol_version": "v2_multistep_hs3_gradallk_crit3",
            "rollout_steps": policy.rollout_steps,
            "lewm_history_size": policy.lewm_history_size,
            "grad_all_k": policy.grad_all_k,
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
            f"[DONE V2 ABLATION] task={task_name} mode={mode} seed={args.seed} "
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
    parser.add_argument("--num-episodes", type=int, default=150)
    parser.add_argument("--goal-offset", type=int, default=None)
    parser.add_argument("--eval-budget", type=int, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--num-proposals", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=1, help="<=1 means full goal horizon at episode start (5 blocks = 25 steps)")
    parser.add_argument("--cem-iters", type=int, default=3)
    parser.add_argument("--cem-elites", type=int, default=6)
    parser.add_argument("--cem-std", type=float, default=0.5)
    parser.add_argument("--grad-steps", type=int, default=5)
    parser.add_argument("--grad-lr", type=float, default=0.05)
    parser.add_argument("--grad-all-k", action="store_true", default=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=Path(os.environ.get("STABLEWM_HOME", "/nfs/data5/parikh/lewam_ood/storage")),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/nfs/data5/parikh/lewam_ood/results/planning_lewm_with_policy_v2_n150"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    tasks = args.tasks or [args.task]
    if args.modes:
        modes = list(args.modes)
    elif args.mode:
        modes = [args.mode]
    else:
        modes = ["best_of_k", "cem_policy", "cem_zero", "grad", "best_of_k_rand"]

    model_cache: dict[str, tuple[object, dict]] = {}
    lewm_cache: dict[str, object] = {}
    for task_name in tasks:
        run_ablation_task(task_name, modes, args, model_cache, lewm_cache)


if __name__ == "__main__":
    main()
