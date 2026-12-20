"""Oracle 10D State World-Model Predictors (Step 1 Go/No-Go on Push-T).

Reuses the Push-T 10D canonical state representation from ``PushTTrueStateAdapter``:
    [0:4]  = (goal_x, goal_y, goal_sin, goal_cos)   [static]
    [4:8]  = (block_x, block_y, block_sin, block_cos) [Slot 1: block]
    [8:10] = (agent_x, agent_y)                       [Slot 0: agent]

Integrates with AnyGoal's ``ToyWorldModelPolicy`` via ``get_cost()`` and with
``OracleWithPolicyPlanner`` in ``eval_lewm_with_policy_v2.py`` via ``rollout_differentiable()``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import expert_orthogonality_loss, sparse_gate_loss
from .predictors import ActionSlotMode, FactoredSlotPredictor, VariantType


class _SimpleMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FactoredOraclePredictor(nn.Module):
    """Factored-Slot Sparse-MoE Oracle-State Predictor on 10D Push-T states."""

    def __init__(
        self,
        variant: VariantType = "baseline",
        state_dim: int = 10,
        action_dim: int = 2,
        action_frameskip: int = 5,
        history_size: int = 3,
        hidden_dim: int = 192,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        emb_dropout: float = 0.0,
        num_experts: int = 4,
        lambda_sparse: float = 1e-3,
        lambda_ortho: float = 1e-2,
        action_slot_mode: ActionSlotMode | None = None,
        sparse_mode: Literal["distance", "uniform"] = "distance",
        contact_radius: float = 50.0 / 256.0,
        state_mean: Sequence[float] | None = None,
        state_std: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if variant not in ("baseline", "variant_a", "variant_b"):
            raise ValueError(f"Unsupported variant: {variant!r}")

        self.variant: VariantType = variant
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.action_frameskip = int(action_frameskip)
        self.history_size = int(history_size)
        self.hidden_dim = int(hidden_dim)
        self.num_slots = 1 if variant == "baseline" else 2  # (agent, block)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_ortho = float(lambda_ortho)
        self.action_slot_mode: ActionSlotMode = (
            action_slot_mode if action_slot_mode is not None else ("slot0" if self.num_slots > 1 else "broadcast")
        )
        if sparse_mode not in ("distance", "uniform"):
            raise ValueError(f"Unsupported sparse_mode: {sparse_mode!r}")
        self.sparse_mode: Literal["distance", "uniform"] = sparse_mode
        self.contact_radius = float(contact_radius)
        self._last_pos: torch.Tensor | None = None

        # Store 10D z-score statistics so Variant B computes true physical pixel (p_agent - p_block)
        mean_t = (
            torch.tensor(state_mean, dtype=torch.float32)
            if state_mean is not None
            else torch.zeros(self.state_dim, dtype=torch.float32)
        )
        std_t = (
            torch.tensor(state_std, dtype=torch.float32)
            if state_std is not None
            else torch.ones(self.state_dim, dtype=torch.float32)
        )
        self.register_buffer("state_mean", mean_t)
        self.register_buffer("state_std", std_t)

        flat_action_dim = self.action_dim * self.action_frameskip
        self.action_encoder = nn.Sequential(
            nn.Linear(flat_action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        if variant == "baseline":
            self.state_in = _SimpleMLP(self.state_dim, hidden_dim, hidden_dim)
            self.state_out = nn.Linear(hidden_dim, self.state_dim - 4)
        else:
            # Slot 0: agent (2D), Slot 1: block (4D)
            self.agent_in = _SimpleMLP(2, hidden_dim, hidden_dim)
            self.block_in = _SimpleMLP(4, hidden_dim, hidden_dim)
            self.agent_out = nn.Linear(hidden_dim, 2)
            self.block_out = nn.Linear(hidden_dim, 4)

        self.predictor = FactoredSlotPredictor(
            num_slots=self.num_slots,
            hidden_dim=hidden_dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
            emb_dropout=emb_dropout,
            variant=variant,
            num_experts=num_experts,
            pos_dim=2,
            max_history=max(16, self.history_size + 4),
            action_slot_mode=self.action_slot_mode,
            contact_radius=self.contact_radius,
        )

    def _extract_physical_pos(self, states: torch.Tensor) -> torch.Tensor | None:
        """Return (B, T, K, 2) physical coordinates scaled by 1/256 for translation invariance."""
        if self.num_slots == 1:
            return None
        # Un-normalize coordinates into pixel units (~0..512), then scale by 1/256
        block_xy = (states[..., 4:6] * self.state_std[4:6] + self.state_mean[4:6]) / 256.0
        agent_xy = (states[..., 8:10] * self.state_std[8:10] + self.state_mean[8:10]) / 256.0
        return torch.stack([agent_xy, block_xy], dim=-2)  # (B, T, 2, 2): slot 0=agent, slot 1=block

    def _flatten_actions(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.ndim == 4:
            # (B, T, fs, d_a) -> (B, T, fs * d_a)
            return actions.reshape(actions.shape[0], actions.shape[1], -1)
        if actions.ndim == 3:
            return actions
        raise ValueError(f"Expected 3D or 4D action tensor, got shape {tuple(actions.shape)}")

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Predict one-step-ahead 10D states for each causal prefix in ``states``.

        Args:
            states:  (B, T, 10) normalized canonical Push-T states
            actions: (B, T, fs, 2) or (B, T, fs*2) normalized action blocks
        Returns:
            pred_states: (B, T, 10) predicted next states
        """
        act_flat = self._flatten_actions(actions)
        act_emb = self.action_encoder(act_flat)  # (B, T, hidden_dim)
        goal_part = states[..., :4]

        if self.variant == "baseline":
            self._last_pos = None
            tokens = self.state_in(states).unsqueeze(2)  # (B, T, 1, D)
            h_out = self.predictor(tokens, act_emb, pos=None).squeeze(2)  # (B, T, D)
            delta_active = self.state_out(h_out)  # (B, T, 6) -> [block_4d, agent_2d]
            next_active = states[..., 4:] + delta_active
            return torch.cat([goal_part, next_active], dim=-1)

        agent_s = states[..., 8:10]
        block_s = states[..., 4:8]
        t_agent = self.agent_in(agent_s)
        t_block = self.block_in(block_s)
        tokens = torch.stack([t_agent, t_block], dim=2)  # (B, T, 2, D)

        pos = self._extract_physical_pos(states)  # (B, T, 2, 2)
        self._last_pos = pos
        h_out = self.predictor(tokens, act_emb, pos=pos)  # (B, T, 2, D)

        pred_agent = agent_s + self.agent_out(h_out[:, :, 0])
        pred_block = block_s + self.block_out(h_out[:, :, 1])
        return torch.cat([goal_part, pred_block, pred_agent], dim=-1)

    def loss(self, states: torch.Tensor, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute teacher-forced multi-prefix MSE + sparse gating + expert orthogonality losses."""
        in_states = states[:, :-1]
        in_actions = actions[:, :-1]
        target_states = states[:, 1:]

        pred_states = self.forward(in_states, in_actions)

        mse_full = F.mse_loss(pred_states, target_states)
        agent_mse = F.mse_loss(pred_states[..., 8:10], target_states[..., 8:10])
        block_mse = F.mse_loss(pred_states[..., 4:8], target_states[..., 4:8])

        diag = self.predictor.last_diagnostics
        if self.sparse_mode == "uniform":
            sp_loss = sparse_gate_loss(
                diag["gates"],
                pos=None,
                causal_contact_mask=None,
                device=states.device,
            )
        else:
            causal_mask = torch.tensor([0.0, 1.0], device=states.device) if self._last_pos is not None else None
            sp_loss = sparse_gate_loss(
                diag["gates"],
                pos=self._last_pos,
                contact_radius=self.contact_radius,
                causal_contact_mask=causal_mask,
                device=states.device,
            )
        ortho_loss = expert_orthogonality_loss(diag["expert_outputs"], device=states.device)

        total = mse_full + self.lambda_sparse * sp_loss + self.lambda_ortho * ortho_loss

        out = {
            "loss": total,
            "mse_loss": mse_full,
            "agent_loss": agent_mse,
            "block_loss": block_mse,
            "sparse_loss": sp_loss,
            "ortho_loss": ortho_loss,
        }
        if diag["gates"]:
            # diag["gates"][l] has shape (B, T, 2) ordered as [g_{0<-1}, g_{1<-0}] = [agent<-block, block<-agent]
            stacked = torch.stack([g.detach() for g in diag["gates"]], dim=0)  # (L, B, T, 2)
            out["mean_cross_gate"] = stacked.mean()
            out["agent_from_block_gate"] = stacked[..., 0].mean()
            out["block_from_agent_gate"] = stacked[..., 1].mean()
        return out

    def rollout_differentiable(
        self,
        hist_states: torch.Tensor,
        past_act_blocks: torch.Tensor | None,
        cand_actions: torch.Tensor,
        goal_step_idx: torch.Tensor | None = None,
        goal_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Differentiable autoregressive rollout over action candidates.

        Args:
            hist_states:     (n_envs, H_init, 10)
            past_act_blocks: (n_envs, H_init - 1, fs, 2) or None
            cand_actions:    (n_envs, K_prop, n_dyn_steps, fs, 2)
            goal_step_idx:   (n_envs * K_prop,) or None
            goal_state:      (n_envs, 10) or None
        Returns:
            pred_states_per_step: (n_envs * K_prop, n_dyn_steps, 10)
            cost:                 (n_envs, K_prop) if goal_state is provided else None
        """
        n_envs, k_prop, n_dyn_steps = cand_actions.shape[:3]
        num_rows = n_envs * k_prop
        hs = self.history_size

        seq_s = hist_states.repeat_interleave(k_prop, dim=0)  # (num_rows, H_init, 10)
        cand_flat = cand_actions.reshape(num_rows, n_dyn_steps, -1)

        if past_act_blocks is not None and past_act_blocks.shape[1] > 0:
            past_flat = past_act_blocks.reshape(n_envs, -1, self.action_frameskip * self.action_dim)
            past_rep = past_flat.repeat_interleave(k_prop, dim=0)
            all_act = torch.cat([past_rep, cand_flat], dim=1)
            num_past = past_act_blocks.shape[1]
        else:
            all_act = cand_flat
            num_past = 0

        preds = []
        for step in range(n_dyn_steps):
            act_seq = all_act[:, : num_past + step + 1]
            s_win = seq_s[:, -hs:]
            a_win = act_seq[:, -hs:]
            if a_win.shape[1] < s_win.shape[1]:
                s_win = s_win[:, -a_win.shape[1] :]
            pred_next = self.forward(s_win, a_win)[:, -1:]  # (num_rows, 1, 10)
            preds.append(pred_next[:, 0])
            if step + 1 < n_dyn_steps:
                seq_s = torch.cat([seq_s, pred_next], dim=1)

        pred_per_step = torch.stack(preds, dim=1)  # (num_rows, n_dyn_steps, 10)
        if goal_state is None:
            return pred_per_step, None

        if goal_step_idx is None:
            state_at_goal = pred_per_step[:, -1]
        else:
            state_at_goal = pred_per_step[torch.arange(num_rows, device=pred_per_step.device), goal_step_idx]

        g_rep = goal_state.repeat_interleave(k_prop, dim=0)
        # Choice 2: unweighted mean of squared L2 distances across the K entity slots
        agent_cost = (state_at_goal[..., 8:10] - g_rep[..., 8:10]).square().mean(dim=-1)
        block_cost = (state_at_goal[..., 4:8] - g_rep[..., 4:8]).square().mean(dim=-1)
        cost = (0.5 * (agent_cost + block_cost)).view(n_envs, k_prop)
        return pred_per_step, cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        """AnyGoal ToyWorldModelPolicy-compatible rollout cost interface."""
        from anygoal.wm.toy_predictors.common import (
            append_rollout_step,
            prepare_planning_inputs,
            terminal_state_cost,
        )

        states, history_actions, candidates, goal, batch_size, num_samples = prepare_planning_inputs(
            self, info_dict, action_candidates
        )
        horizon = candidates.shape[1]
        cur_states = states
        cur_hist_acts = history_actions
        predicted_state = states[:, -1]

        for step in range(horizon):
            step_act = candidates[:, step]  # (B*S, fs * action_dim)
            if cur_hist_acts.shape[1] > 0:
                in_acts = torch.cat([cur_hist_acts, step_act.unsqueeze(1)], dim=1)[:, -self.history_size :]
            else:
                in_acts = step_act.unsqueeze(1)
            in_states = cur_states[:, -in_acts.shape[1] :]
            predicted_state = self.forward(in_states, in_acts)[:, -1]
            cur_states, cur_hist_acts = append_rollout_step(
                cur_states, cur_hist_acts, step_act, predicted_state
            )
        return terminal_state_cost(predicted_state, goal, batch_size, num_samples)


def save_oracle_checkpoint(
    model: FactoredOraclePredictor,
    config: dict,
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config}, path)


def load_oracle_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[FactoredOraclePredictor, dict]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = FactoredOraclePredictor(
        variant=cfg["variant"],
        state_dim=int(cfg.get("state_dim", 10)),
        action_dim=int(cfg.get("action_dim", 2)),
        action_frameskip=int(cfg.get("action_frameskip", 5)),
        history_size=int(cfg.get("history_size", 3)),
        hidden_dim=int(cfg.get("hidden_dim", 192)),
        depth=int(cfg.get("depth", 6)),
        heads=int(cfg.get("heads", 16)),
        dim_head=int(cfg.get("dim_head", 64)),
        mlp_dim=int(cfg.get("mlp_dim", 2048)),
        dropout=float(cfg.get("dropout", 0.1)),
        emb_dropout=float(cfg.get("emb_dropout", 0.0)),
        num_experts=int(cfg.get("num_experts", 4)),
        lambda_sparse=float(cfg.get("lambda_sparse", 1e-3)),
        lambda_ortho=float(cfg.get("lambda_ortho", 1e-2)),
        action_slot_mode=cfg.get("action_slot_mode", "broadcast"),
        sparse_mode=cfg.get("sparse_mode", "distance"),
        contact_radius=float(cfg.get("contact_radius", 50.0 / 256.0)),
        state_mean=cfg.get("state_mean"),
        state_std=cfg.get("state_std"),
    )
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval(), cfg
