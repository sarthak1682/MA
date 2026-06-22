"""Future latent predictors.

Each predictor takes a memory vector m_t (B, D_mem) and optionally a current
action embedding a_t (B, A) and produces a predicted future latent ẑ_{t+h} (B, D).

Predictors (Step 2 – no action; Step 3 – with action):
    copy_last   — ẑ = z_t  (last observed frame; needs raw z_t as extra input)
    linear      — ẑ = z_t + Δz  (linear extrapolation from last two frames)
    mlp         — ẑ = MLP(m_t [, a_t])
    gru         — single-step GRU rollout: ẑ = GRU(m_t [, a_t])

All learned predictors output the same dimension D as the input features so that
latent MSE can be computed directly.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# Baseline predictors (no parameters)
# ---------------------------------------------------------------------------

class CopyLastPredictor(nn.Module):
    """Predict future latent = last observed frame (copy-last baseline).

    Requires context features at construction time; the forward pass simply
    returns the last frame of the context window.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        memory: Tensor,                    # (B, D_mem) — ignored
        context: Tensor,                   # (B, L, D) — we need the last frame
        action_embed: Optional[Tensor] = None,
    ) -> Tensor:
        return context[:, -1].clone()      # (B, D)


class LinearPredictor(nn.Module):
    """Constant-velocity extrapolation to the requested future horizon.

    Uses the velocity from the last two context frames and scales it by the
    number of feature-timeline steps to the target:
        ẑ_{t+h} = z_t + h (z_t - z_{t-1}).

    Not scaling by ``h`` silently turns every comparison into a one-step
    baseline, including the nominal 5 s / 10 s / 30 s experiments.
    """

    def __init__(self, horizon_steps: int = 1) -> None:
        super().__init__()
        if horizon_steps < 1:
            raise ValueError("horizon_steps must be >= 1")
        self.horizon_steps = int(horizon_steps)

    def forward(
        self,
        memory: Tensor,
        context: Tensor,                   # (B, L, D), needs at least L >= 2
        action_embed: Optional[Tensor] = None,
    ) -> Tensor:
        z_t   = context[:, -1]             # (B, D)
        z_tm1 = context[:, -2]             # (B, D)
        return z_t + self.horizon_steps * (z_t - z_tm1)  # (B, D)


# ---------------------------------------------------------------------------
# Learned predictors
# ---------------------------------------------------------------------------

class MLPPredictor(nn.Module):
    """MLP-based future latent predictor.

    Architecture:
        [m_t; (a_t)]  →  Linear → ReLU → ... → Linear  →  ẑ_{t+h}

    Optionally concatenates an action embedding when use_action=True.
    """

    def __init__(
        self,
        mem_dim: int,
        feature_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_action: bool = False,
        action_embed_dim: int = 64,
        num_actions: int = 100,
    ) -> None:
        super().__init__()
        self.use_action = use_action

        if use_action:
            self.action_embed = nn.Embedding(num_actions + 1, action_embed_dim, padding_idx=num_actions)
            in_dim = mem_dim + action_embed_dim
        else:
            in_dim = mem_dim

        layers: list[nn.Module] = []
        for i in range(num_layers):
            out = hidden_dim if i < num_layers - 1 else feature_dim
            layers += [nn.Linear(in_dim if i == 0 else hidden_dim, out)]
            if i < num_layers - 1:
                layers += [nn.LayerNorm(out), nn.ReLU(inplace=True), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        memory: Tensor,                    # (B, D_mem)
        context: Tensor,                   # (B, L, D) – not used by MLP
        action_embed: Optional[Tensor] = None,  # (B,) int action indices
    ) -> Tensor:
        if self.use_action and action_embed is not None:
            a = self.action_embed(action_embed)   # (B, A)
            x = torch.cat([memory, a], dim=-1)
        else:
            x = memory
        return self.mlp(x)                 # (B, D)


class GRUPredictor(nn.Module):
    """Single-step GRU predictor.

    Treats the memory as the initial hidden state and the (optional) action
    embedding as the input.  Outputs the next hidden state projected back to
    feature space.

    For multi-step rollout: call forward repeatedly, passing the predicted
    latent through the memory module at each step.
    """

    def __init__(
        self,
        mem_dim: int,
        feature_dim: int,
        hidden_dim: int = 512,
        use_action: bool = False,
        action_embed_dim: int = 64,
        num_actions: int = 100,
    ) -> None:
        super().__init__()
        self.use_action  = use_action
        self.hidden_dim  = hidden_dim
        self.feature_dim = feature_dim

        # Project memory to GRU hidden state
        self.mem_proj = nn.Linear(mem_dim, hidden_dim)

        if use_action:
            self.action_embed = nn.Embedding(num_actions + 1, action_embed_dim, padding_idx=num_actions)
            gru_input_dim = action_embed_dim
        else:
            # Use a learned "null" input token when no action is provided
            self.null_input = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            gru_input_dim = hidden_dim

        self.gru = nn.GRUCell(input_size=gru_input_dim, hidden_size=hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, feature_dim)

    def forward(
        self,
        memory: Tensor,                    # (B, D_mem)
        context: Tensor,                   # (B, L, D) – not used directly
        action_embed: Optional[Tensor] = None,  # (B,) int action indices
    ) -> Tensor:
        h = self.mem_proj(memory)          # (B, hidden_dim)

        if self.use_action and action_embed is not None:
            inp = self.action_embed(action_embed)  # (B, A)
        else:
            inp = self.null_input.expand(memory.size(0), -1, -1).squeeze(1)  # (B, hidden_dim)

        h_next = self.gru(inp, h)          # (B, hidden_dim)
        return self.out_proj(h_next)       # (B, D)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_predictor(
    pred_type: str,
    mem_dim: int,
    feature_dim: int,
    hidden_dim: int = 512,
    num_layers: int = 2,
    dropout: float = 0.1,
    use_action: bool = False,
    action_embed_dim: int = 64,
    num_actions: int = 100,
    horizon_steps: int = 1,
) -> nn.Module:
    """Construct a predictor by name.

    Args:
        pred_type:       "copy_last" | "linear" | "mlp" | "gru"
        mem_dim:         Output dimension of the memory module.
        feature_dim:     Per-frame feature dimension (encoder output dim).
        hidden_dim:      Hidden size for MLP / GRU layers.
        num_layers:      Number of MLP hidden layers.
        dropout:         Dropout rate for MLP.
        use_action:      Whether to condition on action triplet (Step 3).
        action_embed_dim: Embedding size for action tokens.
        num_actions:     Number of distinct action triplets (100 for CholecT50).
    """
    pred_type = pred_type.lower()
    if pred_type == "copy_last":
        return CopyLastPredictor()
    elif pred_type == "linear":
        return LinearPredictor(horizon_steps=horizon_steps)
    elif pred_type == "mlp":
        return MLPPredictor(
            mem_dim=mem_dim,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            use_action=use_action,
            action_embed_dim=action_embed_dim,
            num_actions=num_actions,
        )
    elif pred_type == "gru":
        return GRUPredictor(
            mem_dim=mem_dim,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            use_action=use_action,
            action_embed_dim=action_embed_dim,
            num_actions=num_actions,
        )
    else:
        raise ValueError(f"Unknown predictor: {pred_type!r}. Choose copy_last | linear | mlp | gru")
