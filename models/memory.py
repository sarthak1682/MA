"""Temporal memory modules.

A memory module aggregates a context window of latent features
    z_{t-L+1 : t+1}  (shape: B, L, D)
into a single summary vector
    m_t               (shape: B, D_mem).

Available modules:
    mean_pool   — simple temporal mean (D_mem = D)
    last_frame  — use only the most recent frame (D_mem = D)
    gru         — GRU encoder, use last hidden state (D_mem = hidden_dim)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class MeanPoolMemory(nn.Module):
    """Mean-pool over the context window.  D_mem = D."""

    def __init__(self, input_dim: int, **_) -> None:
        super().__init__()
        self.out_dim = input_dim

    def forward(self, context: Tensor) -> Tensor:  # (B, L, D) → (B, D)
        return context.mean(dim=1)


class LastFrameMemory(nn.Module):
    """Return the most recent (last) frame in the context.  D_mem = D."""

    def __init__(self, input_dim: int, **_) -> None:
        super().__init__()
        self.out_dim = input_dim

    def forward(self, context: Tensor) -> Tensor:  # (B, L, D) → (B, D)
        return context[:, -1]


class GRUMemory(nn.Module):
    """GRU-based temporal memory.  D_mem = hidden_dim."""

    def __init__(self, input_dim: int, hidden_dim: int = 512, num_layers: int = 1) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.out_dim = hidden_dim

    def forward(self, context: Tensor) -> Tensor:  # (B, L, D) → (B, hidden_dim)
        _, h_n = self.gru(context)  # h_n: (num_layers, B, hidden_dim)
        return h_n[-1]              # last layer's hidden state


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_memory(
    mem_type: str,
    input_dim: int,
    hidden_dim: int = 512,
) -> nn.Module:
    """Construct a memory module by name.

    Args:
        mem_type:   "mean_pool" | "last_frame" | "gru"
        input_dim:  Dimensionality of per-frame features (D).
        hidden_dim: Hidden size for GRU (ignored for pool / last_frame).
    """
    mem_type = mem_type.lower()
    if mem_type == "mean_pool":
        return MeanPoolMemory(input_dim)
    elif mem_type == "last_frame":
        return LastFrameMemory(input_dim)
    elif mem_type == "gru":
        return GRUMemory(input_dim, hidden_dim)
    else:
        raise ValueError(f"Unknown memory type: {mem_type!r}. Choose mean_pool | last_frame | gru")
