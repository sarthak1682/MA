"""Readout heads for downstream tasks.

These lightweight heads are attached to predicted (or actual) future latents
to evaluate downstream utility (Step 4 of the pilot plan).

Included here for completeness in Step 2: we train them on actual future
latents as an upper-bound reference, and on predicted latents to measure
how useful the predicted trajectory is.

Heads:
    TripletHead  — multi-label classification over 100 triplets (binary cross-entropy)
    PhaseHead    — single-label classification over 7 phases (cross-entropy)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class TripletHead(nn.Module):
    """Multi-label triplet classifier.

    Input : (B, D) latent feature
    Output: (B, 100) logits  (use BCEWithLogitsLoss)
    """

    def __init__(self, feature_dim: int, num_triplets: int = 100, hidden_dim: int = 256) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_triplets),
        )

    def forward(self, z: Tensor) -> Tensor:  # (B, D) → (B, 100)
        return self.head(z)

    @staticmethod
    def predict(logits: Tensor, threshold: float = 0.5) -> Tensor:
        """Convert logits to binary predictions."""
        return (torch.sigmoid(logits) >= threshold).float()


class PhaseHead(nn.Module):
    """Single-label phase classifier.

    Input : (B, D) latent feature
    Output: (B, num_phases) logits  (use CrossEntropyLoss, ignore_index=-1)
    """

    def __init__(self, feature_dim: int, num_phases: int = 7, hidden_dim: int = 256) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_phases),
        )

    def forward(self, z: Tensor) -> Tensor:  # (B, D) → (B, num_phases)
        return self.head(z)
