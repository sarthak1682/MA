"""Losses for Factored-Slot Sparse-MoE JEPA and Multi-Task TC-SIGReg.

Reuses SIGReg from lewam.models.module.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from lewam.models.module import SIGReg


class TCSIGReg(nn.Module):
    """Global or Temporally Centered SIGReg applied per aligned slot token.

    Accepts embeddings of shape (B, T, D) or (B, T, K, D):
      - global: applies SIGReg directly to raw z_{k,t} per slot.
      - temporal_centered: subtracts per-trajectory temporal mean
        z_tilde_{k,t} = z_{k,t} - mean_t(z_{k,t}) before applying SIGReg
        per slot, preventing multi-task clusters from collapsing into one Gaussian.
    """

    def __init__(
        self,
        knots: int = 17,
        num_proj: int = 1024,
        mode: Literal["global", "temporal_centered"] = "temporal_centered",
    ) -> None:
        super().__init__()
        if mode not in ("global", "temporal_centered"):
            raise ValueError(f"Unsupported SIGReg mode: {mode!r}")
        self.mode = mode
        self.sigreg = SIGReg(knots=knots, num_proj=num_proj)

    def forward(
        self,
        z: torch.Tensor,
        extra_residuals: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply SIGReg to ``z``, optionally mixed with reservoir residuals.

        Args:
            z: ``(B, T, D)`` or ``(B, T, K, D)`` raw (or already-centered) latents.
            extra_residuals: optional ``(B_m, T, D)`` / ``(B_m, T, K, D)`` residuals
                that are already temporally centered (e.g. from ``ResidualReservoir``).
                Mixed along the batch axis before SIGReg: ``R_curr`` union ``R_M``.
        """
        if z.ndim == 3:
            z = z.unsqueeze(2)  # (B, T, 1, D)
        elif z.ndim != 4:
            raise ValueError(f"Expected 3D or 4D latent tensor, got shape {tuple(z.shape)}")

        if self.mode == "temporal_centered":
            z = z - z.mean(dim=1, keepdim=True)

        if extra_residuals is not None:
            er = extra_residuals
            if er.ndim == 3:
                er = er.unsqueeze(2)
            elif er.ndim != 4:
                raise ValueError(
                    f"Expected 3D or 4D extra_residuals, got shape {tuple(er.shape)}"
                )
            if er.shape[1:] != z.shape[1:]:
                raise ValueError(
                    f"extra_residuals trailing shape {tuple(er.shape[1:])} "
                    f"!= z trailing shape {tuple(z.shape[1:])}"
                )
            z = torch.cat([z, er.to(device=z.device, dtype=z.dtype)], dim=0)

        # SIGReg expects (T, B, D) per slot
        K = z.shape[2]
        slot_losses = []
        for k in range(K):
            z_k = z[:, :, k, :].transpose(0, 1).contiguous().float()  # (T, B, D)
            slot_losses.append(self.sigreg(z_k))
        return torch.stack(slot_losses).mean()


def sparse_gate_loss(
    gate_list: list[torch.Tensor],
    pos: torch.Tensor | None = None,
    contact_radius: float = 50.0 / 256.0,
    target_contact_gate: float = 0.50,
    causal_contact_mask: torch.Tensor | None = None,
    act_gate_list: list[torch.Tensor] | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Distance-weighted cross-entity gate sparsity + contact-preservation hinge loss."""
    terms: list[torch.Tensor] = []

    if gate_list:
        if pos is None:
            terms.append(torch.stack([g.abs().mean() for g in gate_list]).mean())
        else:
            p = pos.detach().float()
            k_slots = p.shape[2]
            dist = torch.linalg.norm(p.unsqueeze(3) - p.unsqueeze(2), dim=-1)  # (B, T, K, K)
            off_diag = ~torch.eye(k_slots, device=p.device, dtype=torch.bool)
            d_off = dist[:, :, off_diag]  # (B, T, K*(K-1))

            far_weight = (d_off - contact_radius).clamp_min(0.0)
            near_weight = (contact_radius - d_off).clamp_min(0.0)
            if causal_contact_mask is not None:
                m_causal = causal_contact_mask.to(device=d_off.device, dtype=d_off.dtype).view(1, 1, -1)
            else:
                m_causal = torch.ones_like(d_off)

            layer_losses = []
            for g in gate_list:
                g_f = g.float()
                far_loss = (far_weight * g_f.abs()).mean()
                contact_hinge = (near_weight * m_causal * (target_contact_gate - g_f).clamp_min(0.0)).mean()
                layer_losses.append(far_loss + contact_hinge)
            terms.append(torch.stack(layer_losses).mean())

    if act_gate_list:
        act_pen = torch.stack([ag.float().abs().mean() for ag in act_gate_list]).mean()
        terms.append(0.1 * act_pen)

    if not terms:
        return torch.zeros((), device=device)
    return torch.stack(terms).sum()


def expert_orthogonality_loss(
    expert_outputs_list: list[torch.Tensor],
    device: torch.device | None = None,
) -> torch.Tensor:
    """PRISM-WM style expert decorrelation loss: off-diagonal squared Frobenius norm of Gram matrix."""
    if not expert_outputs_list:
        return torch.zeros((), device=device)

    layer_losses = []
    for e_stack in expert_outputs_list:
        # e_stack: (N, R, D)
        R = e_stack.shape[1]
        if R <= 1:
            continue
        e_norm = F.normalize(e_stack.float(), p=2, dim=-1, eps=1e-6)
        n = max(e_norm.shape[0], 1)
        gram = torch.einsum("n r d, n s d -> r s", e_norm, e_norm) / n
        off_mask = ~torch.eye(R, device=gram.device, dtype=torch.bool)
        layer_losses.append(gram[off_mask].square().mean())

    if not layer_losses:
        return torch.zeros((), device=device)
    return torch.stack(layer_losses).mean()
