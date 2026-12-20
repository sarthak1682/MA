"""Losses and Regularizers for Tangent Gauge-Anchored JEPA (TG-JEPA).

Implements:
  - One-sided Sliced Variance Regularizer (`svreg`, Ren et al. & LeCun 2026)
  - Safeguarded Episode-Centered SVReg (`safeguarded_ec_svreg`, R_alpha)
  - Normalized Intra-Episode Chord Smoothness (`chord_smoothness_loss`)
  - Vanilla Slow SVReg baseline (`slow_svreg_loss`) for Row 0a / Row 1 comparisons
  - Dynamic Share diagnostic (`compute_dynamic_share`) for Failure I monitoring
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def svreg(
    x: torch.Tensor,
    num_proj: int = 1024,
    eps: float = 1e-6,
) -> torch.Tensor:
    """One-sided Sliced Variance Regularizer: E_{u ~ S^{d-1}} [(1 - std(X u))_+^2].

    Args:
        x: Latent tensor of shape ``(..., D)``; leading dims are flattened to ``(N, D)``.
        num_proj: Number of random unit-sphere projections per step.
        eps: Numerical floor inside ``sqrt(var + eps)`` for smooth gradients near 0.
    """
    if x.ndim < 2:
        raise ValueError(f"svreg expects at least 2D tensor (..., D), got {tuple(x.shape)}")
    x_flat = x.reshape(-1, x.shape[-1]).float()
    n, d = x_flat.shape
    if n < 2:
        return x_flat.new_zeros(())

    dirs = torch.randn(d, num_proj, device=x_flat.device, dtype=torch.float32)
    dirs = dirs / dirs.norm(p=2, dim=0, keepdim=True).clamp_min(1e-8)

    proj = x_flat @ dirs  # (N, num_proj)
    var = proj.var(dim=0, unbiased=False)
    std = torch.sqrt(var + eps)
    return F.relu(1.0 - std).square().mean()


def compute_chord(z: torch.Tensor, z_anc: torch.Tensor) -> torch.Tensor:
    """Intra-episode anchor-centered chord: z_tilde_t = (z_t - z_anc) / sqrt(2).

    Args:
        z: ``(B, T, D)`` sequence latents.
        z_anc: ``(B, 1, D)`` or ``(B, D)`` anchor latent from the same episode.
    """
    if z_anc.ndim == 2:
        z_anc = z_anc.unsqueeze(1)
    return (z - z_anc) * (1.0 / math.sqrt(2.0))


def safeguarded_ec_svreg(
    z: torch.Tensor,
    z_anc: torch.Tensor,
    alpha: float = 0.1,
    num_proj: int = 1024,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Safeguarded Episode-Centered SVReg:
        R_alpha(Z) = (1 - alpha) * SVReg(z_tilde_t) + alpha * SVReg(z_t)

    Args:
        z: ``(B, T, D)`` raw latents.
        z_anc: ``(B, 1, D)`` or ``(B, D)`` intra-episode anchor latents.
        alpha: Mixing weight on global one-sided SVReg floor (default 0.1).
        num_proj: Number of random projections.
    """
    z_tilde = compute_chord(z, z_anc)
    a = float(alpha)

    if a <= 0.0:
        ec_loss = svreg(z_tilde, num_proj=num_proj, eps=eps)
        glob_loss = z.new_zeros((), dtype=torch.float32)
        total = ec_loss
    elif a >= 1.0:
        ec_loss = z.new_zeros((), dtype=torch.float32)
        glob_loss = svreg(z, num_proj=num_proj, eps=eps)
        total = glob_loss
    else:
        ec_loss = svreg(z_tilde, num_proj=num_proj, eps=eps)
        glob_loss = svreg(z, num_proj=num_proj, eps=eps)
        total = (1.0 - a) * ec_loss + a * glob_loss

    return total, {
        "svreg_ec": ec_loss.detach(),
        "svreg_global": glob_loss.detach(),
    }


def chord_smoothness_loss(
    z: torch.Tensor,
    z_anc: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Normalized intra-episode chord smoothness:
        E ||Delta z_t||_2^2 / (E ||z_tilde_t||_2^2 + eps)

    Scale-invariant and immune to static-distractor Variance inflation.
    """
    if z.ndim != 3 or z.shape[1] < 2:
        raise ValueError(f"Expected z of shape (B, T>=2, D), got {tuple(z.shape)}")
    z_f = z.float()
    z_tilde = compute_chord(z_f, z_anc.float())
    dz = z_f[:, 1:] - z_f[:, :-1]
    num = dz.square().sum(dim=-1).mean()
    den = z_tilde.square().sum(dim=-1).mean()
    return num / (den + eps)


def slow_svreg_loss(
    z: torch.Tensor,
    slow_frac: float = 0.125,
    num_proj: int = 1024,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vanilla batch-level Slow SVReg baseline (Ren et al. & LeCun 2026) for Row 0a / Row 1.

    Returns:
        (svreg_global, r_slow) where r_slow = E||Delta b_t||_2^2 / (2 * tr Var(b)).
    """
    reg = svreg(z, num_proj=num_proj, eps=eps)
    z_f = z.float()
    d = z_f.shape[-1]
    if 0.0 < slow_frac < 1.0:
        d_slow = max(1, int(round(d * slow_frac)))
        b = z_f[..., :d_slow]
    else:
        b = z_f
    db = b[:, 1:] - b[:, :-1]
    num = db.square().sum(dim=-1).mean()
    b_flat = b.reshape(-1, b.shape[-1])
    tr_var = b_flat.var(dim=0, unbiased=False).sum()
    r_slow = num / (2.0 * tr_var + eps)
    return reg, r_slow


@torch.no_grad()
def compute_dynamic_share(z: torch.Tensor, z_anc: torch.Tensor | None = None, eps: float = 1e-8) -> float:
    """Estimate intra-episode dynamic variance share eta_dyn in [0, 1].

    If ``z_anc`` is provided (from a random intra-episode frame), E[||z_t - z_anc||^2 / 2]
    is an unbiased estimator of within-episode trace variance tr(E_e[Var_t(z_{e,t})]).
    Otherwise falls back to window temporal variance tr(E_b[Var_t(z_{b,t})]).
    """
    z_f = z.detach().float()
    z_flat = z_f.reshape(-1, z_f.shape[-1])
    tot_var = z_flat.var(dim=0, unbiased=False).sum()
    if z_anc is not None:
        chord = compute_chord(z_f, z_anc.detach().float())
        within_var = chord.square().sum(dim=-1).mean()
    else:
        within_var = z_f.var(dim=1, unbiased=False).sum(dim=-1).mean()
    return float((within_var / (tot_var + eps)).clamp(0.0, 1.5).item())
