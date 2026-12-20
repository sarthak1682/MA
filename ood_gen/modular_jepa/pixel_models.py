"""Factored Pixel JEPA Models (Step 2 Push-T Go/No-Go & Step 3 Multi-Task TC-SIGReg).

Reuses ``ResNetEncoder`` from ``lewam.models.encoders`` and ``MLP`` from ``lewam.models.module``.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from lewam.models.module import MLP


def _import_resnet_encoder():
    """Import ``lewam.models.encoders.ResNetEncoder`` cleanly on CPUs without AVX-512.

    ``lewam/models/encoders.py`` imports ``vit_hf`` from ``stable_pretraining`` at module top-level
    for ``ViTEncoder``, even though ``ResNetEncoder`` does not use it. On older CPUs (e.g., login
    nodes without AVX-512), importing ``stable_pretraining`` triggers SIGILL. Pre-seeding a lazy
    stub only during module import and cleaning ``sys.modules`` afterward lets ``ResNetEncoder``
    be reused directly everywhere.
    """
    added = []
    if "stable_pretraining" not in sys.modules:
        for mod_name in (
            "stable_pretraining",
            "stable_pretraining.backbone",
            "stable_pretraining.backbone.utils",
        ):
            if mod_name not in sys.modules:
                mod = types.ModuleType(mod_name)
                if mod_name == "stable_pretraining.backbone.utils":
                    def _lazy_vit_hf(*args, **kwargs):
                        from stable_pretraining.backbone.utils import vit_hf
                        return vit_hf(*args, **kwargs)
                    mod.vit_hf = _lazy_vit_hf
                sys.modules[mod_name] = mod
                added.append(mod_name)
    try:
        from lewam.models.encoders import ResNetEncoder
        return ResNetEncoder
    finally:
        for mod_name in reversed(added):
            sys.modules.pop(mod_name, None)


ResNetEncoder = _import_resnet_encoder()

from .losses import TCSIGReg, expert_orthogonality_loss, sparse_gate_loss
from .predictors import ActionSlotMode, FactoredSlotPredictor, VariantType


class _ActionStem(nn.Module):
    def __init__(self, in_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FactoredPixelEncoder(nn.Module):
    """ResNet-18 SpatialSoftmax (32 keypoints) -> Monolithic (K=1) or Option-2 Chunked Slots (K=4).

    Choice 1 (locked-in): partition the 32 2D SpatialSoftmax channels deterministically into
    K=4 disjoint chunks of 8 keypoints (16D -> 192D per slot) so slot indices remain aligned
    between rollouts and goal encodings without mask supervision.
    """

    def __init__(
        self,
        embed_dim: int = 192,
        variant: VariantType = "baseline",
        num_slots: int = 4,
        crop_size: int = 202,
        group_norm: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.variant: VariantType = variant
        self.num_slots = 1 if variant == "baseline" else int(num_slots)
        self.num_keypoints = 32
        if self.num_slots > 1 and self.num_keypoints % self.num_slots != 0:
            raise ValueError(f"32 keypoints must be divisible by num_slots={self.num_slots}")

        self.base = ResNetEncoder(
            output_dim=self.embed_dim,
            proj_hidden=512,
            group_norm=group_norm,
            crop_size=crop_size,
        )
        # Drop unused base projector so every parameter is active and accounted for
        self.base.projector = nn.Identity()

        if self.num_slots == 1:
            self.slot_projectors = nn.ModuleList(
                [MLP(self.num_keypoints * 2, 512, self.embed_dim)]
            )
        else:
            kp_per_slot = self.num_keypoints // self.num_slots
            self.slot_projectors = nn.ModuleList(
                [MLP(kp_per_slot * 2, 256, self.embed_dim) for _ in range(self.num_slots)]
            )

    def extract_keypoints(self, pixels: torch.Tensor) -> torch.Tensor:
        """Return (N, 32, 2) normalized SpatialSoftmax coordinates in [-1, 1]^2."""
        x = self.base.crop(pixels)
        feat = self.base.trunk(x)
        logits = self.base.kp_conv(feat)  # (N, 32, H', W')
        n, c, h, w = logits.shape
        probs = torch.softmax(logits.flatten(-2), dim=-1).view(n, c, h, w)

        xs = torch.linspace(-1.0, 1.0, w, device=probs.device, dtype=probs.dtype)
        ys = torch.linspace(-1.0, 1.0, h, device=probs.device, dtype=probs.dtype)
        ex = (probs.sum(dim=-2) * xs).sum(dim=-1)
        ey = (probs.sum(dim=-1) * ys).sum(dim=-1)
        return torch.stack([ex, ey], dim=-1)  # (N, 32, 2)

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pixels: (N, C, H, W) float images (ImageNet-normalized)
        Returns:
            slots: (N, K, embed_dim)
            pos:   (N, K, 2) mean 2D coordinate centroid per slot
        """
        keypoints = self.extract_keypoints(pixels)  # (N, 32, 2)
        n = keypoints.shape[0]

        if self.num_slots == 1:
            flat_kp = keypoints.reshape(n, -1)  # (N, 64)
            slots = self.slot_projectors[0](flat_kp).unsqueeze(1)  # (N, 1, D)
            pos = keypoints.mean(dim=1, keepdim=True)  # (N, 1, 2)
            return slots, pos

        kp_per_slot = self.num_keypoints // self.num_slots
        kp_grouped = keypoints.view(n, self.num_slots, kp_per_slot, 2)  # (N, K, 8, 2)
        pos = kp_grouped.mean(dim=2)  # (N, K, 2)

        slot_list = []
        for k, proj in enumerate(self.slot_projectors):
            flat_k = kp_grouped[:, k].reshape(n, kp_per_slot * 2)
            slot_list.append(proj(flat_k))
        slots = torch.stack(slot_list, dim=1)  # (N, K, D)
        return slots, pos


class FactoredPixelJEPA(nn.Module):
    """Factored-Slot Sparse-MoE World Model over Pixels with Multi-Task Action Stems."""

    DEFAULT_TASK_ACTION_DIMS = {"pusht": 2, "tworoom": 2, "cube": 5}

    def __init__(
        self,
        variant: VariantType = "baseline",
        task_action_dims: dict[str, int] | None = None,
        frameskip: int = 5,
        history_size: int = 3,
        num_slots: int = 4,
        embed_dim: int = 192,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        emb_dropout: float = 0.0,
        num_experts: int = 4,
        crop_size: int = 202,
        group_norm: bool = True,
        sigreg_mode: Literal["global", "temporal_centered"] = "global",
        w_sigreg: float = 0.05,
        w_pos: float = 0.1,
        lambda_sparse: float = 1e-3,
        lambda_ortho: float = 1e-2,
        action_slot_mode: ActionSlotMode | None = None,
        contact_radius: float = 50.0 / 256.0,
        active_task: str = "pusht",
    ) -> None:
        super().__init__()
        if variant not in ("baseline", "variant_a", "variant_b"):
            raise ValueError(f"Unsupported variant: {variant!r}")

        self.variant: VariantType = variant
        self.task_action_dims = dict(task_action_dims or self.DEFAULT_TASK_ACTION_DIMS)
        self.frameskip = int(frameskip)
        self.history_size = int(history_size)
        self.embed_dim = int(embed_dim)
        self.num_slots = 1 if variant == "baseline" else int(num_slots)
        self.w_sigreg = float(w_sigreg)
        self.w_pos = float(w_pos)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_ortho = float(lambda_ortho)
        self.action_slot_mode: ActionSlotMode = (
            action_slot_mode if action_slot_mode is not None else ("learned" if self.num_slots > 1 else "broadcast")
        )
        self.contact_radius = float(contact_radius)
        self.active_task = (
            active_task if active_task in self.task_action_dims else next(iter(self.task_action_dims))
        )

        self.encoder = FactoredPixelEncoder(
            embed_dim=self.embed_dim,
            variant=variant,
            num_slots=self.num_slots,
            crop_size=crop_size,
            group_norm=group_norm,
        )

        self.action_encoders = nn.ModuleDict(
            {
                name: _ActionStem(self.frameskip * int(d_a), self.embed_dim)
                for name, d_a in self.task_action_dims.items()
            }
        )

        self.predictor = FactoredSlotPredictor(
            num_slots=self.num_slots,
            hidden_dim=self.embed_dim,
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

        self.pred_projs = nn.ModuleList(
            [MLP(self.embed_dim, self.embed_dim * 2, self.embed_dim) for _ in range(self.num_slots)]
        )
        # Predict 2D centroid delta during imagined multi-step rollouts so Variant B stays grounded
        self.coord_head = nn.Linear(self.embed_dim, 2)
        self.sigreg = TCSIGReg(mode=sigreg_mode)

    @property
    def total_embed_dim(self) -> int:
        return self.num_slots * self.embed_dim

    @property
    def action_encoder(self) -> nn.Module:
        return self.action_encoders[self.active_task]

    def set_task(self, task_name: str) -> None:
        if task_name not in self.action_encoders:
            raise KeyError(
                f"Unknown task {task_name!r}; configured stems: {sorted(self.action_encoders)}"
            )
        self.active_task = task_name

    def encode_actions(self, actions: torch.Tensor, task_name: str | None = None) -> torch.Tensor:
        stem = self.action_encoders[task_name or self.active_task]
        if actions.ndim == 4:
            actions = actions.reshape(actions.shape[0], actions.shape[1], -1)
        return stem(actions)

    def encode(self, info: dict, task_name: str | None = None) -> dict:
        """Encode ``info['pixels']`` (B, T, C, H, W) -> ``info['emb']`` (B, T, K*D) & ``info['pos']`` (B, T, K, 2)."""
        pixels = info["pixels"].float()
        b, t = pixels.shape[:2]
        slots, pos = self.encoder(pixels.flatten(0, 1))
        slots = slots.view(b, t, self.num_slots, self.embed_dim)
        pos = pos.view(b, t, self.num_slots, 2)

        info["slots"] = slots
        info["pos"] = pos
        info["emb"] = slots.reshape(b, t, self.total_embed_dim)

        if "action" in info:
            info["act_emb"] = self.encode_actions(info["action"], task_name=task_name)
        return info

    def _to_slots(self, emb: torch.Tensor) -> torch.Tensor:
        if emb.ndim == 4:
            return emb
        if emb.ndim == 3:
            b, t, d_tot = emb.shape
            return emb.view(b, t, self.num_slots, d_tot // self.num_slots)
        raise ValueError(f"Expected 3D or 4D emb tensor, got shape {tuple(emb.shape)}")

    def predict_slots_and_pos(
        self,
        emb: torch.Tensor,
        act_emb: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict next aligned slots (B, T, K, D) and updated centroids (B, T, K, 2)."""
        slots = self._to_slots(emb)
        b, t, k, d = slots.shape
        raw_out = self.predictor(slots, act_emb, pos=pos)  # (B, T, K, D)

        proj_list = []
        for slot_i, proj in enumerate(self.pred_projs):
            proj_list.append(proj(raw_out[:, :, slot_i].reshape(b * t, d)).view(b, t, d))
        pred_slots = torch.stack(proj_list, dim=2)  # (B, T, K, D)

        delta_pos = self.coord_head(pred_slots - slots)
        if pos is None:
            pred_pos = delta_pos
        else:
            pred_pos = (pos + delta_pos).clamp(-1.5, 1.5)
        return pred_slots, pred_pos

    def predict(
        self,
        emb: torch.Tensor,
        act_emb: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """JEPA-compatible interface returning flattened next-step latents (B, T, K*D)."""
        pred_slots, _ = self.predict_slots_and_pos(emb, act_emb, pos=pos)
        return pred_slots.reshape(emb.shape[0], emb.shape[1], self.total_embed_dim)

    def rollout_with_pos(
        self,
        z_hist: torch.Tensor,
        pos_hist: torch.Tensor | None,
        all_act_flat: torch.Tensor,
        num_past: int,
        n_dyn_steps: int,
        hs: int | None = None,
        task_name: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive latent + centroid rollout for multi-step planning (differentiable wrt actions)."""
        hs = int(hs or self.history_size)
        b = z_hist.shape[0]
        cur_slots = self._to_slots(z_hist)  # (N, H_init, K, D)
        cur_pos = pos_hist
        all_act_emb = self.encode_actions(all_act_flat, task_name=task_name)

        pred_flat_steps = []
        pred_pos_steps = []
        for step in range(n_dyn_steps):
            act_seq = all_act_emb[:, : num_past + step + 1]
            s_trunc = cur_slots[:, -hs:]
            p_trunc = cur_pos[:, -hs:] if cur_pos is not None else None
            a_trunc = act_seq[:, -hs:]
            if a_trunc.shape[1] < s_trunc.shape[1]:
                s_trunc = s_trunc[:, -a_trunc.shape[1] :]
                if p_trunc is not None:
                    p_trunc = p_trunc[:, -a_trunc.shape[1] :]

            pred_slots, pred_pos = self.predict_slots_and_pos(s_trunc, a_trunc, pos=p_trunc)
            next_slot = pred_slots[:, -1:]
            next_p = pred_pos[:, -1:]
            pred_flat_steps.append(next_slot.reshape(b, self.total_embed_dim))
            pred_pos_steps.append(next_p[:, 0])
            if step + 1 < n_dyn_steps:
                cur_slots = torch.cat([cur_slots, next_slot], dim=1)
                if cur_pos is not None:
                    cur_pos = torch.cat([cur_pos, next_p], dim=1)

        return torch.stack(pred_flat_steps, dim=1), torch.stack(pred_pos_steps, dim=1)

    def compute_training_losses(
        self,
        pixels: torch.Tensor,
        actions: torch.Tensor,
        task_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute latent dynamics MSE (slot-aligned), (TC-)SIGReg, centroid loss, sparse gate & MoE ortho."""
        encoded = self.encode({"pixels": pixels, "action": actions}, task_name=task_name)
        slots = encoded["slots"]  # (B, T_tot, K, D)
        pos = encoded["pos"]  # (B, T_tot, K, 2)
        act_emb = encoded["act_emb"]  # (B, T_tot, D)

        pred_slots, pred_pos = self.predict_slots_and_pos(
            slots[:, :-1], act_emb[:, :-1], pos=pos[:, :-1]
        )

        # Choice 2: unweighted mean of squared L2 distances across the K aligned slots
        dyn_loss = (pred_slots - slots[:, 1:]).square().mean()
        pos_loss = F.mse_loss(pred_pos, pos[:, 1:].detach())
        sigreg_loss = self.sigreg(slots)

        diag = self.predictor.last_diagnostics
        sp_loss = sparse_gate_loss(
            diag["gates"],
            pos=pos[:, :-1],
            contact_radius=self.contact_radius,
            act_gate_list=diag.get("act_gates"),
            device=pixels.device,
        )
        ortho_loss = expert_orthogonality_loss(diag["expert_outputs"], device=pixels.device)

        total = (
            dyn_loss
            + self.w_sigreg * sigreg_loss
            + self.w_pos * pos_loss
            + self.lambda_sparse * sp_loss
            + self.lambda_ortho * ortho_loss
        )

        out = {
            "loss": total,
            "dyn_loss": dyn_loss,
            "sigreg_loss": sigreg_loss,
            "pos_loss": pos_loss,
            "sparse_loss": sp_loss,
            "ortho_loss": ortho_loss,
        }
        if diag["gates"]:
            stacked = torch.stack([g.detach() for g in diag["gates"]], dim=0)
            out["mean_cross_gate"] = stacked.mean()
        return out


def save_modular_jepa(model: FactoredPixelJEPA, config: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config}, path)


def load_modular_jepa(
    path: str | Path,
    device: str | torch.device = "cpu",
    task_name: str | None = None,
) -> tuple[FactoredPixelJEPA, dict]:
    path = Path(path)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "config" in ckpt:
        cfg = ckpt["config"]
    else:
        cfg_file = path.parent / "jepa_config.json"
        cfg = json.loads(cfg_file.read_text())

    if cfg.get("model_type") == "tg_jepa":
        from .tg_model import load_tg_jepa

        return load_tg_jepa(path, device=device, task_name=task_name)

    model = FactoredPixelJEPA(
        variant=cfg["variant"],
        task_action_dims=cfg.get("task_action_dims"),
        frameskip=int(cfg.get("frameskip", 5)),
        history_size=int(cfg.get("history_size", 3)),
        num_slots=int(cfg.get("num_slots", 4)),
        embed_dim=int(cfg.get("embed_dim", 192)),
        depth=int(cfg.get("depth", 6)),
        heads=int(cfg.get("heads", 16)),
        dim_head=int(cfg.get("dim_head", 64)),
        mlp_dim=int(cfg.get("mlp_dim", 2048)),
        dropout=float(cfg.get("dropout", 0.1)),
        emb_dropout=float(cfg.get("emb_dropout", 0.0)),
        num_experts=int(cfg.get("num_experts", 4)),
        crop_size=int(cfg.get("crop_size", 202)),
        group_norm=bool(cfg.get("group_norm", True)),
        sigreg_mode=cfg.get("sigreg_mode", "global"),
        w_sigreg=float(cfg.get("w_sigreg", 0.05)),
        w_pos=float(cfg.get("w_pos", 0.1)),
        lambda_sparse=float(cfg.get("lambda_sparse", 1e-3)),
        lambda_ortho=float(cfg.get("lambda_ortho", 1e-2)),
        action_slot_mode=cfg.get("action_slot_mode", "broadcast"),
        contact_radius=float(cfg.get("contact_radius", 50.0 / 256.0)),
        active_task=task_name or cfg.get("active_task", "pusht"),
    )
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    if task_name is not None:
        model.set_task(task_name)
    return model.to(device).eval(), cfg
