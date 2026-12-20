"""Tangent Gauge-Anchored JEPA (TG-JEPA) — Monolithic K=1, BN-Free, Task-ID-Free World Model.

Architecture:
  - Encoder f_theta: GroupNorm ResNet-18 + 32-keypoint SpatialSoftmax + BN-free MLP projector.
    Explicitly asserts zero BatchNorm1d / BatchNorm2d layers anywhere in the model.
  - Action stem: Task-ID-free action stem keyed solely by raw action dimension
    (e.g. d_a=2 shared across Push-T, Avoid-T, Stack-T, Antigoal, TwoRoom; d_a=5 for Cube).
  - Predictor g_psi: Monolithic K=1 causal AdaLN Transformer with LayerScale gated tangent
    residual: z_hat_{t+1} = z_t + c * g_psi(z_{t-h:t}, a_{t-h:t}), initialized with c_0 = 0.1.
    Also supports `predictor_mode="direct"` for Row 0a / Row 1 LeWM baselines.

Fully compatible with `eval_lewm_with_policy_v2.py` (`encode`, `predict`, `rollout_with_pos`,
`encode_actions`, `set_task`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from lewam.models.module import MLP, SIGReg

from .pixel_models import ResNetEncoder, _ActionStem
from .predictors import FactoredSlotPredictor
from .tg_losses import (
    chord_smoothness_loss,
    compute_dynamic_share,
    safeguarded_ec_svreg,
    slow_svreg_loss,
)

PredictorMode = Literal["gated_tangent", "direct"]
RegMode = Literal["ec_svreg", "slow_svreg", "sigreg"]


class BNFreeGroupNormEncoder(nn.Module):
    """BN-free GroupNorm ResNet-18 + 32-keypoint SpatialSoftmax -> D-dim latent."""

    def __init__(
        self,
        embed_dim: int = 192,
        proj_hidden: int = 512,
        crop_size: int = 202,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_keypoints = 32
        self.base = ResNetEncoder(
            output_dim=self.embed_dim,
            proj_hidden=proj_hidden,
            group_norm=True,
            crop_size=crop_size,
        )
        # Replace ResNetEncoder's BatchNorm1d projector with strictly BN-free MLP
        self.base.projector = nn.Identity()
        self.projector = MLP(
            input_dim=self.num_keypoints * 2,
            hidden_dim=proj_hidden,
            output_dim=self.embed_dim,
            norm_fn=None,
        )

    def extract_keypoints(self, pixels: torch.Tensor) -> torch.Tensor:
        """Return (N, 32, 2) SpatialSoftmax keypoints in [-1, 1]^2."""
        x = self.base.crop(pixels) if self.base.crop_size else pixels
        feat = self.base.trunk(x)
        logits = self.base.kp_conv(feat)  # (N, 32, H', W')
        n, c, h, w = logits.shape
        probs = torch.softmax(logits.flatten(-2), dim=-1).view(n, c, h, w)
        xs = torch.linspace(-1.0, 1.0, w, device=probs.device, dtype=probs.dtype)
        ys = torch.linspace(-1.0, 1.0, h, device=probs.device, dtype=probs.dtype)
        ex = (probs.sum(dim=-2) * xs).sum(dim=-1)
        ey = (probs.sum(dim=-1) * ys).sum(dim=-1)
        return torch.stack([ex, ey], dim=-1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode (N, 3, H, W) normalized images -> (N, D) latents."""
        kp = self.extract_keypoints(pixels)
        return self.projector(kp.reshape(kp.shape[0], -1))


class TGJEPA(nn.Module):
    """Tangent Gauge-Anchored JEPA (and matched ablation baselines for Rows 0a..5)."""

    def __init__(
        self,
        action_dims: list[int] | tuple[int, ...] = (2,),
        task_to_action_dim: dict[str, int] | None = None,
        frameskip: int = 5,
        history_size: int = 3,
        embed_dim: int = 192,
        proj_hidden: int = 512,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        emb_dropout: float = 0.0,
        crop_size: int = 202,
        predictor_mode: PredictorMode = "gated_tangent",
        c0: float = 0.1,
        reg_mode: RegMode = "ec_svreg",
        alpha: float = 0.1,
        w_reg: float = 0.05,
        w_smooth: float = 0.05,
        slow_frac: float = 0.125,
        num_proj: int = 1024,
        active_task: str | None = None,
    ) -> None:
        super().__init__()
        self.frameskip = int(frameskip)
        self.history_size = int(history_size)
        self.embed_dim = int(embed_dim)
        self.num_slots = 1
        self.predictor_mode: PredictorMode = predictor_mode
        self.c0 = float(c0)
        self.reg_mode: RegMode = reg_mode
        self.alpha = float(alpha)
        self.w_reg = float(w_reg)
        self.w_smooth = float(w_smooth)
        self.slow_frac = float(slow_frac)
        self.num_proj = int(num_proj)

        dims_unique = sorted({int(d) for d in action_dims})
        if task_to_action_dim:
            dims_unique = sorted(set(dims_unique) | {int(d) for d in task_to_action_dim.values()})
        self.action_dims = dims_unique
        self.task_to_action_dim = dict(task_to_action_dim or {})
        self.active_action_dim = self.action_dims[0]
        if active_task and active_task in self.task_to_action_dim:
            self.active_action_dim = int(self.task_to_action_dim[active_task])

        # 1. BN-Free GroupNorm Encoder f_theta
        self.encoder = BNFreeGroupNormEncoder(
            embed_dim=self.embed_dim,
            proj_hidden=proj_hidden,
            crop_size=crop_size,
        )

        # 2. Task-ID-Free Action Stems keyed strictly by raw action dimension d_a
        self.action_encoders = nn.ModuleDict(
            {
                f"dim_{d}": _ActionStem(self.frameskip * d, self.embed_dim)
                for d in self.action_dims
            }
        )

        # 3. Monolithic K=1 Causal AdaLN Transformer Predictor g_psi
        self.predictor = FactoredSlotPredictor(
            num_slots=1,
            hidden_dim=self.embed_dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
            emb_dropout=emb_dropout,
            variant="baseline",
            num_experts=1,
            pos_dim=2,
            max_history=max(16, self.history_size + 4),
            action_slot_mode="broadcast",
        )
        self.pred_proj = MLP(self.embed_dim, self.embed_dim * 2, self.embed_dim, norm_fn=None)

        # 4. Per-channel LayerScale gate c (c_0 = 0.1) for gated tangent prediction
        if self.predictor_mode == "gated_tangent":
            self.tangent_gate = nn.Parameter(torch.full((self.embed_dim,), self.c0))
        else:
            self.register_parameter("tangent_gate", None)

        # Optional SIGReg module for Row 0a / Row 1 LeWM baselines
        self.sigreg = SIGReg(knots=17, num_proj=self.num_proj) if self.reg_mode == "sigreg" else None

        # Hard invariant: strictly zero BatchNorm layers anywhere in TG-JEPA
        bn_layers = [
            name
            for name, m in self.named_modules()
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
        ]
        if bn_layers:
            raise RuntimeError(f"TGJEPA must be strictly BN-free, found BatchNorm layers: {bn_layers}")

    @property
    def total_embed_dim(self) -> int:
        return self.embed_dim

    def _stem_key_for(self, actions: torch.Tensor | None = None, task_name: str | None = None) -> str:
        if actions is not None:
            if actions.ndim == 4:
                d_a = int(actions.shape[-1])
            elif actions.ndim == 3:
                flat_dim = int(actions.shape[-1])
                if flat_dim % self.frameskip != 0:
                    raise ValueError(
                        f"Flattened action dim {flat_dim} not divisible by frameskip={self.frameskip}"
                    )
                d_a = flat_dim // self.frameskip
            else:
                raise ValueError(f"Expected 3D or 4D actions, got shape {tuple(actions.shape)}")
            key = f"dim_{d_a}"
            if key in self.action_encoders:
                return key
            raise KeyError(
                f"No action stem for action_dim={d_a}; configured dims={self.action_dims}"
            )
        if task_name and task_name in self.task_to_action_dim:
            return f"dim_{int(self.task_to_action_dim[task_name])}"
        return f"dim_{self.active_action_dim}"

    @property
    def action_encoder(self) -> nn.Module:
        return self.action_encoders[f"dim_{self.active_action_dim}"]

    def set_task(self, task_name: str) -> None:
        if task_name in self.task_to_action_dim:
            self.active_action_dim = int(self.task_to_action_dim[task_name])
        elif task_name in ("pusht", "avoidt", "stackt", "pusht_antigoal", "tworoom", "tworoom_route"):
            if 2 in self.action_dims:
                self.active_action_dim = 2
        elif task_name in ("cube", "cube_hop", "cube_diagonal"):
            if 5 in self.action_dims:
                self.active_action_dim = 5

    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode (B, T, 3, H, W) -> (B, T, D) or (N, 3, H, W) -> (N, D)."""
        if pixels.ndim == 4:
            return self.encoder(pixels.float())
        if pixels.ndim == 5:
            b, t = pixels.shape[:2]
            z = self.encoder(pixels.flatten(0, 1).float())
            return z.view(b, t, self.embed_dim)
        raise ValueError(f"Expected 4D or 5D pixel tensor, got shape {tuple(pixels.shape)}")

    def encode_actions(self, actions: torch.Tensor, task_name: str | None = None) -> torch.Tensor:
        key = self._stem_key_for(actions=actions, task_name=task_name)
        if actions.ndim == 4:
            actions = actions.reshape(actions.shape[0], actions.shape[1], -1)
        return self.action_encoders[key](actions.float())

    def encode(self, info: dict, task_name: str | None = None) -> dict:
        """JEPA/eval-compatible encode: info['pixels'] (B, T, C, H, W) -> info['emb'] (B, T, D)."""
        z = self.encode_pixels(info["pixels"])
        info["emb"] = z
        info["slots"] = z.unsqueeze(2)
        if "action" in info:
            info["act_emb"] = self.encode_actions(info["action"], task_name=task_name)
        return info

    def predict_delta(self, z: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """Return predicted tangent delta c * g_psi(z, a) of shape (B, T, D)."""
        raw = self.predictor(z, act_emb)  # (B, T, D)
        b, t, d = raw.shape
        out = self.pred_proj(raw.reshape(b * t, d)).view(b, t, d)
        if self.predictor_mode == "gated_tangent":
            assert self.tangent_gate is not None
            return self.tangent_gate.view(1, 1, d) * out
        return out

    def predict(
        self,
        emb: torch.Tensor,
        act_emb: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict next-step latents z_hat_{t+1} of shape (B, T, D)."""
        out = self.predict_delta(emb, act_emb)
        if self.predictor_mode == "gated_tangent":
            return emb + out
        return out

    def rollout_with_pos(
        self,
        z_hist: torch.Tensor,
        pos_hist: torch.Tensor | None,
        all_act_flat: torch.Tensor,
        num_past: int,
        n_dyn_steps: int,
        hs: int | None = None,
        task_name: str | None = None,
        residual_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive latent rollout (differentiable wrt actions), matching eval_lewm_with_policy_v2.

        Args:
            residual_offset: Optional (B, D) 1-step CWM residual r_{t-1} added per step (Row 0b).
        """
        hs = int(hs or self.history_size)
        b = z_hist.shape[0]
        cur_z = z_hist  # (B, H_init, D)
        all_act_emb = self.encode_actions(all_act_flat, task_name=task_name)

        preds = []
        for step in range(n_dyn_steps):
            act_seq = all_act_emb[:, : num_past + step + 1]
            z_trunc = cur_z[:, -hs:]
            a_trunc = act_seq[:, -hs:]
            if a_trunc.shape[1] < z_trunc.shape[1]:
                z_trunc = z_trunc[:, -a_trunc.shape[1] :]
            next_z = self.predict(z_trunc, a_trunc)[:, -1:]  # (B, 1, D)
            if residual_offset is not None:
                next_z = next_z + residual_offset.unsqueeze(1)
            preds.append(next_z[:, 0])
            if step + 1 < n_dyn_steps:
                cur_z = torch.cat([cur_z, next_z], dim=1)

        pred_seq = torch.stack(preds, dim=1)  # (B, n_dyn_steps, D)
        dummy_pos = pred_seq.new_zeros((b, n_dyn_steps, 1, 2))
        return pred_seq, dummy_pos

    def compute_dynamics_loss(
        self,
        z: torch.Tensor,
        act_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (scalar_dyn_loss, per_sample_error (B,)) matching predictor_mode."""
        z_in = z[:, :-1]
        z_next = z[:, 1:]
        a_in = act_emb[:, :-1]

        if self.predictor_mode == "gated_tangent":
            pred_delta = self.predict_delta(z_in, a_in)
            true_delta = z_next - z_in
            err = (pred_delta - true_delta).float().square()  # (B, T-1, D)
        else:
            pred_next = self.predict(z_in, a_in)
            err = (pred_next - z_next).float().square()

        per_sample = err.mean(dim=(1, 2))  # (B,)
        return per_sample.mean(), per_sample

    def compute_regularization(
        self,
        z: torch.Tensor,
        z_anc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Compute (reg_loss, smooth_loss, diag_dict) according to self.reg_mode."""
        diag: dict[str, torch.Tensor] = {}
        if self.reg_mode == "ec_svreg":
            if z_anc is None:
                # Fallback to first frame of window if no separate anchor provided
                z_anc = z[:, :1]
            reg_loss, reg_diag = safeguarded_ec_svreg(
                z, z_anc, alpha=self.alpha, num_proj=self.num_proj
            )
            smooth_loss = chord_smoothness_loss(z, z_anc)
            diag.update(reg_diag)
        elif self.reg_mode == "slow_svreg":
            reg_loss, smooth_loss = slow_svreg_loss(
                z, slow_frac=self.slow_frac, num_proj=self.num_proj
            )
        elif self.reg_mode == "sigreg":
            assert self.sigreg is not None
            # SIGReg expects (T, B, D)
            reg_loss = self.sigreg(z.transpose(0, 1).contiguous().float())
            smooth_loss = z.new_zeros((), dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported reg_mode: {self.reg_mode!r}")

        diag["eta_dyn"] = torch.tensor(compute_dynamic_share(z, z_anc), device=z.device)
        return reg_loss, smooth_loss, diag

    def compute_training_losses(
        self,
        pixels: torch.Tensor,
        actions: torch.Tensor,
        anchor_pixels: torch.Tensor | None = None,
        task_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single-batch forward pass returning total loss, dynamics loss, regularizer, and per-sample error."""
        z = self.encode_pixels(pixels)  # (B, T, D)
        act_emb = self.encode_actions(actions, task_name=task_name)
        z_anc = self.encode_pixels(anchor_pixels) if anchor_pixels is not None else None

        dyn_loss, per_sample_err = self.compute_dynamics_loss(z, act_emb)
        reg_loss, smooth_loss, diag = self.compute_regularization(z, z_anc)

        total = dyn_loss + self.w_reg * reg_loss + self.w_smooth * smooth_loss
        out: dict[str, torch.Tensor] = {
            "loss": total,
            "dyn_loss": dyn_loss,
            "reg_loss": reg_loss,
            "smooth_loss": smooth_loss,
            "per_sample_err": per_sample_err.detach(),
            "z": z,
            "z_anc": z_anc if z_anc is not None else z[:, :1],
        }
        out.update(diag)
        if self.tangent_gate is not None:
            out["gate_mean_abs"] = self.tangent_gate.detach().abs().mean()
        return out


def save_tg_jepa(model: TGJEPA, config: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(config)
    cfg["model_type"] = "tg_jepa"
    torch.save({"model": model.state_dict(), "config": cfg}, path)


def load_tg_jepa(
    path: str | Path,
    device: str | torch.device = "cpu",
    task_name: str | None = None,
) -> tuple[TGJEPA, dict]:
    path = Path(path)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "config" in ckpt:
        cfg = ckpt["config"]
    else:
        cfg_file = path.parent / "jepa_config.json"
        cfg = json.loads(cfg_file.read_text())

    task_dims = cfg.get("task_action_dims") or cfg.get("task_to_action_dim") or {}
    action_dims = cfg.get("action_dims") or list(task_dims.values()) or [2]

    model = TGJEPA(
        action_dims=action_dims,
        task_to_action_dim=task_dims,
        frameskip=int(cfg.get("frameskip", 5)),
        history_size=int(cfg.get("history_size", 3)),
        embed_dim=int(cfg.get("embed_dim", 192)),
        proj_hidden=int(cfg.get("proj_hidden", 512)),
        depth=int(cfg.get("depth", 6)),
        heads=int(cfg.get("heads", 16)),
        dim_head=int(cfg.get("dim_head", 64)),
        mlp_dim=int(cfg.get("mlp_dim", 2048)),
        dropout=float(cfg.get("dropout", 0.1)),
        emb_dropout=float(cfg.get("emb_dropout", 0.0)),
        crop_size=int(cfg.get("crop_size", 202)),
        predictor_mode=cfg.get("predictor_mode", "gated_tangent"),
        c0=float(cfg.get("c0", 0.1)),
        reg_mode=cfg.get("reg_mode", "ec_svreg"),
        alpha=float(cfg.get("alpha", 0.1)),
        w_reg=float(cfg.get("w_reg", 0.05)),
        w_smooth=float(cfg.get("w_smooth", 0.05)),
        slow_frac=float(cfg.get("slow_frac", 0.125)),
        num_proj=int(cfg.get("num_proj", 1024)),
        active_task=task_name or cfg.get("active_task"),
    )
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    if task_name is not None:
        model.set_task(task_name)
    return model.to(device).eval(), cfg
