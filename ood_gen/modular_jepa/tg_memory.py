"""Gauge-Locked & Surprise Replay Buffer for TG-JEPA (Section 2, Rows 4 & 5).

Stores a compact episode-level / window-level replay buffer M (`1-2%` episodes, ~2k windows)
with:
  - Raw pixel windows stored as `uint8` (compact RAM, zero NFS I/O during replay)
  - Cached past-phase encoder latents `z_star = f_{theta_past}(o)` (<3 MB for 2k frames!)
    for gauge-locking loss `gamma * ||f_theta(o_M) - z_M^*||_2^2`
  - Per-window online surprise score `s_i = ||c * g_psi - Delta z_t||_2^2` for
    Surprise Replay (`p_i proportional to (s_i + eps)^tau`), oversampling rare contacts
  - Optional decoupled anchor-vs-dynamics capacity for the buffer ablation (`256` z* anchors
    vs `|M| in {0.5%, 2%, 5%}` dynamics replay).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from .datasets import IMAGENET_MEAN, IMAGENET_STD

SamplingMode = Literal["uniform", "surprise"]


class GaugeAnchorReplayBuffer:
    """Task-ID-free replay buffer storing uint8 windows, actions, cached z*, and surprise scores."""

    def __init__(
        self,
        capacity: int = 2048,
        img_size: int = 224,
        surprise_temp: float = 1.0,
        surprise_eps: float = 1e-4,
        anchor_budget: int | None = None,
        seed: int = 0,
    ) -> None:
        self.capacity = int(capacity)
        self.img_size = int(img_size)
        self.surprise_temp = float(surprise_temp)
        self.surprise_eps = float(surprise_eps)
        self.anchor_budget = int(anchor_budget) if anchor_budget is not None else None
        self._rng = np.random.default_rng(seed)

        # Parallel lists of compact CPU entries
        self._pix_u8: list[torch.Tensor] = []  # (T, 3, H, W) uint8
        self._anc_u8: list[torch.Tensor] = []  # (1, 3, H, W) uint8
        self._actions: list[torch.Tensor] = []  # (T, fs, d_a) float32
        self._z_star: list[torch.Tensor] = []  # (T, D) float32
        self._z_anc_star: list[torch.Tensor] = []  # (1, D) float32
        self._surprise: list[float] = []
        self._action_dims: list[int] = []
        self._task_names: list[str] = []
        self._is_anchor: list[bool] = []
        self._n_seen: int = 0

        self._img_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 1, 3, 1, 1)
        self._img_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self._pix_u8)

    @property
    def num_anchors(self) -> int:
        return int(sum(self._is_anchor))

    @torch.no_grad()
    def populate_from_dataset(
        self,
        dataset,
        model,
        task_name: str,
        max_windows: int,
        device: torch.device,
        batch_size: int = 32,
        use_bf16: bool = False,
        anchor_fraction: float | None = None,
    ) -> int:
        """Sample up to `max_windows` windows from `dataset` after finishing a phase,
        cache frozen `z_star = f_{theta_past}(o)` and initial surprise error, and insert into M
        using balanced per-phase replacement so all past phases retain representation.
        """
        if self.capacity <= 0 or max_windows <= 0 or len(dataset) == 0:
            return 0

        n_take = min(int(max_windows), len(dataset))
        sel_indices = np.sort(self._rng.choice(len(dataset), size=n_take, replace=False))

        was_training = model.training
        model.eval()

        # First collect new items in mini-batches so encoding runs fast on GPU
        new_entries: list[tuple] = []
        prev_u8_flag = getattr(dataset, "return_uint8", False)
        dataset.return_uint8 = True
        try:
            for start in range(0, n_take, batch_size):
                batch_idx = sel_indices[start : start + batch_size]
                items = [dataset[int(i)] for i in batch_idx]
                pix = torch.stack([it["pixels"] for it in items], dim=0).to(device)
                anc = torch.stack([it["anchor_pixels"] for it in items], dim=0).to(device)
                act = torch.stack([it["action"] for it in items], dim=0).to(device)
                pix_u8 = [it["pixels_u8"].contiguous().cpu() for it in items]
                anc_u8 = [it["anchor_u8"].contiguous().cpu() for it in items]
                act_cpu = [it["action"].detach().float().cpu() for it in items]

                amp_dtype = torch.bfloat16 if (use_bf16 and torch.cuda.is_bf16_supported()) else torch.float16
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16):
                    z = model.encode_pixels(pix)  # (B, T, D)
                    z_anc = model.encode_pixels(anc)  # (B, 1, D)
                    act_emb = model.encode_actions(act, task_name=task_name)
                    _, per_err = model.compute_dynamics_loss(z, act_emb)

                z_cpu = z.detach().float().cpu()
                z_anc_cpu = z_anc.detach().float().cpu()
                err_cpu = per_err.detach().float().cpu().tolist()
                d_a = int(act.shape[-1])

                for i in range(len(items)):
                    new_entries.append(
                        (
                            pix_u8[i],
                            anc_u8[i],
                            act_cpu[i],
                            z_cpu[i],
                            z_anc_cpu[i],
                            float(err_cpu[i]),
                            d_a,
                            task_name,
                        )
                    )
        finally:
            dataset.return_uint8 = prev_u8_flag
            if was_training:
                model.train()

        # Rebalance buffer across past tasks to stay within self.capacity
        if len(self._pix_u8) + len(new_entries) <= self.capacity:
            for entry in new_entries:
                self._append_entry(entry, is_anchor=True)
        else:
            # Equal quota across tasks present (existing + new)
            existing_tasks = sorted(set(self._task_names) | {task_name})
            per_task_cap = max(1, self.capacity // len(existing_tasks))
            # Prune existing tasks down to per_task_cap
            keep_indices: list[int] = []
            for tn in existing_tasks:
                idxs = [i for i, t in enumerate(self._task_names) if t == tn]
                if len(idxs) > per_task_cap:
                    chosen = self._rng.choice(idxs, size=per_task_cap, replace=False)
                    keep_indices.extend(sorted(int(x) for x in chosen))
                else:
                    keep_indices.extend(idxs)
            self._subset_inplace(sorted(keep_indices))

            room = max(0, self.capacity - len(self._pix_u8))
            if len(new_entries) > room and room > 0:
                chosen = self._rng.choice(len(new_entries), size=room, replace=False)
                new_entries = [new_entries[int(i)] for i in sorted(chosen)]
            for entry in new_entries[:room]:
                self._append_entry(entry, is_anchor=True)

        # Optionally restrict which stored items participate in gauge anchor loss (for buffer ablation)
        if self.anchor_budget is not None:
            n_tot = len(self._pix_u8)
            n_anc = min(self.anchor_budget, n_tot)
            chosen_anc = set(self._rng.choice(n_tot, size=n_anc, replace=False).tolist())
            self._is_anchor = [i in chosen_anc for i in range(n_tot)]
        elif anchor_fraction is not None:
            n_tot = len(self._pix_u8)
            n_anc = max(1, int(round(anchor_fraction * n_tot)))
            chosen_anc = set(self._rng.choice(n_tot, size=n_anc, replace=False).tolist())
            self._is_anchor = [i in chosen_anc for i in range(n_tot)]

        return len(new_entries)

    def _append_entry(self, entry: tuple, is_anchor: bool = True) -> None:
        pix_u8, anc_u8, act, z_s, z_anc_s, err, d_a, tn = entry
        self._pix_u8.append(pix_u8)
        self._anc_u8.append(anc_u8)
        self._actions.append(act)
        self._z_star.append(z_s)
        self._z_anc_star.append(z_anc_s)
        self._surprise.append(err)
        self._action_dims.append(d_a)
        self._task_names.append(tn)
        self._is_anchor.append(is_anchor)
        self._n_seen += 1

    def _subset_inplace(self, keep: list[int]) -> None:
        self._pix_u8 = [self._pix_u8[i] for i in keep]
        self._anc_u8 = [self._anc_u8[i] for i in keep]
        self._actions = [self._actions[i] for i in keep]
        self._z_star = [self._z_star[i] for i in keep]
        self._z_anc_star = [self._z_anc_star[i] for i in keep]
        self._surprise = [self._surprise[i] for i in keep]
        self._action_dims = [self._action_dims[i] for i in keep]
        self._task_names = [self._task_names[i] for i in keep]
        self._is_anchor = [self._is_anchor[i] for i in keep]

    def _norm_batch_u8(self, u8_stack: torch.Tensor, device: torch.device) -> torch.Tensor:
        # u8_stack: (B, T, 3, H, W)
        x = u8_stack.to(device=device, non_blocking=True).float() / 255.0
        b, t, c, h, w = x.shape
        if (h, w) != (self.img_size, self.img_size):
            x = F.interpolate(
                x.view(b * t, c, h, w),
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            ).view(b, t, c, self.img_size, self.img_size)
        mean = self._img_mean.to(device=device)
        std = self._img_std.to(device=device)
        return (x - mean) / std

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        sampling_mode: SamplingMode = "uniform",
        anchors_only: bool = False,
    ) -> list[dict] | None:
        """Sample a replay batch grouped by action_dim so mixed Track A streams run cleanly.

        Returns a list of dicts (one per action_dim present in the draw), each containing:
          `indices`, `pixels`, `anchor_pixels`, `action`, `z_star`, `z_anc_star`, `is_anchor`, `action_dim`.
        """
        n_total = len(self._pix_u8)
        if n_total == 0 or batch_size <= 0:
            return None

        if anchors_only:
            pool = np.array([i for i, flag in enumerate(self._is_anchor) if flag], dtype=np.int64)
            if pool.size == 0:
                return None
        else:
            pool = np.arange(n_total, dtype=np.int64)

        k = min(int(batch_size), int(pool.size))
        if sampling_mode == "surprise" and not anchors_only:
            scores = np.array([self._surprise[int(i)] for i in pool], dtype=np.float64)
            weights = np.power(np.maximum(scores, 0.0) + self.surprise_eps, self.surprise_temp)
            w_sum = weights.sum()
            if not np.isfinite(w_sum) or w_sum <= 0.0:
                probs = None
            else:
                probs = weights / w_sum
            chosen = self._rng.choice(pool, size=k, replace=False, p=probs)
        else:
            chosen = self._rng.choice(pool, size=k, replace=False)

        # Group by action_dim (task-ID-free grouping so tensor shapes stack cleanly)
        by_dim: dict[int, list[int]] = {}
        for idx in chosen.tolist():
            d_a = self._action_dims[idx]
            by_dim.setdefault(d_a, []).append(idx)

        groups: list[dict] = []
        for d_a, idxs in by_dim.items():
            pix = self._norm_batch_u8(torch.stack([self._pix_u8[i] for i in idxs], dim=0), device)
            anc = self._norm_batch_u8(torch.stack([self._anc_u8[i] for i in idxs], dim=0), device)
            act = torch.stack([self._actions[i] for i in idxs], dim=0).to(device=device, non_blocking=True)
            z_s = torch.stack([self._z_star[i] for i in idxs], dim=0).to(device=device, non_blocking=True)
            z_anc_s = torch.stack([self._z_anc_star[i] for i in idxs], dim=0).to(
                device=device, non_blocking=True
            )
            anc_mask = torch.tensor(
                [self._is_anchor[i] for i in idxs], dtype=torch.bool, device=device
            )
            groups.append(
                {
                    "indices": idxs,
                    "action_dim": d_a,
                    "pixels": pix,
                    "anchor_pixels": anc,
                    "action": act,
                    "z_star": z_s,
                    "z_anc_star": z_anc_s,
                    "is_anchor": anc_mask,
                }
            )
        return groups

    def update_surprises(self, indices: list[int], errors: torch.Tensor) -> None:
        """EMA-update surprise scores for sampled indices with freshly observed prediction errors."""
        err_list = errors.detach().float().cpu().tolist()
        for idx, e in zip(indices, err_list):
            if np.isfinite(e):
                self._surprise[idx] = 0.5 * self._surprise[idx] + 0.5 * float(e)

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for t in self._task_names:
            counts[t] = counts.get(t, 0) + 1
        return {
            "total": len(self._pix_u8),
            "num_anchors": self.num_anchors,
            "by_task": counts,
            "mean_surprise": float(np.mean(self._surprise)) if self._surprise else 0.0,
            "max_surprise": float(np.max(self._surprise)) if self._surprise else 0.0,
        }
