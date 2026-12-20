"""Fixed-size residual reservoir for Reservoir TC-SIGReg (Res-TC).

Stores temporally centered latent residuals so SIGReg can see past-task
geometry after those tasks leave the current minibatch.
"""

from __future__ import annotations

import random
from typing import Sequence

import torch


def temporal_residuals(z: torch.Tensor) -> torch.Tensor:
    """Center along time: R_t = z_t - mean_W(z). Accepts (B, T, ...) or (B, T, K, D)."""
    if z.ndim < 2:
        raise ValueError(f"Expected at least (B, T, ...), got shape {tuple(z.shape)}")
    return z - z.mean(dim=1, keepdim=True)


class ResidualReservoir:
    """Reservoir of detached temporal residuals for stream-safe SIGReg.

    Each entry is a single trajectory residual window with shape ``(T, K, D)``
    (or ``(T, D)`` if K is absent). Sampling returns a batched tensor on the
    requested device for concatenation with the current residual batch.
    """

    def __init__(self, capacity: int, seed: int = 0) -> None:
        if capacity < 0:
            raise ValueError(f"capacity must be >= 0, got {capacity}")
        self.capacity = int(capacity)
        self._buf: list[torch.Tensor] = []
        self._n_seen = 0
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._buf)

    @property
    def n_seen(self) -> int:
        return self._n_seen

    def clear(self) -> None:
        self._buf.clear()
        self._n_seen = 0

    @torch.no_grad()
    def add_raw(self, z: torch.Tensor) -> None:
        """Add a batch of raw latents after temporal centering."""
        if self.capacity == 0:
            return
        r = temporal_residuals(z.detach())
        self.add_residuals(r)

    @torch.no_grad()
    def add_residuals(self, r: torch.Tensor) -> None:
        """Add a batch of already-centered residuals ``(B, T, ...)``."""
        if self.capacity == 0:
            return
        if r.ndim < 3:
            raise ValueError(f"Expected residual batch (B, T, ...), got {tuple(r.shape)}")
        cpu = r.detach().float().cpu()
        for i in range(cpu.shape[0]):
            item = cpu[i].contiguous()  # (T, ...)
            self._n_seen += 1
            if len(self._buf) < self.capacity:
                self._buf.append(item)
            else:
                # Standard reservoir sampling: replace with prob capacity / n_seen
                j = self._rng.randint(0, self._n_seen - 1)
                if j < self.capacity:
                    self._buf[j] = item

    def sample(self, n: int, device: torch.device | str | None = None) -> torch.Tensor | None:
        """Sample up to ``n`` residual windows; returns ``(n', T, ...)`` or None if empty."""
        if not self._buf or n <= 0:
            return None
        n = min(int(n), len(self._buf))
        idxs = self._rng.sample(range(len(self._buf)), n)
        out = torch.stack([self._buf[i] for i in idxs], dim=0)
        if device is not None:
            out = out.to(device=device, non_blocking=True)
        return out

    def state_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "n_seen": self._n_seen,
            "buf": [t.clone() for t in self._buf],
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.capacity = int(state["capacity"])
        self._n_seen = int(state["n_seen"])
        self._buf = [t.clone() for t in state["buf"]]
        self._rng.setstate(state["rng_state"])


class TransitionReplayBuffer:
    """Matched-size buffer of raw (pixels, actions, task) for random-replay / pred-replay controls."""

    def __init__(self, capacity: int, seed: int = 0) -> None:
        if capacity < 0:
            raise ValueError(f"capacity must be >= 0, got {capacity}")
        self.capacity = int(capacity)
        self._pixels: list[torch.Tensor] = []
        self._actions: list[torch.Tensor] = []
        self._tasks: list[str] = []
        self._n_seen = 0
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._pixels)

    @torch.no_grad()
    def add_batch(self, pixels: torch.Tensor, actions: torch.Tensor, task_name: str) -> None:
        if self.capacity == 0:
            return
        pix = pixels.detach().float().cpu()
        act = actions.detach().float().cpu()
        for i in range(pix.shape[0]):
            self._n_seen += 1
            item_p, item_a = pix[i].contiguous(), act[i].contiguous()
            if len(self._pixels) < self.capacity:
                self._pixels.append(item_p)
                self._actions.append(item_a)
                self._tasks.append(task_name)
            else:
                j = self._rng.randint(0, self._n_seen - 1)
                if j < self.capacity:
                    self._pixels[j] = item_p
                    self._actions[j] = item_a
                    self._tasks[j] = task_name

    def sample(
        self, n: int, device: torch.device | str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]] | None:
        if not self._pixels or n <= 0:
            return None
        n = min(int(n), len(self._pixels))
        idxs = self._rng.sample(range(len(self._pixels)), n)
        pixels = torch.stack([self._pixels[i] for i in idxs], dim=0)
        actions = torch.stack([self._actions[i] for i in idxs], dim=0)
        tasks = [self._tasks[i] for i in idxs]
        if device is not None:
            pixels = pixels.to(device=device, non_blocking=True)
            actions = actions.to(device=device, non_blocking=True)
        return pixels, actions, tasks

    def sample_by_task(
        self, task_name: str, n: int, device: torch.device | str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        idxs = [i for i, t in enumerate(self._tasks) if t == task_name]
        if not idxs or n <= 0:
            return None
        n = min(int(n), len(idxs))
        chosen = self._rng.sample(idxs, n)
        pixels = torch.stack([self._pixels[i] for i in chosen], dim=0)
        actions = torch.stack([self._actions[i] for i in chosen], dim=0)
        if device is not None:
            pixels = pixels.to(device=device, non_blocking=True)
            actions = actions.to(device=device, non_blocking=True)
        return pixels, actions

    def tasks_present(self) -> Sequence[str]:
        return sorted(set(self._tasks))
