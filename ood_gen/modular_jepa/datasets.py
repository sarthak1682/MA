"""Fast HDF5 Window Datasets for Oracle Push-T and Multi-Task Pixel JEPA.

Reuses ``H5Frames`` and ``read_episode_meta`` / ``read_actions`` from ``lewam.train.datasets``,
while supporting episode-level train/val splitting, OOD evaluation datasets with training
normalization stats, and balanced multi-task batch iteration across Push-T, TwoRoom, and Cube.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator, Sequence

# Disable HDF5 advisory locking on NFS to prevent hangs when reading shared datasets
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lewam.train.datasets import H5Frames, read_actions, read_episode_meta

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_STATS_JSON = Path(
    "/nfs/data5/parikh/lewam_ood/AnyGoal/anygoal/resources/train/toy_predictors/statistics/pusht_expert_train_10d.json"
)
DEFAULT_DATASET_DIR = Path("/nfs/data5/parikh/lewam_ood/storage/datasets")

TASK_DEFAULT_DATASETS = {
    "pusht": "pusht_expert_train.h5",
    "tworoom": "tworoom.h5",
    "cube": "cube_single_expert.h5",
}


def load_pusht_10d_stats(stats_path: str | Path | None = None) -> dict:
    p = Path(stats_path) if stats_path is not None else DEFAULT_STATS_JSON
    return json.loads(p.read_text())


def raw7_to_canonical10(
    raw_state: np.ndarray,
    goal_pos: tuple[float, float] = (256.0, 256.0),
    goal_angle: float = float(np.pi / 4.0),
) -> np.ndarray:
    """Convert raw 7D Push-T state [agent_x, agent_y, block_x, block_y, theta, ...] to 10D canonical."""
    raw = np.asarray(raw_state, dtype=np.float32)
    n = raw.shape[0]
    out = np.empty((n, 10), dtype=np.float32)
    out[:, 0] = goal_pos[0]
    out[:, 1] = goal_pos[1]
    out[:, 2] = np.sin(goal_angle)
    out[:, 3] = np.cos(goal_angle)
    out[:, 4] = raw[:, 2]  # block_x
    out[:, 5] = raw[:, 3]  # block_y
    out[:, 6] = np.sin(raw[:, 4])  # block_sin
    out[:, 7] = np.cos(raw[:, 4])  # block_cos
    out[:, 8] = raw[:, 0]  # agent_x
    out[:, 9] = raw[:, 1]  # agent_y
    return out


def normalize_tensor(arr: np.ndarray | torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    t = torch.as_tensor(arr, dtype=torch.float32)
    m = torch.tensor(mean, dtype=torch.float32, device=t.device)
    s = torch.tensor(std, dtype=torch.float32, device=t.device).clamp_min(1e-6)
    return torch.nan_to_num((t - m) / s, nan=0.0)


def _split_episodes(
    num_episodes: int,
    split: str,
    train_frac: float = 0.9,
    split_seed: int = 3072,
) -> np.ndarray:
    if split == "all":
        return np.arange(num_episodes, dtype=np.int64)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(num_episodes)
    n_train = max(1, int(round(train_frac * num_episodes)))
    if split == "train":
        return np.sort(perm[:n_train]).astype(np.int64)
    if split == "val":
        return np.sort(perm[n_train:]).astype(np.int64) if n_train < num_episodes else np.sort(perm[-1:])
    raise ValueError(f"Unknown split {split!r}; expected 'train', 'val', or 'all'")


def _build_window_starts(
    ep_offsets: np.ndarray,
    ep_lens: np.ndarray,
    episode_ids: np.ndarray,
    frameskip: int,
    num_steps: int,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (global_start_rows, episode_end_rows) for every valid window of `num_steps` at `frameskip`."""
    span = (num_steps - 1) * frameskip
    starts_list = []
    ep_ends_list = []
    for ep_i in episode_ids:
        off = int(ep_offsets[ep_i])
        length = int(ep_lens[ep_i])
        max_local = length - 1 - span
        if max_local < 0:
            continue
        t = np.arange(0, max_local + 1, stride, dtype=np.int64)
        starts_list.append(off + t)
        ep_ends_list.append(np.full(t.size, off + length - 1, dtype=np.int64))
    if not starts_list:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    return np.concatenate(starts_list), np.concatenate(ep_ends_list)


def _detect_pixel_column(dataset_path: str | Path) -> str:
    with h5py.File(str(dataset_path), "r") as f:
        if "pixels" in f:
            return "pixels"
        for k in sorted(f.keys()):
            if k.startswith("pixels"):
                return k
    raise KeyError(f"No pixel column found in {dataset_path}")


class OraclePushTWindowDataset(Dataset):
    """Windowed 10D state + action chunk dataset for Step 1 Oracle Push-T experiments."""

    def __init__(
        self,
        dataset_path: str | Path,
        stats_path: str | Path | None = None,
        frameskip: int = 5,
        history_size: int = 3,
        num_preds: int = 1,
        split: str = "train",
        train_frac: float = 0.9,
        split_seed: int = 3072,
        stride: int = 1,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.dataset_path = Path(dataset_path)
        self.frameskip = int(frameskip)
        self.num_steps = int(history_size) + int(num_preds)
        stats = load_pusht_10d_stats(stats_path)
        self.stats = stats

        ep_offsets, ep_lens = read_episode_meta(str(self.dataset_path))
        ep_ids = _split_episodes(len(ep_offsets), split=split, train_frac=train_frac, split_seed=split_seed)
        self.starts, self.ep_ends = _build_window_starts(
            ep_offsets, ep_lens, ep_ids, frameskip=self.frameskip, num_steps=self.num_steps, stride=stride
        )
        if max_samples is not None and len(self.starts) > max_samples:
            rng = np.random.default_rng(split_seed)
            sel = np.sort(rng.choice(len(self.starts), size=max_samples, replace=False))
            self.starts = self.starts[sel]
            self.ep_ends = self.ep_ends[sel]

        with h5py.File(str(self.dataset_path), "r") as f:
            raw_state = np.asarray(f["state"][:], dtype=np.float32)
            raw_act = np.asarray(f["action"][:], dtype=np.float32)

        canon_state = raw7_to_canonical10(raw_state)
        self.states = normalize_tensor(canon_state, stats["state"]["mean"], stats["state"]["std"])
        self.actions = normalize_tensor(raw_act, stats["action"]["mean"], stats["action"]["std"])

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s0 = int(self.starts[idx])
        ep_end = int(self.ep_ends[idx])
        frame_rows = s0 + torch.arange(self.num_steps) * self.frameskip
        states = self.states[frame_rows]  # (T, 10)

        # Action blocks: (T, fs, 2); clamp indices beyond episode end cleanly (last block unused by next-step loss)
        act_offsets = torch.arange(self.num_steps)[:, None] * self.frameskip + torch.arange(self.frameskip)[None, :]
        act_rows = (s0 + act_offsets).clamp_max(ep_end)
        actions = self.actions[act_rows]  # (T, fs, 2)
        return {"state": states, "action": actions}


class PixelJEPAWindowDataset(Dataset):
    """Windowed pixel + action dataset reusing LeWAM's ``H5Frames`` with ImageNet normalization."""

    def __init__(
        self,
        dataset_path: str | Path,
        task_name: str = "pusht",
        frameskip: int = 5,
        history_size: int = 3,
        num_preds: int = 1,
        img_size: int = 224,
        split: str = "train",
        train_frac: float = 0.9,
        split_seed: int = 3072,
        stride: int = 1,
        action_stats: tuple[Sequence[float], Sequence[float]] | None = None,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.dataset_path = Path(dataset_path)
        self.task_name = task_name
        self.frameskip = int(frameskip)
        self.num_steps = int(history_size) + int(num_preds)
        self.img_size = int(img_size)

        img_col = _detect_pixel_column(self.dataset_path)
        self.frames = H5Frames(str(self.dataset_path), img_col)

        ep_offsets, ep_lens = read_episode_meta(str(self.dataset_path))
        ep_ids = _split_episodes(len(ep_offsets), split=split, train_frac=train_frac, split_seed=split_seed)
        self.starts, self.ep_ends = _build_window_starts(
            ep_offsets, ep_lens, ep_ids, frameskip=self.frameskip, num_steps=self.num_steps, stride=stride
        )
        if max_samples is not None and len(self.starts) > max_samples:
            rng = np.random.default_rng(split_seed)
            sel = np.sort(rng.choice(len(self.starts), size=max_samples, replace=False))
            self.starts = self.starts[sel]
            self.ep_ends = self.ep_ends[sel]

        if action_stats is None:
            actions_half, (mean, std) = read_actions(str(self.dataset_path))
            self.actions = torch.nan_to_num(actions_half.float(), nan=0.0)
            self.action_stats = (list(mean), list(std))
        else:
            mean, std = action_stats
            with h5py.File(str(self.dataset_path), "r") as f:
                raw_act = np.asarray(f["action"][:], dtype=np.float32)
            self.actions = normalize_tensor(raw_act, mean, std)
            self.action_stats = (list(mean), list(std))

        self._img_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self._img_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s0 = int(self.starts[idx])
        ep_end = int(self.ep_ends[idx])
        frame_rows = [int(s0 + k * self.frameskip) for k in range(self.num_steps)]
        imgs = self.frames[frame_rows].float() / 255.0  # (T, 3, H, W)
        if imgs.shape[-2:] != (self.img_size, self.img_size):
            imgs = F.interpolate(
                imgs, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
            )
        imgs = (imgs - self._img_mean) / self._img_std

        act_offsets = torch.arange(self.num_steps)[:, None] * self.frameskip + torch.arange(self.frameskip)[None, :]
        act_rows = (s0 + act_offsets).clamp_max(ep_end)
        actions = self.actions[act_rows]  # (T, fs, d_a)
        return {"pixels": imgs, "action": actions}


class MultiTaskBalancedBatchIterator:
    """Cycles evenly across task DataLoaders, yielding ``(task_name, batch)`` tuples."""

    def __init__(self, loaders: dict[str, DataLoader], steps_per_epoch: int) -> None:
        self.loaders = loaders
        self.task_names = list(loaders.keys())
        self.steps_per_epoch = int(steps_per_epoch)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[tuple[str, dict[str, torch.Tensor]]]:
        iters = {k: iter(v) for k, v in self.loaders.items()}
        for step in range(self.steps_per_epoch):
            task = self.task_names[step % len(self.task_names)]
            try:
                batch = next(iters[task])
            except StopIteration:
                iters[task] = iter(self.loaders[task])
                batch = next(iters[task])
            yield task, batch
