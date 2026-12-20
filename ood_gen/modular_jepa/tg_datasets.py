"""Anchor-Aware HDF5 Window Datasets & Track A / Track B Registry for TG-JEPA.

Key additions over `datasets.py`:
  1. Intra-episode anchor sampling (`anchor_pixels`): every window `(z_{t-h:t+1})` is paired
     with one random frame `o_anc` drawn uniformly from the *same episode* for EC-SVReg
     and normalized chord smoothness without any task IDs.
  2. Complete Track B (Intra-Domain Leave-One-Out Skill Composition) and Track A
     (Cross-Domain Generalist Stream) task & dataset mappings.
  3. Unified domain action statistics: all Push-T arena skills (`pusht`, `avoidt`, `stackt`,
     `pusht_antigoal`) share `pusht_expert_train.h5` action normalization stats; all Cube
     skills (`cube`, `cube_hop`, `cube_diagonal`) share `cube_single_expert.h5` stats.
  4. Leakage-free episode splitting for 400-episode OOD skill datasets when trained on in
     Track B (excludes the exact evaluation episodes sampled by `sample_eval_episodes` for
     `eval_seeds` if requested, or uses deterministic episode holdout).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from lewam.train.datasets import H5Frames, read_actions, read_episode_meta

from .datasets import (
    DEFAULT_DATASET_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    _detect_pixel_column,
    _split_episodes,
    normalize_tensor,
)

# All known training/evaluation HDF5 files by task name
TASK_H5_FILES: dict[str, str] = {
    "pusht": "pusht_expert_train.h5",
    "avoidt": "avoidt_test.h5",
    "stackt": "stackt_test.h5",
    "pusht_antigoal": "pusht_antigoal_test.h5",
    "tworoom": "tworoom.h5",
    "tworoom_route": "tworoom_route_test.h5",
    "cube": "cube_single_expert.h5",
    "cube_hop": "cube_hop_test.h5",
    "cube_diagonal": "cube_diagonal_test.h5",
}

# Domain family determines shared action normalization stats & policy checkpoint
TASK_DOMAIN: dict[str, str] = {
    "pusht": "pusht",
    "avoidt": "pusht",
    "stackt": "pusht",
    "pusht_antigoal": "pusht",
    "tworoom": "tworoom",
    "tworoom_route": "tworoom",
    "cube": "cube",
    "cube_hop": "cube",
    "cube_diagonal": "cube",
}

DOMAIN_BASE_DATASET: dict[str, str] = {
    "pusht": "pusht_expert_train.h5",
    "tworoom": "tworoom.h5",
    "cube": "cube_single_expert.h5",
}

# Standard research program tracks from FINAL_CONT_OOD_JEPA_PROGRAM.pdf
TRACK_SPECS: dict[str, dict] = {
    "B1": {
        "stream": ["pusht", "avoidt", "stackt"],
        "zero_shot_ood": ["pusht_antigoal"],
        "eval_all": ["pusht", "avoidt", "stackt", "pusht_antigoal"],
    },
    "B2": {
        "stream": ["pusht", "avoidt", "pusht_antigoal"],
        "zero_shot_ood": ["stackt"],
        "eval_all": ["pusht", "avoidt", "pusht_antigoal", "stackt"],
    },
    "B_cube": {
        "stream": ["cube", "cube_hop"],
        "zero_shot_ood": ["cube_diagonal"],
        "eval_all": ["cube", "cube_hop", "cube_diagonal"],
    },
    "A": {
        "stream": ["tworoom", "pusht", "cube"],
        "zero_shot_ood": ["tworoom_route", "avoidt", "stackt", "pusht_antigoal", "cube_hop", "cube_diagonal"],
        "eval_all": [
            "tworoom",
            "tworoom_route",
            "pusht",
            "avoidt",
            "stackt",
            "pusht_antigoal",
            "cube",
            "cube_hop",
            "cube_diagonal",
        ],
    },
    "gate_tworoom": {
        "stream": ["tworoom"],
        "zero_shot_ood": ["tworoom_route"],
        "eval_all": ["tworoom", "tworoom_route"],
    },
}


def compute_domain_action_stats(
    domain: str,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
) -> tuple[list[float], list[float]]:
    """Compute canonical (mean, std) action normalization stats from the domain's base dataset."""
    h5_path = Path(dataset_dir) / DOMAIN_BASE_DATASET[domain]
    _, (mean, std) = read_actions(str(h5_path))
    return [float(x) for x in mean], [float(x) for x in std]


def get_eval_episode_ids(
    h5_path: str | Path,
    eval_seeds: Sequence[int] = (0,),
    num_eval: int = 150,
    goal_offset_steps: int = 25,
) -> set[int]:
    """Replicate `lewam.eval.episodes.sample_eval_episodes` to find exact eval episode indices.

    Used to exclude evaluation episodes when training on 400-episode Track B skill files
    (`avoidt_test.h5`, `stackt_test.h5`, `pusht_antigoal_test.h5`, `cube_hop_test.h5`) so
    in-distribution evaluation has zero episode leakage.
    """
    with h5py.File(str(h5_path), "r") as f:
        ep_col = "episode_idx" if "episode_idx" in f else "ep_idx"
        row_episodes = np.asarray(f[ep_col][:], dtype=np.int64).reshape(-1)
        row_steps = np.asarray(f["step_idx"][:], dtype=np.int64).reshape(-1)
        ep_lens = np.asarray(f["ep_len"][:], dtype=np.int64).reshape(-1)

    episode_ids = np.unique(row_episodes)
    # Match sample_eval_episodes exact calculation
    lengths = np.array([int(row_steps[row_episodes == ep].max()) + 1 for ep in episode_ids])
    max_start = lengths - goal_offset_steps - 1
    max_start_by_ep = {int(ep): int(ms) for ep, ms in zip(episode_ids, max_start)}
    row_max_start = np.array([max_start_by_ep[int(ep)] for ep in row_episodes])
    valid = np.nonzero((row_steps <= row_max_start) & (row_max_start >= 0))[0]

    excluded: set[int] = set()
    if len(valid) - 1 < num_eval:
        return excluded

    # Map episode_id value -> 0-based episode index in ep_offset/ep_len
    ep_id_to_idx = {int(ep): idx for idx, ep in enumerate(episode_ids)}
    for seed in eval_seeds:
        rng = np.random.default_rng(int(seed))
        picks = np.sort(valid[rng.choice(len(valid) - 1, size=num_eval, replace=False)])
        for ep_val in row_episodes[picks]:
            if int(ep_val) in ep_id_to_idx:
                excluded.add(ep_id_to_idx[int(ep_val)])
    return excluded


def _build_anchor_windows(
    ep_offsets: np.ndarray,
    ep_lens: np.ndarray,
    episode_ids: np.ndarray,
    frameskip: int,
    num_steps: int,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (starts, ep_starts, ep_ends, ep_ids) for every valid window."""
    span = (num_steps - 1) * frameskip
    starts_l, ep_starts_l, ep_ends_l, ep_ids_l = [], [], [], []
    for ep_i in episode_ids:
        off = int(ep_offsets[ep_i])
        length = int(ep_lens[ep_i])
        max_local = length - 1 - span
        if max_local < 0:
            continue
        t = np.arange(0, max_local + 1, stride, dtype=np.int64)
        starts_l.append(off + t)
        ep_starts_l.append(np.full(t.size, off, dtype=np.int64))
        ep_ends_l.append(np.full(t.size, off + length - 1, dtype=np.int64))
        ep_ids_l.append(np.full(t.size, int(ep_i), dtype=np.int64))
    if not starts_l:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty, empty, empty
    return (
        np.concatenate(starts_l),
        np.concatenate(ep_starts_l),
        np.concatenate(ep_ends_l),
        np.concatenate(ep_ids_l),
    )


class AnchorPixelWindowDataset(Dataset):
    """Windowed pixel + action + intra-episode random anchor dataset for TG-JEPA."""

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
        exclude_episode_indices: set[int] | None = None,
        return_uint8: bool = False,
        deterministic_anchor: bool = False,
    ) -> None:
        super().__init__()
        self.dataset_path = Path(dataset_path)
        self.task_name = task_name
        self.frameskip = int(frameskip)
        self.num_steps = int(history_size) + int(num_preds)
        self.img_size = int(img_size)
        self.return_uint8 = bool(return_uint8)
        self.deterministic_anchor = bool(deterministic_anchor)

        img_col = _detect_pixel_column(self.dataset_path)
        self.frames = H5Frames(str(self.dataset_path), img_col)

        ep_offsets, ep_lens = read_episode_meta(str(self.dataset_path))
        self.num_total_episodes = len(ep_offsets)

        if exclude_episode_indices:
            avail = np.array(
                [i for i in range(len(ep_offsets)) if i not in exclude_episode_indices],
                dtype=np.int64,
            )
            if split == "all":
                ep_ids = avail
            else:
                rng = np.random.default_rng(split_seed)
                perm = rng.permutation(avail)
                n_train = max(1, int(round(train_frac * len(avail))))
                if split == "train":
                    ep_ids = np.sort(perm[:n_train])
                elif split == "val":
                    ep_ids = np.sort(perm[n_train:]) if n_train < len(avail) else np.sort(perm[-1:])
                else:
                    raise ValueError(f"Unknown split {split!r}")
        else:
            ep_ids = _split_episodes(len(ep_offsets), split=split, train_frac=train_frac, split_seed=split_seed)

        self.episode_ids = ep_ids
        self.starts, self.ep_starts, self.ep_ends, self.win_ep_ids = _build_anchor_windows(
            ep_offsets, ep_lens, ep_ids, frameskip=self.frameskip, num_steps=self.num_steps, stride=stride
        )
        if max_samples is not None and len(self.starts) > max_samples:
            rng = np.random.default_rng(split_seed)
            sel = np.sort(rng.choice(len(self.starts), size=max_samples, replace=False))
            self.starts = self.starts[sel]
            self.ep_starts = self.ep_starts[sel]
            self.ep_ends = self.ep_ends[sel]
            self.win_ep_ids = self.win_ep_ids[sel]

        if action_stats is None:
            actions_half, (mean, std) = read_actions(str(self.dataset_path))
            self.actions = torch.nan_to_num(actions_half.float(), nan=0.0)
            self.action_stats = ([float(x) for x in mean], [float(x) for x in std])
        else:
            mean, std = action_stats
            with h5py.File(str(self.dataset_path), "r") as f:
                raw_act = np.asarray(f["action"][:], dtype=np.float32)
            self.actions = normalize_tensor(raw_act, mean, std)
            self.action_stats = ([float(x) for x in mean], [float(x) for x in std])

        self._img_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self._img_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.starts)

    def _normalize_imgs(self, imgs_u8: torch.Tensor) -> torch.Tensor:
        imgs = imgs_u8.float() / 255.0
        if imgs.shape[-2:] != (self.img_size, self.img_size):
            imgs = F.interpolate(
                imgs, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
            )
        return (imgs - self._img_mean) / self._img_std

    def _sample_anchor_row(self, idx: int, ep_start: int, ep_end: int) -> int:
        if ep_end <= ep_start:
            return ep_start
        if self.deterministic_anchor:
            # Deterministic pseudo-random anchor within episode for reproducible val/diagnostics
            h = (idx * 2654435761 + ep_start * 1013904223) & 0xFFFFFFFF
            return ep_start + int(h % (ep_end - ep_start + 1))
        return int(torch.randint(ep_start, ep_end + 1, (1,)).item())

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s0 = int(self.starts[idx])
        ep_start = int(self.ep_starts[idx])
        ep_end = int(self.ep_ends[idx])

        frame_rows = [int(s0 + k * self.frameskip) for k in range(self.num_steps)]
        anc_row = self._sample_anchor_row(idx, ep_start, ep_end)

        all_u8 = self.frames[frame_rows + [anc_row]]  # (T+1, 3, H, W) uint8
        win_u8 = all_u8[:-1]
        anc_u8 = all_u8[-1:]

        act_offsets = (
            torch.arange(self.num_steps)[:, None] * self.frameskip
            + torch.arange(self.frameskip)[None, :]
        )
        act_rows = (s0 + act_offsets).clamp_max(ep_end)
        actions = self.actions[act_rows]  # (T, fs, d_a)

        out = {
            "pixels": self._normalize_imgs(win_u8),
            "anchor_pixels": self._normalize_imgs(anc_u8),
            "action": actions,
            "ep_id": torch.tensor(int(self.win_ep_ids[idx]), dtype=torch.long),
        }
        if self.return_uint8:
            out["pixels_u8"] = win_u8
            out["anchor_u8"] = anc_u8
        return out
