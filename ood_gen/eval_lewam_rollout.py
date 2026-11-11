#!/usr/bin/env python3
"""Evaluate LeWAM short- (5-step) and long-horizon (15, 25-step) rollout error on AnyGoal datasets."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import anygoal  # noqa: F401 - registers AnyGoal envs/resolvers
import numpy as np
import stable_worldmodel as swm
import torch
from anygoal.evaluation._rollout_adapters import imagenet_preprocess
from anygoal.evaluation.rollout import (
    RolloutProtocol,
    evaluate_rollout,
    select_evaluation_episodes,
)
from lewam.eval.loaders import load_lewam


TASK_TO_BASE = {
    "tworoom": ("tworoom", "tworoom.h5", "lewam-tworoom", "base"),
    "tworoom_route": ("tworoom", "tworoom_route_test.h5", "lewam-tworoom", "tworoom_route"),
    "pusht": ("pusht", "pusht_expert_train.h5", "lewam-pusht", "base"),
    "avoidt": ("pusht", "avoidt_test.h5", "lewam-pusht", "avoidt"),
    "stackt": ("pusht", "stackt_test.h5", "lewam-pusht", "stackt_v2"),
    "pusht_antigoal": ("pusht", "pusht_antigoal_test.h5", "lewam-pusht", "pusht_antigoal_v3"),
    "cube": ("cube", "cube_single_expert.h5", "lewam-cube", "base"),
    "cubehop": ("cube", "cube_hop_test.h5", "lewam-cube", "cubehop"),
    "cube_hop": ("cube", "cube_hop_test.h5", "lewam-cube", "cubehop"),
    "cube_diagonal": ("cube", "cube_diagonal_test.h5", "lewam-cube", "cube_diagonal"),
}


class LeWAMRolloutAdapter:
    """Autoregressive latent rollout adapter for LeWAM matching AnyGoal's LatentARRolloutAdapter."""

    model_name = "lewam"
    error_space = "latent_mse"
    observation_keys = ("pixels",)

    def __init__(
        self,
        *,
        model,
        cfg: dict,
        device: torch.device,
        history_length: int = 3,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        self.history_length = int(history_length)
        self.image_size = int(cfg.get("img_size", 224))
        self.fs = int(cfg.get("fs", 5))
        self.action_raw_dim = int(cfg["action_raw_dim"])
        self.model_history_len = int(cfg.get("history_len", 2))
        self.action_mean = torch.tensor(
            cfg["action_mean"], dtype=torch.float32, device=device
        ).view(1, 1, 1, -1)
        self.action_std = torch.tensor(
            cfg["action_std"], dtype=torch.float32, device=device
        ).view(1, 1, 1, -1)

    def _preprocess_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.shape[-1] == 3 and pixels.shape[-3] != 3:
            pixels = pixels.movedim(-1, -3)
        return imagenet_preprocess(pixels, self.image_size)

    def rollout_errors(
        self,
        observations: dict[str, torch.Tensor],
        action_blocks: torch.Tensor,
        *,
        rollout_seed: int,
    ) -> torch.Tensor:
        del rollout_seed
        raw_pixels = observations["pixels"].to(self.device)
        pixels = self._preprocess_pixels(raw_pixels)
        B, T, C, H, W = pixels.shape
        embeddings = self.model.encode(pixels.reshape(B * T, C, H, W)).reshape(B, T, -1)

        # action_blocks has shape (B, history_length - 1 + rollout_steps, fs * action_raw_dim)
        num_act_blocks = action_blocks.shape[1]
        raw_actions = action_blocks.to(self.device, dtype=torch.float32).reshape(
            B, num_act_blocks, self.fs, self.action_raw_dim
        )
        actions_z = (raw_actions - self.action_mean) / self.action_std

        # Use the most recent `model_history_len` frames ending at `history_length - 1`
        hist_start = self.history_length - self.model_history_len
        z_hist = embeddings[:, hist_start : self.history_length].unsqueeze(1)  # (B, 1, H_m, D)
        hist_pad = torch.zeros(B, self.model_history_len, dtype=torch.bool, device=self.device)

        errors = []
        rollout_steps = T - self.history_length
        for step in range(rollout_steps):
            act_chunk = actions_z[:, self.history_length - 1 + step]  # (B, fs, action_raw_dim)
            pred = self.model.predict_states(z_hist, hist_pad, act_chunk)  # (B, 1, D)
            pred_vec = pred[:, 0]
            target = embeddings[:, self.history_length + step]
            errors.append((pred_vec - target).square().mean(dim=-1))
            if self.model_history_len > 1:
                z_hist = torch.cat([z_hist[:, :, 1:], pred.unsqueeze(1)], dim=2)
            else:
                z_hist = pred.unsqueeze(1)

        return torch.stack(errors, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", required=True, choices=sorted(TASK_TO_BASE))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-starts-per-episode", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=Path("/nfs/data5/parikh/lewam_ood/storage"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/nfs/data5/parikh/lewam_ood/results/rollout"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    base_env, dataset_filename, ckpt_name, variant_id = TASK_TO_BASE[args.environment]
    dataset_path = args.storage_root / "datasets" / dataset_filename
    ckpt_dir = args.storage_root / "checkpoints" / ckpt_name
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.environ["STABLEWM_HOME"] = str(args.storage_root)
    model, model_cfg = load_lewam(ckpt_name, which="best")
    model = model.to(device).eval()
    protocol = RolloutProtocol(
        history_length=3,
        frame_skip=5,
        horizons=(15, 25),
        num_episodes=args.num_episodes,
        batch_size=args.batch_size,
    )
    dataset = swm.data.HDF5Dataset(path=dataset_path, keys_to_cache=["action"])
    selected, eligible, rollout_steps, full_eligible = select_evaluation_episodes(
        dataset.lengths, protocol=protocol, seed=args.seed
    )
    print(
        f"[LeWAM Rollout] env={args.environment} (base={base_env}), seed={args.seed}, "
        f"eligible={len(eligible)}, full_eligible={full_eligible}, sampled={len(selected)}",
        flush=True,
    )

    adapter = LeWAMRolloutAdapter(
        model=model,
        cfg=model_cfg,
        device=device,
        history_length=protocol.history_length,
    )
    output_dir = args.output_root / args.environment / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "environment": args.environment,
        "dataset_name": dataset_path.stem,
        "dataset_path": str(dataset_path),
        "base_environment": base_env,
        "variant_identifier": variant_id,
        "is_base": variant_id == "base",
        "checkpoint": str(ckpt_dir / "lewam_best.pt"),
    }
    result = evaluate_rollout(
        dataset,
        adapter,
        protocol=protocol,
        seed=args.seed,
        metadata=metadata,
        max_starts_per_episode=args.max_starts_per_episode,
        progress_path=output_dir / "progress.json",
    )

    json_path = output_dir / "metrics.json"
    csv_path = output_dir / "metrics.csv"
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    row = {
        "model_name": result["model_name"],
        "environment": result["environment"],
        "dataset_name": result["dataset_name"],
        "base_environment": result["base_environment"],
        "variant_identifier": result["variant_identifier"],
        "is_base": result["is_base"],
        "seed": result["seed"],
        "error_space": result["error_space"],
        "num_episodes": result["protocol"]["num_episodes"],
        "num_starting_points": result["sampling"]["num_starting_points"],
        "short_horizon_error": result["short_horizon_error"],
        "long_horizon_error_h15": result["long_horizon_error"]["15"],
        "long_horizon_error_h25": result["long_horizon_error"]["25"],
        "checkpoint": result["checkpoint"],
    }
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

    print(
        f"[DONE] {args.environment} seed={args.seed}: "
        f"5-step MSE = {row['short_horizon_error']:.6f}, "
        f"15-step cum MSE = {row['long_horizon_error_h15']}, "
        f"25-step cum MSE = {row['long_horizon_error_h25']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
