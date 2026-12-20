#!/usr/bin/env python3
"""Unified Trainer for Tangent Gauge-Anchored JEPA (TG-JEPA) & Full 7-Row Experiment Matrix.

Implements all training rows from `FINAL_CONT_OOD_JEPA_PROGRAM.pdf`:
  - 0a_lewm            : Single-task direct predictor + batch SIGReg
  - 0a_slow_svreg      : Single-task gated tangent (c0=0.1) + batch Slow SVReg
  - 1_joint_lewm       : Joint direct predictor + batch SIGReg (tests Failure I)
  - 1_joint_slow_svreg : Joint gated tangent + batch Slow SVReg (tests Failure I)
  - 2_joint_tg         : Joint Gated Tangent + Safeguarded EC-SVReg (alpha in {0, 0.1}) + chord [Oracle]
  - 3_seq_finetune     : Sequential finetune (EC-SVReg + chord, M = empty; tests Failure II)
  - 4_seq_er           : Sequential + uniform Experience Replay (1-2% raw, gamma=0, no z*)
  - 5_tg_jepa_unif     : TG-JEPA (Uniform replay + z* gauge lock, gamma > 0)
  - 5_tg_jepa_surprise : TG-JEPA (Surprise-prioritized replay + z* gauge lock, gamma > 0)

Tracks:
  - B1     : pusht -> avoidt -> stackt          (zero-shot OOD: pusht_antigoal)
  - B2     : pusht -> avoidt -> pusht_antigoal  (zero-shot OOD: stackt)
  - B_cube : cube -> cube_hop                   (zero-shot OOD: cube_diagonal)
  - A      : tworoom -> pusht -> cube           (cross-domain generalist stream)
  - gate_tworoom : tworoom only                 (fast Gate 1 wall/layout R^2 check)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from modular_jepa.datasets import DEFAULT_DATASET_DIR
from modular_jepa.tg_datasets import (
    TASK_DOMAIN,
    TASK_H5_FILES,
    TRACK_SPECS,
    AnchorPixelWindowDataset,
    compute_domain_action_stats,
    get_eval_episode_ids,
)
from modular_jepa.tg_losses import compute_dynamic_share
from modular_jepa.tg_memory import GaugeAnchorReplayBuffer
from modular_jepa.tg_model import TGJEPA, load_tg_jepa, save_tg_jepa

ROW_SPECS: dict[str, dict] = {
    "0a_lewm": {
        "schedule": "single",
        "predictor_mode": "direct",
        "reg_mode": "sigreg",
        "w_smooth": 0.0,
        "use_memory": False,
        "sampling": "uniform",
        "default_gamma": 0.0,
    },
    "0a_slow_svreg": {
        "schedule": "single",
        "predictor_mode": "gated_tangent",
        "reg_mode": "slow_svreg",
        "w_smooth": 0.05,
        "use_memory": False,
        "sampling": "uniform",
        "default_gamma": 0.0,
    },
    "1_joint_lewm": {
        "schedule": "joint",
        "predictor_mode": "direct",
        "reg_mode": "sigreg",
        "w_smooth": 0.0,
        "use_memory": False,
        "sampling": "uniform",
        "default_gamma": 0.0,
    },
    "1_joint_slow_svreg": {
        "schedule": "joint",
        "predictor_mode": "gated_tangent",
        "reg_mode": "slow_svreg",
        "w_smooth": 0.05,
        "use_memory": False,
        "sampling": "uniform",
        "default_gamma": 0.0,
    },
    "2_joint_tg": {
        "schedule": "joint",
        "predictor_mode": "gated_tangent",
        "reg_mode": "ec_svreg",
        "w_smooth": 0.05,
        "use_memory": False,
        "sampling": "uniform",
        "default_gamma": 0.0,
    },
    "3_seq_finetune": {
        "schedule": "sequential",
        "predictor_mode": "gated_tangent",
        "reg_mode": "ec_svreg",
        "w_smooth": 0.05,
        "use_memory": False,
        "sampling": "uniform",
        "default_gamma": 0.0,
    },
    "4_seq_er": {
        "schedule": "sequential",
        "predictor_mode": "gated_tangent",
        "reg_mode": "ec_svreg",
        "w_smooth": 0.05,
        "use_memory": True,
        "sampling": "uniform",
        "default_gamma": 0.0,
    },
    "5_tg_jepa_unif": {
        "schedule": "sequential",
        "predictor_mode": "gated_tangent",
        "reg_mode": "ec_svreg",
        "w_smooth": 0.05,
        "use_memory": True,
        "sampling": "uniform",
        "default_gamma": 1.0,
    },
    "5_tg_jepa_surprise": {
        "schedule": "sequential",
        "predictor_mode": "gated_tangent",
        "reg_mode": "ec_svreg",
        "w_smooth": 0.05,
        "use_memory": True,
        "sampling": "surprise",
        "default_gamma": 1.0,
    },
}

# Small 400-episode Track B skill files that need leakage-free eval-episode exclusion
SMALL_SKILL_TASKS = {"avoidt", "stackt", "pusht_antigoal", "cube_hop", "cube_diagonal", "tworoom_route"}


def _cosine_lr_lambda(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / max(1, warmup_steps)
    progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _next_batch(iters: dict, loaders: dict, t_name: str) -> dict:
    try:
        return next(iters[t_name])
    except StopIteration:
        iters[t_name] = iter(loaders[t_name])
        return next(iters[t_name])


def _build_task_dataset(
    task_name: str,
    dataset_dir: Path,
    action_stats: tuple[list[float], list[float]],
    args: argparse.Namespace,
    split: str,
    max_samples: int | None = None,
    exclude_eval_eps: bool = True,
) -> AnchorPixelWindowDataset:
    h5_path = dataset_dir / TASK_H5_FILES[task_name]
    excluded: set[int] | None = None
    if exclude_eval_eps and task_name in SMALL_SKILL_TASKS:
        excluded = get_eval_episode_ids(
            h5_path,
            eval_seeds=args.exclude_eval_seeds,
            num_eval=args.exclude_eval_num,
            goal_offset_steps=25,
        )
    return AnchorPixelWindowDataset(
        dataset_path=h5_path,
        task_name=task_name,
        frameskip=args.frameskip,
        history_size=args.history_size,
        num_preds=1,
        img_size=args.img_size,
        split=split,
        train_frac=0.9,
        split_seed=args.split_seed,
        action_stats=action_stats,
        max_samples=max_samples,
        deterministic_anchor=(split != "train"),
        exclude_episode_indices=excluded,
    )


@torch.no_grad()
def _eval_validation(
    model: TGJEPA,
    val_loaders: dict[str, tuple[str, DataLoader]],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> tuple[dict[str, dict], float]:
    model.eval()
    val_metrics: dict[str, dict] = {}
    id_dyns: list[float] = []
    pooled_z: list[torch.Tensor] = []
    pooled_anc: list[torch.Tensor] = []

    for split_name, (t_name, ld) in val_loaders.items():
        dyn_sum, reg_sum, sm_sum, eta_sum, n = 0.0, 0.0, 0.0, 0.0, 0
        for batch in ld:
            pix = batch["pixels"].to(device, non_blocking=True)
            anc = batch["anchor_pixels"].to(device, non_blocking=True)
            act = batch["action"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                z = model.encode_pixels(pix)
                z_anc = model.encode_pixels(anc)
                act_emb = model.encode_actions(act, task_name=t_name)
                dyn_loss, _ = model.compute_dynamics_loss(z, act_emb)
                reg_loss, sm_loss, _ = model.compute_regularization(z, z_anc)
            dyn_sum += float(dyn_loss.detach().cpu())
            reg_sum += float(reg_loss.detach().cpu())
            sm_sum += float(sm_loss.detach().cpu())
            eta_sum += compute_dynamic_share(z, z_anc)
            if len(pooled_z) < 16:
                pooled_z.append(z.detach().float().cpu())
                pooled_anc.append(z_anc.detach().float().cpu())
            n += 1
        avg_dyn = dyn_sum / max(1, n)
        avg_reg = reg_sum / max(1, n)
        avg_sm = sm_sum / max(1, n)
        avg_eta = eta_sum / max(1, n)
        avg_tot = avg_dyn + model.w_reg * avg_reg + model.w_smooth * avg_sm
        val_metrics[split_name] = {
            "dyn_loss": avg_dyn,
            "reg_loss": avg_reg,
            "smooth_loss": avg_sm,
            "total_loss": avg_tot,
            "eta_dyn": avg_eta,
        }
        if split_name.endswith("_val"):
            id_dyns.append(avg_tot)

    if len(pooled_z) >= 2:
        val_metrics["_pooled_eta_dyn"] = compute_dynamic_share(
            torch.cat(pooled_z, dim=0), torch.cat(pooled_anc, dim=0)
        )

    model.train()
    mean_id = float(np.mean(id_dyns)) if id_dyns else float("inf")
    return val_metrics, mean_id


def _select_amp(device: torch.device, amp_flag: bool) -> tuple[bool, torch.dtype]:
    if not (amp_flag and device.type == "cuda"):
        return False, torch.float32
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _train_phase(
    model: TGJEPA,
    *,
    phase_tasks: list[str],
    train_loaders: dict[str, DataLoader],
    val_loaders: dict[str, tuple[str, DataLoader]],
    args: argparse.Namespace,
    row_spec: dict,
    device: torch.device,
    output_dir: Path,
    config: dict,
    epochs: int,
    steps_per_ep: int,
    buffer: GaugeAnchorReplayBuffer | None,
    gamma: float,
    past_tasks: list[str],
) -> TGJEPA:
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = min(total_steps // 2, args.warmup_epochs * steps_per_ep)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: _cosine_lr_lambda(s, total_steps, warmup_steps)
    )
    amp_enabled, amp_dtype = _select_amp(device, args.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))
    best_id_dyn = float("inf")
    metrics_path = output_dir / "metrics_history.jsonl"
    iters = {t: iter(ld) for t, ld in train_loaders.items()}
    is_joint = row_spec["schedule"] == "joint"
    sampling_mode = row_spec["sampling"]
    joint_reg_scope = (
        ("per_task" if model.reg_mode == "ec_svreg" else "pooled")
        if args.joint_reg_scope == "auto"
        else args.joint_reg_scope
    )

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        totals: dict[str, float] = {}

        for _ in range(steps_per_ep):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                if is_joint:
                    dyn_list, z_list, z_anc_list = [], [], []
                    for t_name in phase_tasks:
                        batch = _next_batch(iters, train_loaders, t_name)
                        pix = batch["pixels"].to(device, non_blocking=True)
                        anc = batch["anchor_pixels"].to(device, non_blocking=True)
                        act = batch["action"].to(device, non_blocking=True)
                        z = model.encode_pixels(pix)
                        z_anc = model.encode_pixels(anc)
                        act_emb = model.encode_actions(act, task_name=t_name)
                        dyn_l, _ = model.compute_dynamics_loss(z, act_emb)
                        dyn_list.append(dyn_l)
                        z_list.append(z)
                        z_anc_list.append(z_anc)

                    dyn_loss = torch.stack(dyn_list).mean()
                    z_all = torch.cat(z_list, dim=0)
                    z_anc_all = torch.cat(z_anc_list, dim=0)
                    task_etas = {
                        t_name: compute_dynamic_share(z_t, z_anc_t)
                        for t_name, z_t, z_anc_t in zip(phase_tasks, z_list, z_anc_list)
                    }
                    if joint_reg_scope == "per_task":
                        reg_parts, sm_parts, ec_parts, glob_parts = [], [], [], []
                        for z_t, z_anc_t in zip(z_list, z_anc_list):
                            r_t, s_t, d_t = model.compute_regularization(z_t, z_anc_t)
                            reg_parts.append(r_t)
                            sm_parts.append(s_t)
                            if "svreg_ec" in d_t:
                                ec_parts.append(d_t["svreg_ec"])
                                glob_parts.append(d_t["svreg_global"])
                        reg_loss = torch.stack(reg_parts).mean()
                        smooth_loss = torch.stack(sm_parts).mean()
                        reg_diag: dict[str, torch.Tensor | float] = {
                            "eta_dyn": compute_dynamic_share(z_all, z_anc_all),
                        }
                        if ec_parts:
                            reg_diag["svreg_ec"] = torch.stack(ec_parts).mean()
                            reg_diag["svreg_global"] = torch.stack(glob_parts).mean()
                    else:
                        reg_loss, smooth_loss, reg_diag = model.compute_regularization(z_all, z_anc_all)
                    reg_diag["min_task_eta_dyn"] = min(task_etas.values())
                    for t_name, t_eta in task_etas.items():
                        reg_diag[f"eta_{t_name}"] = t_eta
                    replay_dyn = z_all.new_zeros(())
                    gauge_loss = z_all.new_zeros(())
                    total_loss = dyn_loss + model.w_reg * reg_loss + model.w_smooth * smooth_loss
                else:
                    # Single-task or sequential phase on phase_tasks[0]
                    t_cur = phase_tasks[0]
                    batch = _next_batch(iters, train_loaders, t_cur)
                    pix = batch["pixels"].to(device, non_blocking=True)
                    anc = batch["anchor_pixels"].to(device, non_blocking=True)
                    act = batch["action"].to(device, non_blocking=True)

                    z_cur = model.encode_pixels(pix)
                    z_anc_cur = model.encode_pixels(anc)
                    act_emb_cur = model.encode_actions(act, task_name=t_cur)
                    dyn_loss, _ = model.compute_dynamics_loss(z_cur, act_emb_cur)

                    z_pool = [z_cur]
                    z_anc_pool = [z_anc_cur]
                    replay_dyn = z_cur.new_zeros(())
                    gauge_loss = z_cur.new_zeros(())

                    # Continual replay from buffer M (Rows 4 & 5) when past tasks exist
                    if buffer is not None and len(buffer) > 0 and past_tasks:
                        rep_groups = buffer.sample(
                            args.replay_batch, device=device, sampling_mode=sampling_mode
                        )
                        if rep_groups:
                            rd_list, g_list = [], []
                            for grp in rep_groups:
                                z_r = model.encode_pixels(grp["pixels"])
                                z_anc_r = model.encode_pixels(grp["anchor_pixels"])
                                a_r = model.encode_actions(grp["action"])
                                rd, per_err = model.compute_dynamics_loss(z_r, a_r)
                                rd_list.append(rd)
                                z_pool.append(z_r)
                                z_anc_pool.append(z_anc_r)
                                if sampling_mode == "surprise":
                                    buffer.update_surprises(grp["indices"], per_err)
                                if gamma > 0.0 and grp["is_anchor"].any():
                                    mask = grp["is_anchor"]
                                    g_win = F.mse_loss(z_r[mask].float(), grp["z_star"][mask].float())
                                    g_anc = F.mse_loss(
                                        z_anc_r[mask].float(), grp["z_anc_star"][mask].float()
                                    )
                                    g_list.append(0.5 * (g_win + g_anc))
                            if rd_list:
                                replay_dyn = torch.stack(rd_list).mean()
                            if g_list:
                                gauge_loss = torch.stack(g_list).mean()

                        # If anchor_budget is decoupled and small, guarantee anchor gradient every step
                        if (
                            gamma > 0.0
                            and args.anchor_budget is not None
                            and float(gauge_loss.detach().item()) == 0.0
                        ):
                            anc_groups = buffer.sample(
                                min(args.replay_batch, args.anchor_budget),
                                device=device,
                                sampling_mode="uniform",
                                anchors_only=True,
                            )
                            if anc_groups:
                                g_extra = []
                                for grp in anc_groups:
                                    z_a = model.encode_pixels(grp["pixels"])
                                    g_extra.append(F.mse_loss(z_a.float(), grp["z_star"].float()))
                                gauge_loss = torch.stack(g_extra).mean()

                    z_all = torch.cat(z_pool, dim=0)
                    z_anc_all = torch.cat(z_anc_pool, dim=0)
                    if model.reg_mode == "ec_svreg" and len(z_pool) > 1:
                        reg_parts, sm_parts, ec_parts, glob_parts = [], [], [], []
                        for idx_p, (z_p, z_anc_p) in enumerate(zip(z_pool, z_anc_pool)):
                            if idx_p > 0 and z_p.shape[0] < 4:
                                continue
                            r_p, s_p, d_p = model.compute_regularization(z_p, z_anc_p)
                            reg_parts.append(r_p)
                            sm_parts.append(s_p)
                            if "svreg_ec" in d_p:
                                ec_parts.append(d_p["svreg_ec"])
                                glob_parts.append(d_p["svreg_global"])
                        reg_loss = torch.stack(reg_parts).mean()
                        smooth_loss = torch.stack(sm_parts).mean()
                        reg_diag = {
                            "eta_dyn": compute_dynamic_share(z_all, z_anc_all),
                            "cur_eta_dyn": compute_dynamic_share(z_cur, z_anc_cur),
                        }
                        if ec_parts:
                            reg_diag["svreg_ec"] = torch.stack(ec_parts).mean()
                            reg_diag["svreg_global"] = torch.stack(glob_parts).mean()
                    else:
                        reg_loss, smooth_loss, reg_diag = model.compute_regularization(z_all, z_anc_all)
                    total_loss = (
                        dyn_loss
                        + model.w_reg * reg_loss
                        + model.w_smooth * smooth_loss
                        + args.w_replay * replay_dyn
                        + gamma * gauge_loss
                    )

            if scaler.is_enabled():
                scaler.scale(total_loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            scheduler.step()

            step_log = {
                "loss": total_loss,
                "dyn_loss": dyn_loss,
                "reg_loss": reg_loss,
                "smooth_loss": smooth_loss,
                "replay_dyn": replay_dyn,
                "gauge_loss": gauge_loss,
                "eta_dyn": reg_diag["eta_dyn"],
            }
            if "svreg_ec" in reg_diag:
                step_log["svreg_ec"] = reg_diag["svreg_ec"]
                step_log["svreg_global"] = reg_diag["svreg_global"]
            for diag_k, diag_v in reg_diag.items():
                if diag_k in ("min_task_eta_dyn", "cur_eta_dyn") or diag_k.startswith("eta_"):
                    step_log[diag_k] = diag_v
            if model.tangent_gate is not None:
                step_log["gate_abs"] = model.tangent_gate.detach().abs().mean()
            for k, v in step_log.items():
                totals[k] = totals.get(k, 0.0) + float(v.detach().cpu() if torch.is_tensor(v) else v)

        train_avg = {k: v / max(1, steps_per_ep) for k, v in totals.items()}
        val_metrics, mean_id = _eval_validation(model, val_loaders, device, amp_enabled, amp_dtype)

        rec = {
            "epoch": epoch,
            "elapsed_sec": time.perf_counter() - t0,
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_avg,
            "val": val_metrics,
            "mean_id_dyn_loss": mean_id,
            "row": args.row,
            "tasks": phase_tasks,
            "buffer_size": len(buffer) if buffer is not None else 0,
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

        save_tg_jepa(model, config, output_dir / "jepa_latest.pt")
        if mean_id < best_id_dyn:
            best_id_dyn = mean_id
            save_tg_jepa(model, config, output_dir / "jepa_best.pt")

        min_eta_str = (
            f" min_eta={train_avg['min_task_eta_dyn']:.3f}"
            if "min_task_eta_dyn" in train_avg
            else ""
        )
        print(
            f"[Epoch {epoch:03d}/{epochs:03d}] row={args.row} tasks={phase_tasks} "
            f"dyn={train_avg['dyn_loss']:.5f} reg={train_avg['reg_loss']:.4f} "
            f"sm={train_avg['smooth_loss']:.4f} rep={train_avg['replay_dyn']:.5f} "
            f"gauge={train_avg['gauge_loss']:.5f} eta={train_avg['eta_dyn']:.3f}{min_eta_str} "
            f"val_dyn={mean_id:.5f} ({rec['elapsed_sec']:.1f}s)",
            flush=True,
        )

    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", choices=sorted(ROW_SPECS), required=True)
    parser.add_argument("--track", choices=sorted(TRACK_SPECS), default="B1")
    parser.add_argument("--stream", nargs="+", choices=sorted(TASK_H5_FILES), default=None)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)

    # Optimization & schedule
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument(
        "--small-task-epochs",
        type=int,
        default=None,
        help="Optional shorter epoch count for 400-episode Track B skill phases (defaults to --epochs).",
    )
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    # Architecture & TG-JEPA hyperparameters
    parser.add_argument("--frameskip", type=int, default=5)
    parser.add_argument("--history-size", type=int, default=3)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--crop-size", type=int, default=202)
    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--proj-hidden", type=int, default=512)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--dim-head", type=int, default=64)
    parser.add_argument("--mlp-dim", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--c0", type=float, default=0.1, help="LayerScale tangent gate init")
    parser.add_argument("--alpha", type=float, default=0.1, help="EC-SVReg global floor weight")
    parser.add_argument("--w-reg", type=float, default=0.05, help="lambda weight on R_alpha / SIGReg / SVReg")
    parser.add_argument("--w-smooth", type=float, default=None, help="beta weight on chord / slow smoothness")
    parser.add_argument("--gamma", type=float, default=None, help="Gauge-locking weight on ||f(o_M) - z_M*||^2")
    parser.add_argument("--w-replay", type=float, default=1.0, help="Weight on dynamics replay MSE")
    parser.add_argument("--num-proj", type=int, default=1024)
    parser.add_argument(
        "--joint-reg-scope",
        choices=["auto", "per_task", "pooled"],
        default="auto",
        help="Regularizer scope for joint runs: 'auto' uses per_task for ec_svreg (prevents single-task collapse) and pooled for sigreg/slow_svreg (tests Failure I).",
    )

    # Replay / Gauge memory (Rows 4 & 5 + buffer ablation)
    parser.add_argument("--replay-capacity", type=int, default=2048, help="|M| total windows (~1-2%% episodes)")
    parser.add_argument("--replay-batch", type=int, default=24)
    parser.add_argument(
        "--anchor-budget",
        type=int,
        default=None,
        help="Optional decoupled z* anchor count (e.g. 256) for buffer ablation.",
    )
    parser.add_argument("--surprise-temp", type=float, default=1.0)

    # Splits, evaluation, hardware
    parser.add_argument("--exclude-eval-seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--exclude-eval-num", type=int, default=150)
    parser.add_argument("--eval-max-samples", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=3072)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true", default=torch.cuda.is_available())
    parser.add_argument("--no-amp", action="store_false", dest="amp")
    parser.add_argument("--init-ckpt", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    row_spec = ROW_SPECS[args.row]
    stream = list(dict.fromkeys(args.stream or TRACK_SPECS[args.track]["stream"]))
    if row_spec["schedule"] == "single":
        stream = [stream[0]]

    w_smooth = float(row_spec["w_smooth"]) if args.w_smooth is None else float(args.w_smooth)
    gamma = float(row_spec["default_gamma"]) if args.gamma is None else float(args.gamma)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Unified domain action stats so all Push-T skills share Push-T stats & Cube skills share Cube stats
    domains = sorted({TASK_DOMAIN[t] for t in stream})
    domain_action_stats: dict[str, tuple[list[float], list[float]]] = {
        dom: compute_domain_action_stats(dom, args.dataset_dir) for dom in domains
    }
    task_action_dims: dict[str, int] = {
        t: len(domain_action_stats[TASK_DOMAIN[t]][0]) for t in stream
    }
    action_dims = sorted(set(task_action_dims.values()))
    task_action_stats_cfg = {
        dom: {"mean": stats[0], "std": stats[1]} for dom, stats in domain_action_stats.items()
    }
    # Also map each individual task name to its domain stats for eval_tg_diagnostics convenience
    for t in stream:
        dom = TASK_DOMAIN[t]
        task_action_stats_cfg[t] = {
            "mean": domain_action_stats[dom][0],
            "std": domain_action_stats[dom][1],
        }

    base_config = {
        "model_type": "tg_jepa",
        "variant": f"tg_jepa_{args.row}",
        "row": args.row,
        "track": args.track,
        "stream": stream,
        "action_dims": action_dims,
        "task_action_dims": task_action_dims,
        "task_to_action_dim": task_action_dims,
        "task_action_stats": task_action_stats_cfg,
        "domain_action_stats": {
            dom: {"mean": stats[0], "std": stats[1]} for dom, stats in domain_action_stats.items()
        },
        "active_task": stream[0],
        "frameskip": args.frameskip,
        "history_size": args.history_size,
        "img_size": args.img_size,
        "crop_size": args.crop_size,
        "embed_dim": args.embed_dim,
        "proj_hidden": args.proj_hidden,
        "depth": args.depth,
        "heads": args.heads,
        "dim_head": args.dim_head,
        "mlp_dim": args.mlp_dim,
        "dropout": args.dropout,
        "predictor_mode": row_spec["predictor_mode"],
        "c0": args.c0,
        "reg_mode": row_spec["reg_mode"],
        "joint_reg_scope": (
            ("per_task" if row_spec["reg_mode"] == "ec_svreg" else "pooled")
            if args.joint_reg_scope == "auto"
            else args.joint_reg_scope
        ),
        "alpha": args.alpha,
        "w_reg": args.w_reg,
        "w_smooth": w_smooth,
        "gamma": gamma,
        "w_replay": args.w_replay,
        "replay_capacity": args.replay_capacity if row_spec["use_memory"] else 0,
        "anchor_budget": args.anchor_budget,
        "sampling": row_spec["sampling"],
        "num_proj": args.num_proj,
        "seed": args.seed,
    }
    (args.output_dir / "run_meta.json").write_text(json.dumps(base_config, indent=2) + "\n")

    if args.init_ckpt is not None:
        model, _ = load_tg_jepa(args.init_ckpt, device=device, task_name=stream[0])
        model.train()
    else:
        model = TGJEPA(
            action_dims=action_dims,
            task_to_action_dim=task_action_dims,
            frameskip=args.frameskip,
            history_size=args.history_size,
            embed_dim=args.embed_dim,
            proj_hidden=args.proj_hidden,
            depth=args.depth,
            heads=args.heads,
            dim_head=args.dim_head,
            mlp_dim=args.mlp_dim,
            dropout=args.dropout,
            crop_size=args.crop_size,
            predictor_mode=row_spec["predictor_mode"],
            c0=args.c0,
            reg_mode=row_spec["reg_mode"],
            alpha=args.alpha,
            w_reg=args.w_reg,
            w_smooth=w_smooth,
            num_proj=args.num_proj,
            active_task=stream[0],
        ).to(device)

    print(
        f"[TG-JEPA] row={args.row} track={args.track} stream={stream} "
        f"pred={row_spec['predictor_mode']} reg={row_spec['reg_mode']} "
        f"reg_scope={base_config['joint_reg_scope']} alpha={args.alpha} "
        f"w_reg={args.w_reg} w_smooth={w_smooth} gamma={gamma} mem={row_spec['use_memory']} "
        f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M",
        flush=True,
    )

    if row_spec["schedule"] in ("joint", "single"):
        train_loaders: dict[str, DataLoader] = {}
        val_loaders: dict[str, tuple[str, DataLoader]] = {}
        per_bs = max(2, args.batch_size // len(stream))
        nw = max(0, args.num_workers // len(stream)) if args.num_workers > 0 else 0

        for t in stream:
            stats = domain_action_stats[TASK_DOMAIN[t]]
            tr_ds = _build_task_dataset(t, args.dataset_dir, stats, args, split="train")
            va_ds = _build_task_dataset(
                t, args.dataset_dir, stats, args, split="val", max_samples=args.eval_max_samples
            )
            print(f"  [Data] {t}: train_windows={len(tr_ds)} val_windows={len(va_ds)}", flush=True)
            train_loaders[t] = DataLoader(
                tr_ds,
                batch_size=min(per_bs, max(2, len(tr_ds))),
                shuffle=True,
                drop_last=(len(tr_ds) >= per_bs),
                num_workers=max(2, nw) if args.num_workers > 0 else 0,
                pin_memory=(device.type == "cuda"),
                persistent_workers=(args.num_workers > 0),
                prefetch_factor=2 if args.num_workers > 0 else None,
            )
            val_loaders[f"{t}_val"] = (
                t,
                DataLoader(va_ds, batch_size=min(32, max(1, len(va_ds))), shuffle=False, num_workers=0),
            )

        phase_dir = args.output_dir / ("phase_joint" if row_spec["schedule"] == "joint" else f"phase_00_{stream[0]}")
        _train_phase(
            model,
            phase_tasks=stream,
            train_loaders=train_loaders,
            val_loaders=val_loaders,
            args=args,
            row_spec=row_spec,
            device=device,
            output_dir=phase_dir,
            config=base_config,
            epochs=args.epochs,
            steps_per_ep=args.steps_per_epoch,
            buffer=None,
            gamma=0.0,
            past_tasks=[],
        )
        best = phase_dir / "jepa_best.pt"
        if best.is_file():
            (args.output_dir / "jepa_best.pt").write_bytes(best.read_bytes())
        (args.output_dir / "jepa_config.json").write_text(json.dumps(base_config, indent=2) + "\n")
        print(f"[DONE] {args.row} -> {args.output_dir / 'jepa_best.pt'}", flush=True)
        return

    # Sequential continual learning stream (Rows 3, 4, 5)
    buffer = (
        GaugeAnchorReplayBuffer(
            capacity=args.replay_capacity,
            img_size=args.img_size,
            surprise_temp=args.surprise_temp,
            anchor_budget=args.anchor_budget,
            seed=args.seed,
        )
        if row_spec["use_memory"]
        else None
    )
    past_tasks: list[str] = []
    use_bf16 = bool(args.amp and device.type == "cuda")

    for phase_idx, t_cur in enumerate(stream):
        phase_dir = args.output_dir / f"phase_{phase_idx:02d}_{t_cur}"
        print(f"\n=== Phase {phase_idx}: {t_cur} (past={past_tasks}) row={args.row} ===", flush=True)
        stats_cur = domain_action_stats[TASK_DOMAIN[t_cur]]
        tr_ds = _build_task_dataset(t_cur, args.dataset_dir, stats_cur, args, split="train")
        tr_ld = DataLoader(
            tr_ds,
            batch_size=min(args.batch_size, max(2, len(tr_ds))),
            shuffle=True,
            drop_last=(len(tr_ds) >= args.batch_size),
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )

        val_loaders = {}
        for t_seen in past_tasks + [t_cur]:
            va_ds = _build_task_dataset(
                t_seen,
                args.dataset_dir,
                domain_action_stats[TASK_DOMAIN[t_seen]],
                args,
                split="val",
                max_samples=args.eval_max_samples,
            )
            val_loaders[f"{t_seen}_val"] = (
                t_seen,
                DataLoader(va_ds, batch_size=min(32, max(1, len(va_ds))), shuffle=False, num_workers=0),
            )

        phase_cfg = dict(base_config)
        phase_cfg.update(
            {
                "active_task": t_cur,
                "phase": phase_idx,
                "phase_task": t_cur,
                "past_tasks": list(past_tasks),
            }
        )
        phase_epochs = (
            args.small_task_epochs
            if (args.small_task_epochs is not None and t_cur in SMALL_SKILL_TASKS)
            else args.epochs
        )
        model.set_task(t_cur)
        _train_phase(
            model,
            phase_tasks=[t_cur],
            train_loaders={t_cur: tr_ld},
            val_loaders=val_loaders,
            args=args,
            row_spec=row_spec,
            device=device,
            output_dir=phase_dir,
            config=phase_cfg,
            epochs=phase_epochs,
            steps_per_ep=args.steps_per_epoch,
            buffer=buffer,
            gamma=gamma,
            past_tasks=list(past_tasks),
        )

        # Reload phase best weights before caching frozen z* into M
        best_phase_ckpt = phase_dir / "jepa_best.pt"
        if best_phase_ckpt.is_file():
            ckpt_data = torch.load(best_phase_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(ckpt_data["model"], strict=True)

        if buffer is not None:
            per_phase_win = max(64, args.replay_capacity // max(1, len(stream)))
            n_added = buffer.populate_from_dataset(
                tr_ds,
                model,
                task_name=t_cur,
                max_windows=per_phase_win,
                device=device,
                batch_size=32,
                use_bf16=use_bf16,
            )
            print(f"  [Memory M] Added {n_added} windows for {t_cur} -> {buffer.summary()}", flush=True)

        marker = {
            "phase": phase_idx,
            "task": t_cur,
            "past_tasks": list(past_tasks),
            "buffer": buffer.summary() if buffer is not None else None,
        }
        (phase_dir / "phase_marker.json").write_text(json.dumps(marker, indent=2) + "\n")
        past_tasks.append(t_cur)

    last_best = args.output_dir / f"phase_{len(stream) - 1:02d}_{stream[-1]}" / "jepa_best.pt"
    if last_best.is_file():
        (args.output_dir / "jepa_best.pt").write_bytes(last_best.read_bytes())
    (args.output_dir / "jepa_config.json").write_text(json.dumps(base_config, indent=2) + "\n")
    print(f"[DONE] {args.row} stream={stream} -> {args.output_dir / 'jepa_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
