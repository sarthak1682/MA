#!/usr/bin/env python3
"""All Four Diagnostics from FINAL_CONT_OOD_JEPA_PROGRAM.pdf for TG-JEPA & Baselines.

Computes:
  1. Dynamic Share `eta_dyn` (Failure I detector — per task & pooled across tasks).
  2. Content & Geometry:
     - Linear ridge probe R^2 on:
       * Push-T / Avoid-T: agent pos, moving block pose, and RESTING-block pose
       * TwoRoom: agent pos and static-within-episode scene layout (`pos_target`)
       * Cube: EE pos and resting cube pos
     - Trajectory Jaggedness J (normalized 2nd-order acceleration & chord step ratio)
     - Cost-to-Goal Monotonicity rho (Spearman correlation of ||z_t - z_g|| vs steps-to-goal)
  3. Gauge Drift D_gauge (Failure II detector — raw vs orthogonal Procrustes min_{Q in O(d)}
     ||Z_j^(k) Q - Z_j^(j)||_F^2 across sequential phase checkpoints).
  4. Counterfactual Action-Contrast R^2 on Delta z_hat(s, a', a) = z_hat(s, a') - z_hat(s, a)
     (using the real `swm/PushT-v1` simulator + `pusht_actions.json`, stratified by free-space
     >80px vs contact <50px) + factual 1-step & 5-step ID/OOD rollout MSE (with optional CWM
     1-step residual reuse comparison for Row 0b).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from modular_jepa.datasets import DEFAULT_DATASET_DIR, IMAGENET_MEAN, IMAGENET_STD, normalize_tensor
from modular_jepa.pixel_models import load_modular_jepa
from modular_jepa.tg_datasets import (
    TASK_DOMAIN,
    TASK_H5_FILES,
    AnchorPixelWindowDataset,
    compute_domain_action_stats,
)
from modular_jepa.tg_losses import compute_dynamic_share

DEFAULT_ACTIONS_JSON = Path(
    "/nfs/data5/parikh/lewam_ood/AnyGoal/anygoal/resources/counterfactual/pusht_actions.json"
)


def _ridge_r2(X: np.ndarray, Y: np.ndarray, lam: float = 1e-2, train_frac: float = 0.7) -> float | None:
    """Closed-form ridge regression R^2 evaluated on held-out split."""
    n = X.shape[0]
    if n < 20:
        return None
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    n_tr = max(10, int(round(train_frac * n)))
    if n - n_tr < 5:
        return None
    X_tr, Y_tr = X[perm[:n_tr]], Y[perm[:n_tr]]
    X_te, Y_te = X[perm[n_tr:]], Y[perm[n_tr:]]

    x_mean = X_tr.mean(axis=0, keepdims=True)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - x_mean
    Yc_tr = Y_tr - y_mean
    Xc_te = X_te - x_mean
    Yc_te = Y_te - y_mean

    # Skip degenerate constant targets
    ss_tot = float(np.sum((Yc_te - Yc_te.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot < 1e-8:
        return None

    d = Xc_tr.shape[1]
    A = Xc_tr.T @ Xc_tr + lam * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(A, Xc_tr.T @ Yc_tr)
    pred = Xc_te @ W
    ss_res = float(np.sum((Yc_te - pred) ** 2))
    return float(1.0 - ss_res / ss_tot)


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Dependency-free Spearman rank correlation."""
    if a.size < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float((ra @ rb) / den) if den > 1e-12 else float("nan")


def _load_model_any(
    ckpt_path: Path,
    base_family: str,
    storage_root: Path,
    device: torch.device,
) -> tuple[object, dict, tuple[list[float], list[float]]]:
    """Load either a TG-JEPA / FactoredPixelJEPA checkpoint or baseline LeWM checkpoint."""
    if str(ckpt_path).startswith("lewm:"):
        from omegaconf import OmegaConf
        from anygoal.resources import resource_path
        from anygoal.runners.plan.planning_lewm import load_lewm_cost_model

        lewm_name = str(ckpt_path).split(":", 1)[1]
        yaml_fam = lewm_name.replace("lewm-", "")
        lewm_yaml = OmegaConf.load(resource_path("plan", "lewm", f"{yaml_fam}.yaml"))
        lewm_yaml.model.checkpoint = str(storage_root / "checkpoints" / lewm_name / "weights.pt")
        model = load_lewm_cost_model(lewm_yaml, "").to(device).eval()
        stats = compute_domain_action_stats(yaml_fam, storage_root / "datasets")
        return model, {"model_type": "lewm", "frameskip": 5, "history_size": 3}, stats

    model, cfg = load_modular_jepa(ckpt_path, device=device, task_name=base_family)
    dom = TASK_DOMAIN[base_family]
    t_stats = cfg.get("task_action_stats", {}).get(base_family) or cfg.get("domain_action_stats", {}).get(dom)
    if t_stats is not None:
        stats = (list(t_stats["mean"]), list(t_stats["std"]))
    else:
        stats = compute_domain_action_stats(dom, storage_root / "datasets")
    return model.eval(), cfg, stats


@torch.no_grad()
def _encode_pixels(model, pixels: torch.Tensor) -> torch.Tensor:
    """Encode (B, T, 3, H, W) -> (B, T, D) across both TGJEPA/FactoredPixelJEPA and LeWM."""
    if hasattr(model, "encode_pixels"):
        return model.encode_pixels(pixels).float()
    out = model.encode({"pixels": pixels})
    return out["emb"].float()


@torch.no_grad()
def _rollout_model(
    model,
    z_hist: torch.Tensor,
    all_act_flat: torch.Tensor,
    num_past: int,
    n_steps: int,
    hs: int,
    task_name: str,
    cwm_residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rollout any world model for `n_steps`, optionally with CWM 1-step residual reuse."""
    if hasattr(model, "rollout_with_pos"):
        try:
            pred, _ = model.rollout_with_pos(
                z_hist,
                None,
                all_act_flat,
                num_past=num_past,
                n_dyn_steps=n_steps,
                hs=hs,
                task_name=task_name,
                residual_offset=cwm_residual,
            )
            return pred.float()
        except TypeError:
            pred, _ = model.rollout_with_pos(
                z_hist, None, all_act_flat, num_past=num_past, n_dyn_steps=n_steps, hs=hs, task_name=task_name
            )
            if cwm_residual is not None:
                pred = pred + cwm_residual.unsqueeze(1)
            return pred.float()

    # Baseline LeWM ARPredictor
    all_act_emb = model.action_encoder(all_act_flat)
    cur = z_hist
    preds = []
    for step in range(n_steps):
        act_seq = all_act_emb[:, : num_past + step + 1]
        z_t = cur[:, -hs:]
        a_t = act_seq[:, -hs:]
        next_z = model.predict(z_t, a_t)[:, -1:]
        if cwm_residual is not None:
            next_z = next_z + cwm_residual.unsqueeze(1)
        preds.append(next_z[:, 0])
        if step + 1 < n_steps:
            cur = torch.cat([cur, next_z], dim=1)
    return torch.stack(preds, dim=1).float()


@torch.no_grad()
def _compute_cwm_1step_residual(
    model,
    z_hist: torch.Tensor,
    past_act_flat: torch.Tensor,
    task_name: str,
) -> torch.Tensor:
    """Compute r_{t-1} = z_t - z_hat_t(z_{t-h:t-1}, a_{t-h:t-1}) from observed history."""
    z_prev = z_hist[:, :-1]
    if hasattr(model, "encode_actions"):
        a_prev = model.encode_actions(past_act_flat, task_name=task_name)
    else:
        a_prev = model.action_encoder(past_act_flat)
    z_hat_cur = model.predict(z_prev, a_prev)[:, -1]
    return (z_hist[:, -1] - z_hat_cur).float()


@torch.no_grad()
def eval_content_geometry_and_rollout(
    model,
    task_name: str,
    dataset_dir: Path,
    act_stats: tuple[list[float], list[float]],
    max_samples: int,
    device: torch.device,
    include_cwm_residual: bool = True,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate Diagnostics 1 (eta_dyn), 2 (probes, J, rho), and 4b (1-step & 5-step MSE)."""
    h5_path = dataset_dir / TASK_H5_FILES[task_name]
    dom = TASK_DOMAIN[task_name]
    hs = int(getattr(model, "history_size", 3))
    fs = int(getattr(model, "frameskip", 5))
    split = "val" if task_name in ("pusht", "tworoom", "cube") else "all"

    # Choose longest feasible horizon <= 5 with enough windows for reliable probes
    ds = None
    n_pred = 0
    fallback_ds = None
    fallback_n = 0
    min_req = min(64, max(16, max_samples // 2))
    for np_try in range(5, 0, -1):
        cand = AnchorPixelWindowDataset(
            h5_path,
            task_name=task_name,
            frameskip=fs,
            history_size=hs,
            num_preds=np_try,
            split=split,
            action_stats=act_stats,
            max_samples=max_samples,
            deterministic_anchor=True,
        )
        if len(cand) >= min_req:
            ds = cand
            n_pred = np_try
            break
        if len(cand) > 0 and fallback_ds is None:
            fallback_ds = cand
            fallback_n = np_try
    if ds is None:
        ds, n_pred = fallback_ds, fallback_n
    if ds is None:
        return {"error": "no valid windows"}, np.empty((0, 1)), np.empty((0, 1))

    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    z_all_list, z_anc_list = [], []
    step_se_sum = np.zeros(n_pred, dtype=np.float64)
    cwm_step_se_sum = np.zeros(n_pred, dtype=np.float64)
    n_rollout_total = 0
    n_cwm_total = 0
    jagged_ratios, chord_ratios, cost_rhos = [], [], []

    for batch in loader:
        pix = batch["pixels"].to(device)  # (B, hs+n_pred, 3, H, W)
        anc = batch["anchor_pixels"].to(device)
        act = batch["action"].to(device)
        bs = pix.shape[0]

        z_seq = _encode_pixels(model, pix)  # (B, T, D)
        z_anc = _encode_pixels(model, anc)  # (B, 1, D)
        z_all_list.append(z_seq[:, hs - 1].cpu().numpy())
        z_anc_list.append(z_anc[:, 0].cpu().numpy())

        # Geometry: jaggedness J = E||z_{t+1} - 2 z_t + z_{t-1}||^2 / E||z_{t+1} - z_t||^2
        dz = z_seq[:, 1:] - z_seq[:, :-1]
        if z_seq.shape[1] >= 3:
            d2z = dz[:, 1:] - dz[:, :-1]
            j_val = float(d2z.square().sum(-1).mean() / (dz.square().sum(-1).mean() + 1e-8))
            jagged_ratios.append(j_val)
        z_tilde = (z_seq - z_anc) / np.sqrt(2.0)
        chord_ratios.append(
            float(dz.square().sum(-1).mean() / (z_tilde.square().sum(-1).mean() + 1e-8))
        )

        # Cost-to-goal monotonicity rho: Spearman corr between ||z_t - z_T|| and remaining steps (T - t)
        if z_seq.shape[1] >= 4:
            z_goal = z_seq[:, -1:]  # (B, 1, D)
            dists = torch.linalg.norm(z_seq[:, :-1] - z_goal, dim=-1).cpu().numpy()  # (B, T-1)
            rem_steps = np.arange(z_seq.shape[1] - 1, 0, -1, dtype=np.float64)
            for row_d in dists:
                r = _spearman_corr(row_d, rem_steps)
                if np.isfinite(r):
                    cost_rhos.append(r)

        # Rollout MSE (standard & CWM 1-step residual reuse)
        z_hist = z_seq[:, :hs]
        past_a = act[:, : hs - 1].reshape(bs, hs - 1, -1)
        fut_a = act[:, hs - 1 : hs + n_pred - 1].reshape(bs, n_pred, -1)
        all_a = torch.cat([past_a, fut_a], dim=1)
        gt = z_seq[:, hs : hs + n_pred]

        pred = _rollout_model(model, z_hist, all_a, hs - 1, n_pred, hs, dom, cwm_residual=None)
        step_se_sum += (pred - gt).square().mean(dim=2).sum(dim=0).cpu().numpy().astype(np.float64)
        n_rollout_total += bs

        if include_cwm_residual and hs >= 2:
            r_prev = _compute_cwm_1step_residual(model, z_hist, past_a, dom)
            pred_cwm = _rollout_model(model, z_hist, all_a, hs - 1, n_pred, hs, dom, cwm_residual=r_prev)
            cwm_step_se_sum += (pred_cwm - gt).square().mean(dim=2).sum(dim=0).cpu().numpy().astype(np.float64)
            n_cwm_total += bs

    Z_cur = np.concatenate(z_all_list, axis=0)  # (N, D)
    Z_anc = np.concatenate(z_anc_list, axis=0)  # (N, D)

    # Diagnostic 1: Dynamic share eta_dyn
    eta_dyn = compute_dynamic_share(
        torch.from_numpy(Z_cur).unsqueeze(1), torch.from_numpy(Z_anc).unsqueeze(1)
    )

    # Diagnostic 2: Linear probe R^2 on domain-specific state & static/resting features
    query_rows = ds.starts + (hs - 1) * fs
    next_rows = np.minimum(query_rows + fs, ds.ep_ends)
    probes: dict[str, float | None] = {}
    with h5py.File(str(h5_path), "r") as f:
        if dom == "pusht" and "state" in f:
            st = np.asarray(f["state"][:], dtype=np.float64)
            s_cur = st[query_rows]
            s_nxt = st[next_rows]
            blk_disp = np.linalg.norm(s_nxt[:, 2:4] - s_cur[:, 2:4], axis=-1)
            resting = blk_disp < 1.0
            moving = blk_disp >= 1.0
            blk_feat = np.stack(
                [s_cur[:, 2], s_cur[:, 3], np.sin(s_cur[:, 4]), np.cos(s_cur[:, 4])], axis=-1
            )
            probes["agent_xy_r2"] = _ridge_r2(Z_cur, s_cur[:, 0:2])
            probes["block_all_r2"] = _ridge_r2(Z_cur, blk_feat)
            probes["block_resting_r2"] = (
                _ridge_r2(Z_cur[resting], blk_feat[resting]) if resting.sum() >= 25 else None
            )
            probes["block_moving_r2"] = (
                _ridge_r2(Z_cur[moving], blk_feat[moving]) if moving.sum() >= 25 else None
            )
            probes["n_resting_block"] = int(resting.sum())
        elif dom == "tworoom" and "observation" in f:
            obs = np.asarray(f["observation"][:], dtype=np.float64)[query_rows]
            probes["agent_xy_r2"] = _ridge_r2(Z_cur, obs[:, 0:2])
            probes["static_target_xy_r2"] = _ridge_r2(Z_cur, obs[:, 2:4])
        elif dom == "cube" and "privileged_block_0_pos" in f:
            ee = np.asarray(f["proprio_effector_pos"][:], dtype=np.float64)[query_rows]
            cb = np.asarray(f["privileged_block_0_pos"][:], dtype=np.float64)
            cb_cur = cb[query_rows]
            cb_nxt = cb[next_rows]
            resting = np.linalg.norm(cb_nxt - cb_cur, axis=-1) < 1e-3
            probes["ee_pos_r2"] = _ridge_r2(Z_cur, ee)
            probes["cube_all_r2"] = _ridge_r2(Z_cur, cb_cur)
            probes["cube_resting_r2"] = (
                _ridge_r2(Z_cur[resting], cb_cur[resting]) if resting.sum() >= 25 else None
            )

    mean_steps = step_se_sum / max(1, n_rollout_total)
    z_cur_f64 = Z_cur.astype(np.float64)
    z_anc_f64 = Z_anc.astype(np.float64)
    latent_var_per_dim = float(np.var(z_cur_f64, axis=0).mean())
    within_ep_var_per_dim = float(np.mean(((z_cur_f64 - z_anc_f64) ** 2) * 0.5))
    var_denom = max(latent_var_per_dim, 1e-8)
    dyn_denom = max(within_ep_var_per_dim, 1e-8)
    norm_steps = mean_steps / var_denom
    dyn_norm_steps = mean_steps / dyn_denom

    res: dict = {
        "num_windows": int(len(ds)),
        "num_rollout_steps": int(n_pred),
        "eta_dyn": float(eta_dyn),
        "latent_var_per_dim": latent_var_per_dim,
        "within_ep_var_per_dim": within_ep_var_per_dim,
        "jaggedness_J": float(np.mean(jagged_ratios)) if jagged_ratios else None,
        "chord_step_ratio": float(np.mean(chord_ratios)) if chord_ratios else None,
        "cost_to_goal_rho": float(np.mean(cost_rhos)) if cost_rhos else None,
        "probes": probes,
        "rollout_mse_steps": [float(x) for x in mean_steps],
        "mse_1step": float(mean_steps[0]),
        "mse_maxstep": float(mean_steps[-1]),
        "norm_rollout_mse_steps": [float(x) for x in norm_steps],
        "norm_mse_1step": float(norm_steps[0]),
        "norm_mse_maxstep": float(norm_steps[-1]),
        "dyn_norm_rollout_mse_steps": [float(x) for x in dyn_norm_steps],
        "dyn_norm_mse_1step": float(dyn_norm_steps[0]),
        "dyn_norm_mse_maxstep": float(dyn_norm_steps[-1]),
    }
    if n_cwm_total > 0:
        cwm_mean = cwm_step_se_sum / max(1, n_cwm_total)
        cwm_norm = cwm_mean / var_denom
        cwm_dyn_norm = cwm_mean / dyn_denom
        res["cwm_residual_mse_steps"] = [float(x) for x in cwm_mean]
        res["cwm_mse_1step"] = float(cwm_mean[0])
        res["cwm_mse_maxstep"] = float(cwm_mean[-1])
        res["cwm_norm_rollout_mse_steps"] = [float(x) for x in cwm_norm]
        res["cwm_norm_mse_1step"] = float(cwm_norm[0])
        res["cwm_norm_mse_maxstep"] = float(cwm_norm[-1])
        res["cwm_dyn_norm_mse_1step"] = float(cwm_dyn_norm[0])
        res["cwm_dyn_norm_mse_maxstep"] = float(cwm_dyn_norm[-1])
    return res, Z_cur, Z_anc


def compute_gauge_drift(Z_ref: np.ndarray, Z_cur: np.ndarray) -> dict[str, float]:
    """Diagnostic 3: Raw vs Orthogonal Procrustes gauge drift between phase j (Z_ref) and phase k (Z_cur)."""
    n = min(Z_ref.shape[0], Z_cur.shape[0])
    A = Z_ref[:n].astype(np.float64)
    B = Z_cur[:n].astype(np.float64)
    denom = float(np.sum((A - A.mean(axis=0, keepdims=True)) ** 2)) + 1e-12

    raw_mse = float(np.mean((B - A) ** 2))
    raw_norm = float(np.sum((B - A) ** 2) / denom)

    # Uncentered orthogonal Procrustes: min_{Q in O(d)} ||B Q - A||_F^2
    U, _, Vt = np.linalg.svd(B.T @ A, full_matrices=False)
    Q = U @ Vt
    B_rot = B @ Q
    proc_mse = float(np.mean((B_rot - A) ** 2))
    proc_norm = float(np.sum((B_rot - A) ** 2) / denom)

    # Centered orthogonal Procrustes (allows shift + rotation)
    Ac = A - A.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)
    Uc, _, Vtc = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    Qc = Uc @ Vtc
    Bc_rot = Bc @ Qc
    proc_centered_norm = float(np.sum((Bc_rot - Ac) ** 2) / denom)

    return {
        "raw_mse": raw_mse,
        "raw_norm_drift": raw_norm,
        "procrustes_mse": proc_mse,
        "procrustes_norm_drift": proc_norm,
        "procrustes_centered_norm_drift": proc_centered_norm,
        "gauge_rotation_ratio": float(raw_norm / max(proc_centered_norm, 1e-8)),
    }


@torch.no_grad()
def eval_pusht_counterfactual_action_contrast(
    model,
    dataset_dir: Path,
    actions_json: Path,
    act_stats: tuple[list[float], list[float]],
    device: torch.device,
    num_states: int = 48,
    split_task: str = "pusht",
) -> dict:
    """Diagnostic 4a: Counterfactual Action-Contrast R^2 on Delta z_hat(s, a', a) using real swm/PushT-v1.

    Steps the real Push-T simulator from `num_states` held-out states under all 9 counterfactual
    actions from `pusht_actions.json` (each repeated for frameskip=5 env steps), encodes the true
    outcomes z'(s, a), and measures exact pairwise action-contrast R^2 (CWM Table 7 metric).
    """
    import anygoal  # noqa: F401
    import stable_worldmodel as swm

    h5_path = dataset_dir / TASK_H5_FILES[split_task]
    fs = int(getattr(model, "frameskip", 5))
    hs = int(getattr(model, "history_size", 3))
    img_size = 224

    payload = json.loads(actions_json.read_text())
    raw_cf_acts = np.asarray(payload["actions"], dtype=np.float32)  # (A, 2)
    num_cf = raw_cf_acts.shape[0]
    norm_cf_acts = normalize_tensor(raw_cf_acts, act_stats[0], act_stats[1]).to(device)  # (A, 2)
    norm_cf_blocks = norm_cf_acts.unsqueeze(1).repeat(1, fs, 1).reshape(num_cf, fs * 2)  # (A, 10)

    split = "val" if split_task == "pusht" else "all"
    ds = AnchorPixelWindowDataset(
        h5_path,
        task_name=split_task,
        frameskip=fs,
        history_size=hs,
        num_preds=1,
        img_size=img_size,
        split=split,
        action_stats=act_stats,
        max_samples=max(num_states * 4, 256),
        deterministic_anchor=True,
    )
    with h5py.File(str(h5_path), "r") as f:
        raw_states_all = np.asarray(f["state"][:], dtype=np.float32)

    query_rows = ds.starts + (hs - 1) * fs
    q_states = raw_states_all[query_rows]
    dists = np.linalg.norm(q_states[:, 0:2] - q_states[:, 2:4], axis=-1)

    # Stratify selection so both contact (<50 px) and free-space (>80 px) are well represented
    contact_idx = np.nonzero(dists < 50.0)[0]
    free_idx = np.nonzero(dists > 80.0)[0]
    mid_idx = np.nonzero((dists >= 50.0) & (dists <= 80.0))[0]
    rng = np.random.default_rng(42)

    n_each = num_states // 2
    sel_parts = []
    if contact_idx.size > 0:
        sel_parts.append(rng.choice(contact_idx, size=min(n_each, contact_idx.size), replace=False))
    if free_idx.size > 0:
        sel_parts.append(rng.choice(free_idx, size=min(n_each, free_idx.size), replace=False))
    sel = np.concatenate(sel_parts) if sel_parts else np.arange(min(num_states, len(ds)))
    if sel.size < num_states:
        rem_pool = np.setdiff1d(np.arange(len(ds)), sel)
        if rem_pool.size > 0:
            extra = rng.choice(rem_pool, size=min(num_states - sel.size, rem_pool.size), replace=False)
            sel = np.concatenate([sel, extra])
    sel = np.sort(sel)

    img_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    img_std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=1,
        max_episode_steps=50,
        image_shape=(img_size, img_size),
    )

    def _obs_to_tensor(obs_img: np.ndarray) -> torch.Tensor:
        arr = np.asarray(obs_img)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.shape[-1] == 3:
            arr = np.transpose(arr, (2, 0, 1))
        t = torch.from_numpy(arr.copy()).to(device=device, dtype=torch.float32).unsqueeze(0) / 255.0
        if t.shape[-2:] != (img_size, img_size):
            t = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False)
        return (t - img_mean) / img_std

    all_gt_next, all_pred_next, sel_dists = [], [], []
    try:
        world.reset(seed=0)
        env0 = world.envs.envs[0].unwrapped
        for ds_i in sel.tolist():
            item = ds[ds_i]
            pix = item["pixels"][:hs].unsqueeze(0).to(device)  # (1, hs, 3, H, W)
            past_a = item["action"][: hs - 1].unsqueeze(0).to(device)  # (1, hs-1, fs, 2)
            state_t = raw_states_all[int(query_rows[ds_i])]
            sel_dists.append(float(dists[ds_i]))

            z_hist = _encode_pixels(model, pix)  # (1, hs, D)
            z_hist_rep = z_hist.repeat(num_cf, 1, 1)
            past_flat = past_a.reshape(1, hs - 1, fs * 2).repeat(num_cf, 1, 1)
            all_a = torch.cat([past_flat, norm_cf_blocks.unsqueeze(1)], dim=1)

            pred_cf = _rollout_model(
                model, z_hist_rep, all_a, num_past=hs - 1, n_steps=1, hs=hs, task_name="pusht"
            )[:, 0]  # (A, D)

            # Roll out real simulator under each counterfactual action for fs=5 steps
            gt_frames = []
            for a_i in range(num_cf):
                env0._set_state(state_t)
                a_vec = raw_cf_acts[a_i]
                for _ in range(fs):
                    env0.step(a_vec)
                frame = env0.render()
                gt_frames.append(_obs_to_tensor(frame))
            gt_pix = torch.cat(gt_frames, dim=0).unsqueeze(1)  # (A, 1, 3, H, W)
            gt_cf = _encode_pixels(model, gt_pix)[:, 0]  # (A, D)

            all_gt_next.append(gt_cf.cpu().numpy())
            all_pred_next.append(pred_cf.cpu().numpy())
    finally:
        try:
            world.close()
        except Exception:
            pass

    gt_arr = np.stack(all_gt_next, axis=0)  # (S, A, D)
    pred_arr = np.stack(all_pred_next, axis=0)  # (S, A, D)
    d_arr = np.asarray(sel_dists)

    def _contrast_metrics(gt_sub: np.ndarray, pred_sub: np.ndarray) -> dict:
        if gt_sub.shape[0] == 0:
            return {"n_states": 0, "contrast_r2": None, "factual_mse": None}
        # Pairwise contrasts Delta z(s, a', a) = z'(s, a') - z'(s, a) for all a' != a
        # Algebraically identical to centering each state across actions: z'(s, a) - mean_a z'(s, a)!
        # Proof: sum_{a,a'} ||(p_a - p_{a'}) - (g_a - g_{a'})||^2 = 2 A sum_a ||(p_a - p_bar) - (g_a - g_bar)||^2
        gt_c = gt_sub - gt_sub.mean(axis=1, keepdims=True)
        pred_c = pred_sub - pred_sub.mean(axis=1, keepdims=True)
        ss_res = float(np.sum((pred_c - gt_c) ** 2))
        ss_tot = float(np.sum(gt_c ** 2)) + 1e-12
        r2 = float(1.0 - ss_res / ss_tot)
        factual_mse = float(np.mean((pred_sub - gt_sub) ** 2))
        # Cosine similarity between predicted and true action-contrast vectors
        num_cos = float(np.sum(pred_c * gt_c))
        den_cos = float(np.linalg.norm(pred_c) * np.linalg.norm(gt_c)) + 1e-12
        return {
            "n_states": int(gt_sub.shape[0]),
            "contrast_r2": r2,
            "contrast_cos": float(num_cos / den_cos),
            "factual_mse": factual_mse,
            "contrast_energy": float(np.mean(gt_c ** 2)),
        }

    free_m = d_arr > 80.0
    cont_m = d_arr < 50.0
    return {
        "split_task": split_task,
        "all": _contrast_metrics(gt_arr, pred_arr),
        "free_gt80": _contrast_metrics(gt_arr[free_m], pred_arr[free_m]),
        "contact_lt50": _contrast_metrics(gt_arr[cont_m], pred_arr[cont_m]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpts",
        nargs="+",
        required=True,
        help="Checkpoints to evaluate (.pt paths, or 'lewm:lewm-pusht' for baseline LeWM).",
    )
    parser.add_argument("--names", nargs="+", default=None)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["pusht", "avoidt", "stackt", "pusht_antigoal"],
        choices=sorted(TASK_H5_FILES),
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=Path(os.environ.get("STABLEWM_HOME", "/nfs/data5/parikh/lewam_ood/storage")),
    )
    parser.add_argument("--actions-json", type=Path, default=DEFAULT_ACTIONS_JSON)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--cf-states", type=int, default=48, help="Number of states for real-sim CF contrast R^2")
    parser.add_argument("--skip-cf-sim", action="store_true", help="Skip MuJoCo/PushT real-sim counterfactual eval")
    parser.add_argument(
        "--gauge-phases",
        nargs="+",
        type=Path,
        default=None,
        help="Optional ordered sequential phase checkpoints [phase_00, phase_01, ...] for Gauge Drift D_gauge.",
    )
    parser.add_argument(
        "--gauge-tasks",
        nargs="+",
        default=None,
        help="Task names corresponding 1-to-1 with --gauge-phases.",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    names = args.names or [Path(c).parent.name if not c.startswith("lewm:") else c for c in args.ckpts]
    if len(names) != len(args.ckpts):
        raise ValueError("--names length must match --ckpts")

    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, dict] = {}
    for name, ckpt_str in zip(names, args.ckpts):
        print(f"\n[TG Diagnostics] === {name} ({ckpt_str}) ===", flush=True)
        entry: dict = {"ckpt": ckpt_str, "tasks": {}}
        pooled_z, pooled_anc = [], []

        for t_name in args.tasks:
            dom = TASK_DOMAIN[t_name]
            try:
                model, cfg, stats = _load_model_any(Path(ckpt_str), dom, args.storage_root, device)
            except Exception as exc:
                print(f"  [Skip {t_name}] {exc}", flush=True)
                continue
            t_res, Z_cur, Z_anc = eval_content_geometry_and_rollout(
                model, t_name, args.dataset_dir, stats, args.max_samples, device
            )
            entry["tasks"][t_name] = t_res
            if Z_cur.shape[0] > 0:
                pooled_z.append(Z_cur)
                pooled_anc.append(Z_anc)
            print(
                f"  [{t_name:14s}] eta={t_res.get('eta_dyn', float('nan')):.3f} "
                f"var={t_res.get('latent_var_per_dim', float('nan')):.3f} "
                f"J={t_res.get('jaggedness_J') or float('nan'):.3f} "
                f"rho={t_res.get('cost_to_goal_rho') or float('nan'):.3f} "
                f"mse1={t_res.get('mse_1step', float('nan')):.5f} "
                f"mseMax={t_res.get('mse_maxstep', float('nan')):.5f} "
                f"nmseMax={t_res.get('norm_mse_maxstep', float('nan')):.3f} "
                f"dnmseMax={t_res.get('dyn_norm_mse_maxstep', float('nan')):.3f} "
                f"probes={t_res.get('probes')}",
                flush=True,
            )

        if len(pooled_z) >= 1:
            Zp = torch.from_numpy(np.concatenate(pooled_z, axis=0)).unsqueeze(1)
            Zap = torch.from_numpy(np.concatenate(pooled_anc, axis=0)).unsqueeze(1)
            entry["pooled_eta_dyn"] = compute_dynamic_share(Zp, Zap)

        # Diagnostic 4a: Real-sim Counterfactual Action-Contrast R^2 on Push-T tasks
        if not args.skip_cf_sim and any(TASK_DOMAIN[t] == "pusht" for t in args.tasks):
            cf_out = {}
            model_pt, _, stats_pt = _load_model_any(Path(ckpt_str), "pusht", args.storage_root, device)
            for cf_task in [t for t in args.tasks if TASK_DOMAIN[t] == "pusht"]:
                cf_res = eval_pusht_counterfactual_action_contrast(
                    model_pt,
                    args.dataset_dir,
                    args.actions_json,
                    stats_pt,
                    device,
                    num_states=args.cf_states,
                    split_task=cf_task,
                )
                cf_out[cf_task] = cf_res
                print(
                    f"  [CF {cf_task:14s}] R2_all={cf_res['all']['contrast_r2']} "
                    f"R2_free={cf_res['free_gt80']['contrast_r2']} "
                    f"R2_contact={cf_res['contact_lt50']['contrast_r2']}",
                    flush=True,
                )
            entry["counterfactual_action_contrast"] = cf_out

        all_results[name] = entry

    # Diagnostic 3: Gauge Drift across sequential phases
    gauge_results = {}
    if args.gauge_phases and args.gauge_tasks:
        assert len(args.gauge_phases) == len(args.gauge_tasks)
        cached_Z: dict[tuple[int, int], np.ndarray] = {}
        for k, ckpt_k in enumerate(args.gauge_phases):
            for j in range(k + 1):
                t_j = args.gauge_tasks[j]
                dom_j = TASK_DOMAIN[t_j]
                model_k, _, stats_j = _load_model_any(ckpt_k, dom_j, args.storage_root, device)
                _, Z_jk, _ = eval_content_geometry_and_rollout(
                    model_k, t_j, args.dataset_dir, stats_j, args.max_samples, device, include_cwm_residual=False
                )
                cached_Z[(j, k)] = Z_jk
                if k > j:
                    drift = compute_gauge_drift(cached_Z[(j, j)], Z_jk)
                    key = f"task_{j}_{t_j}_after_phase_{k}_{args.gauge_tasks[k]}"
                    gauge_results[key] = drift
                    print(
                        f"  [GaugeDrift] {key}: raw={drift['raw_norm_drift']:.4f} "
                        f"proc={drift['procrustes_centered_norm_drift']:.4f} "
                        f"ratio={drift['gauge_rotation_ratio']:.2f}x",
                        flush=True,
                    )
        all_results["_gauge_drift"] = gauge_results

    out_json = args.output_dir / "tg_diagnostics.json"
    out_json.write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"\n[Saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
