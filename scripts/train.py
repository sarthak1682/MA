"""Step 2 - Future latent forecasting.

Trains and evaluates predictors of future surgical latent states on CholecT50.
This step is deliberately PURE latent forecasting: the only training signal is a
latent-regression loss between the predicted future latent ẑ_{t+h} and the true
future latent z_{t+h}.  Downstream readout heads (triplet / phase / RSD) belong
to Step 4 and are intentionally not trained here, so that the core question is
not confounded:

    Does a learned model predict future latents better than copy-last / linear,
    especially at longer horizons and AROUND TRANSITIONS?

For each horizon h in {5s, 10s, 30s} and each predictor in
{copy_last, linear, mlp, gru} we report, on the held-out test split:

  cos        : cosine similarity cos(ẑ_{t+h}, z_{t+h})            [higher better]
  nmse       : MSE between L2-normalized predicted/target latents       [lower  better]
  mse        : raw L2 distance ||ẑ_{t+h} - z_{t+h}||^2 / D        [lower  better]
  cos_trans  : cosine on TRANSITION samples (triplet changes t→t+h)
  cos_static : cosine on STATIC samples (triplet unchanged)

The transition split directly addresses the "around transitions" question.

Usage:
    python scripts/train.py --config configs/pilot.yaml [--predictor mlp] [--horizon 5]
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from data.cholect50 import CholecT50FeatureDataset
from models.memory import build_memory
from models.predictor import build_predictor, CopyLastPredictor, LinearPredictor

BASELINES = ("copy_last", "linear")
ALL_PREDICTORS = ["copy_last", "linear", "mlp", "gru"]


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ---------------------------------------------------------------------------
# Latent loss
# ---------------------------------------------------------------------------

def latent_loss(pred: Tensor, target: Tensor, kind: str) -> Tensor:
    """Latent-regression loss.

    l2_normalized : MSE between L2-normalized vectors (scale-invariant, JEPA-style)
    l2            : plain MSE on raw features
    smooth_l1     : Huber loss on raw features
    cosine        : 1 - cosine similarity
    """
    if kind == "l2_normalized":
        p = nn.functional.normalize(pred, dim=-1)
        t = nn.functional.normalize(target, dim=-1)
        return nn.functional.mse_loss(p, t)
    if kind == "l2":
        return nn.functional.mse_loss(pred, target)
    if kind == "smooth_l1":
        return nn.functional.smooth_l1_loss(pred, target)
    if kind == "cosine":
        return (1.0 - nn.functional.cosine_similarity(pred, target, dim=-1)).mean()
    raise ValueError(f"Unknown loss kind: {kind!r}")


# ---------------------------------------------------------------------------
# Stratified metric accumulator
# ---------------------------------------------------------------------------

@dataclass
class MetricAccumulator:
    """Sample-weighted accumulation of cosine / MSE, split by transition status."""

    sum_cos: float = 0.0
    sum_mse: float = 0.0
    sum_nmse: float = 0.0
    n: int = 0
    sum_cos_trans: float = 0.0
    sum_mse_trans: float = 0.0
    sum_nmse_trans: float = 0.0
    n_trans: int = 0
    sum_cos_static: float = 0.0
    sum_mse_static: float = 0.0
    sum_nmse_static: float = 0.0
    n_static: int = 0

    def update(self, pred: Tensor, target: Tensor, transition: Tensor) -> None:
        # Per-sample cosine and mean-squared distance (raw features)
        cos = nn.functional.cosine_similarity(pred, target, dim=-1)        # (B,)
        mse = ((pred - target) ** 2).mean(dim=-1)                          # (B,)
        pred_n = nn.functional.normalize(pred, dim=-1)
        target_n = nn.functional.normalize(target, dim=-1)
        nmse = ((pred_n - target_n) ** 2).mean(dim=-1)                     # (B,)

        cos_c, mse_c = cos.detach().cpu(), mse.detach().cpu()
        nmse_c = nmse.detach().cpu()
        trans = transition.detach().cpu().bool()

        self.sum_cos += float(cos_c.sum())
        self.sum_mse += float(mse_c.sum())
        self.sum_nmse += float(nmse_c.sum())
        self.n       += cos_c.numel()

        if trans.any():
            self.sum_cos_trans += float(cos_c[trans].sum())
            self.sum_mse_trans += float(mse_c[trans].sum())
            self.sum_nmse_trans += float(nmse_c[trans].sum())
            self.n_trans       += int(trans.sum())
        if (~trans).any():
            self.sum_cos_static += float(cos_c[~trans].sum())
            self.sum_mse_static += float(mse_c[~trans].sum())
            self.sum_nmse_static += float(nmse_c[~trans].sum())
            self.n_static       += int((~trans).sum())

    def as_dict(self) -> Dict[str, float]:
        def safe(a: float, b: int) -> float:
            return a / b if b > 0 else float("nan")
        return {
            "cos":        safe(self.sum_cos, self.n),
            "mse":        safe(self.sum_mse, self.n),
            "nmse":       safe(self.sum_nmse, self.n),
            "cos_trans":  safe(self.sum_cos_trans, self.n_trans),
            "mse_trans":  safe(self.sum_mse_trans, self.n_trans),
            "nmse_trans": safe(self.sum_nmse_trans, self.n_trans),
            "cos_static": safe(self.sum_cos_static, self.n_static),
            "mse_static": safe(self.sum_mse_static, self.n_static),
            "nmse_static": safe(self.sum_nmse_static, self.n_static),
            "n":          float(self.n),
            "n_trans":    float(self.n_trans),
        }


# ---------------------------------------------------------------------------
# World-model pipeline
# ---------------------------------------------------------------------------

class LatentWorldModel(nn.Module):
    """Combines a temporal memory and a transition predictor."""

    def __init__(self, memory: nn.Module, predictor: nn.Module) -> None:
        super().__init__()
        self.memory = memory
        self.predictor = predictor

    def forward(self, context: Tensor, action: Optional[Tensor] = None) -> Tensor:
        m = self.memory(context)
        return self.predictor(m, context, action)


def _get_action(batch: Dict, use_action: bool, device: torch.device) -> Optional[Tensor]:
    if not use_action:
        return None
    # Coarse scalar action index = argmax of the current multi-hot triplet.
    return batch["current_triplet"].to(device).argmax(-1)


# ---------------------------------------------------------------------------
# Predict-fn abstraction (unifies baselines and learned models)
# ---------------------------------------------------------------------------

def make_predict_fn(
    model_or_pred: nn.Module,
    device: torch.device,
    use_action: bool,
    is_baseline: bool,
) -> Callable[[Dict], Tensor]:
    def predict(batch: Dict) -> Tensor:
        context = batch["context_features"].to(device)
        if is_baseline:
            return model_or_pred(memory=None, context=context, action_embed=None)
        action = _get_action(batch, use_action, device)
        return model_or_pred(context, action)
    return predict


@torch.no_grad()
def evaluate(predict_fn: Callable[[Dict], Tensor], loader: DataLoader, device: torch.device) -> Dict[str, float]:
    acc = MetricAccumulator()
    for batch in loader:
        target = batch["future_features"].to(device)
        pred = predict_fn(batch)
        acc.update(pred, target, batch["state_changed"])
    return acc.as_dict()


# ---------------------------------------------------------------------------
# Training (learned predictors only)
# ---------------------------------------------------------------------------

def train_learned(
    model: LatentWorldModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    cfg: dict,
    ckpt_path: Path,
    use_action: bool,
) -> None:
    train_cfg = cfg["training"]
    loss_kind = train_cfg.get("loss", "l2_normalized")
    epochs    = train_cfg.get("epochs", 100)
    patience  = train_cfg.get("patience", 15)
    eval_every = cfg["logging"].get("eval_every", 5)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if train_cfg.get("scheduler", "cosine") == "cosine" else None
    )

    best_val_cos = -float("inf")
    epochs_no_imp = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        n_batches = 0
        for batch in train_loader:
            context = batch["context_features"].to(device)
            target  = batch["future_features"].to(device)
            action  = _get_action(batch, use_action, device)

            pred = model(context, action)
            loss = latent_loss(pred, target, loss_kind)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running += loss.item()
            n_batches += 1

        if scheduler:
            scheduler.step()

        if epoch % eval_every == 0 or epoch == epochs:
            predict_fn = make_predict_fn(model, device, use_action, is_baseline=False)
            val_m = evaluate(predict_fn, val_loader, device)
            print(
                f"Epoch {epoch:4d}/{epochs}  "
                f"train_loss={running / max(n_batches, 1):.4f}  "
                f"val_cos={val_m['cos']:.4f}  val_mse={val_m['mse']:.4f}  "
                f"({time.time() - t0:.1f}s)"
            )

            if val_m["cos"] > best_val_cos:
                best_val_cos = val_m["cos"]
                epochs_no_imp = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "memory": model.memory.state_dict(),
                        "predictor": model.predictor.state_dict(),
                        "val_cos": best_val_cos,
                    },
                    ckpt_path,
                )
            else:
                epochs_no_imp += eval_every
                if epochs_no_imp >= patience:
                    print(f"Early stopping at epoch {epoch}.")
                    break


# ---------------------------------------------------------------------------
# Per (predictor, horizon) entry point
# ---------------------------------------------------------------------------

def run_predictor(
    cfg: dict,
    pred_type: str,
    horizon_sec: int,
    loaders: Dict[str, DataLoader],
    feature_dim: int,
    output_dir: Path,
    device: torch.device,
) -> Dict:
    pred_cfg = cfg["predictor"]
    mem_cfg  = cfg["memory"]
    use_action = pred_cfg.get("use_action", False)
    seed = cfg["training"].get("seed", 42)

    # Reset RNG + train-loader shuffle order so every predictor is compared on
    # identical initialisation conditions and identical data ordering.
    set_seed(seed)
    train_gen = getattr(loaders["train"], "generator", None)
    if train_gen is not None:
        train_gen.manual_seed(seed)

    print(f"\n{'-'*64}")
    print(f"Predictor: {pred_type}   Horizon: {horizon_sec}s   action={use_action}")

    # Baselines: no training, evaluate directly on test.
    if pred_type in BASELINES:
        predictor = (
            CopyLastPredictor() if pred_type == "copy_last"
            else LinearPredictor(horizon_steps=loaders["test"].dataset.horizon)
        )
        predict_fn = make_predict_fn(predictor, device, use_action, is_baseline=True)
        test_m = evaluate(predict_fn, loaders["test"], device)
        print(f"[{pred_type}] test cos={test_m['cos']:.4f}  mse={test_m['mse']:.4f}  "
              f"cos_trans={test_m['cos_trans']:.4f}  cos_static={test_m['cos_static']:.4f}")
        return {"predictor": pred_type, "horizon_sec": horizon_sec,
                "encoder": cfg["features"]["encoder"], "feature_dim": feature_dim,
                **{f"test_{k}": v for k, v in test_m.items()}}

    # Learned predictors: build memory + predictor, train, then test best ckpt.
    # The GRU comparison must actually aggregate the temporal sequence with a
    # recurrent memory. Other learned predictors use the configured ablation.
    memory_type = "gru" if pred_type == "gru" else mem_cfg["type"]
    memory = build_memory(memory_type, input_dim=feature_dim,
                          hidden_dim=mem_cfg.get("hidden_dim", 512))
    predictor = build_predictor(
        pred_type=pred_type,
        mem_dim=memory.out_dim,
        feature_dim=feature_dim,
        hidden_dim=pred_cfg.get("hidden_dim", 512),
        num_layers=pred_cfg.get("num_layers", 2),
        dropout=pred_cfg.get("dropout", 0.1),
        use_action=use_action,
        action_embed_dim=pred_cfg.get("action_embed_dim", 64),
        num_actions=cfg["readout"]["num_triplets"],
    )
    model = LatentWorldModel(memory, predictor).to(device)

    ckpt_dir = output_dir / f"{pred_type}_h{horizon_sec}s"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best.pt"

    train_learned(model, loaders["train"], loaders["val"], device, cfg, ckpt_path, use_action)

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, weights_only=True)
        model.memory.load_state_dict(ckpt["memory"])
        model.predictor.load_state_dict(ckpt["predictor"])

    predict_fn = make_predict_fn(model, device, use_action, is_baseline=False)
    test_m = evaluate(predict_fn, loaders["test"], device)
    print(f"[TEST] cos={test_m['cos']:.4f}  mse={test_m['mse']:.4f}  "
          f"cos_trans={test_m['cos_trans']:.4f}  cos_static={test_m['cos_static']:.4f}")

    return {"predictor": pred_type, "horizon_sec": horizon_sec,
            "encoder": cfg["features"]["encoder"], "feature_dim": feature_dim,
            **{f"test_{k}": v for k, v in test_m.items()}}


# ---------------------------------------------------------------------------
# Loader construction (once per horizon, shared across predictors)
# ---------------------------------------------------------------------------

def build_loaders(cfg: dict, horizon_frames: int) -> Dict[str, DataLoader]:
    data_cfg  = cfg["data"]
    train_cfg = cfg["training"]
    feature_dir = Path(cfg["features"]["cache_dir"])
    labels_dir = Path(data_cfg["root"]) / data_cfg["labels_dir"]

    generator = torch.Generator()
    generator.manual_seed(train_cfg.get("seed", 42))

    loaders: Dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        ds = CholecT50FeatureDataset(
            feature_dir=feature_dir,
            labels_dir=labels_dir,
            video_ids=data_cfg["splits"][split],
            context_len=data_cfg["context_len"],
            horizon=horizon_frames,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=train_cfg["batch_size"],
            shuffle=(split == "train"),
            num_workers=train_cfg.get("num_workers", 4),
            pin_memory=train_cfg.get("pin_memory", True),
            worker_init_fn=_seed_worker,
            generator=generator if split == "train" else None,
            drop_last=False,
        )
    return loaders


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Step 2: train future latent predictors.")
    p.add_argument("--config", default="configs/pilot.yaml")
    p.add_argument("--predictor", default="all",
                   help=f"Predictor to run: {ALL_PREDICTORS} or 'all'")
    p.add_argument("--horizon", type=int, default=0,
                   help="Single horizon in seconds (0 = all from config)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(cfg["logging"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        cfg["training"].get("device", "cuda") if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    predictors = ALL_PREDICTORS if args.predictor == "all" else [args.predictor]
    horizons   = cfg["data"]["horizons_sec"] if args.horizon == 0 else [args.horizon]

    sample_rate   = cfg["data"].get("sample_rate", 1)
    fps           = cfg["data"].get("fps", 25)
    effective_fps = fps / sample_rate

    results: List[Dict] = []

    for horizon_sec in horizons:
        horizon_frames = max(1, int(round(horizon_sec * effective_fps)))
        loaders = build_loaders(cfg, horizon_frames)

        n_train = len(loaders["train"].dataset)
        feature_dim = loaders["train"].dataset.feature_dim or cfg["features"]["dim"]
        print(f"\n{'='*64}")
        print(f"Horizon {horizon_sec}s = {horizon_frames} frames @ {effective_fps:.2f} fps  "
              f"| feat_dim={feature_dim}  | train/val/test = "
              f"{n_train}/{len(loaders['val'].dataset)}/{len(loaders['test'].dataset)}")

        if n_train == 0:
            print(f"  Empty dataset for horizon {horizon_sec}s - check feature cache. Skipping.")
            continue

        for pred in predictors:
            try:
                results.append(
                    run_predictor(cfg, pred, horizon_sec, loaders, feature_dim, output_dir, device)
                )
            except Exception as exc:
                print(f"ERROR [{pred}, {horizon_sec}s]: {exc}")
                import traceback; traceback.print_exc()

    if not results:
        print("No results produced.")
        return

    # Save raw metrics, then derive the actual baseline comparison artifacts.
    keys = sorted({k for r in results for k in r})
    csv_path = output_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {csv_path}")

    from compare_results import write_comparison_artifacts
    comparison_csv, comparison_md = write_comparison_artifacts(results, output_dir)
    print(f"Comparison saved to {comparison_csv} and {comparison_md}")

    # Summary table
    print(f"\n{'Predictor':<11}{'Horizon':>8}{'nMSE':>10}{'cos':>9}{'cos_trans':>11}{'cos_static':>12}")
    print("-" * 71)
    for r in sorted(results, key=lambda x: (x["horizon_sec"], x["predictor"])):
        print(
            f"{r['predictor']:<11}"
            f"{r['horizon_sec']:>7}s"
            f"{r.get('test_nmse', float('nan')):>10.6f}"
            f"{r.get('test_cos', float('nan')):>9.4f}"
            f"{r.get('test_cos_trans', float('nan')):>11.4f}"
            f"{r.get('test_cos_static', float('nan')):>12.4f}"
        )


if __name__ == "__main__":
    main()
