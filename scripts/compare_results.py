"""Turn raw Step-2 metrics into an explicit baseline comparison.

The raw results remain useful for analysis. This module additionally reports
per-horizon deltas against copy-last (positive always means improvement), ranks
models by normalized latent MSE, and writes a compact Markdown table suitable
for experiment notes.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple


def _number(row: Mapping, key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def build_comparison(rows: Iterable[Mapping]) -> List[Dict]:
    rows = [dict(row) for row in rows]
    baselines = {
        int(float(row["horizon_sec"])): row
        for row in rows if row.get("predictor") == "copy_last"
    }
    out: List[Dict] = []
    for row in rows:
        horizon = int(float(row["horizon_sec"]))
        baseline = baselines.get(horizon)
        nmse = _number(row, "test_nmse")
        cos = _number(row, "test_cos")
        trans = _number(row, "test_cos_trans")
        item = {
            "predictor": row["predictor"],
            "horizon_sec": horizon,
            "encoder": row.get("encoder", "unknown"),
            "feature_dim": int(float(row["feature_dim"])) if row.get("feature_dim") else 0,
            "test_nmse": nmse,
            "test_cos": cos,
            "test_cos_trans": trans,
            "test_cos_static": _number(row, "test_cos_static"),
            "n_test": int(_number(row, "test_n")) if math.isfinite(_number(row, "test_n")) else 0,
            "n_transition": int(_number(row, "test_n_trans")) if math.isfinite(_number(row, "test_n_trans")) else 0,
            "delta_nmse_vs_copy_last": float("nan"),
            "delta_cos_vs_copy_last": float("nan"),
            "delta_cos_trans_vs_copy_last": float("nan"),
        }
        if baseline is not None:
            # Positive deltas uniformly mean that the candidate is better.
            item["delta_nmse_vs_copy_last"] = _number(baseline, "test_nmse") - nmse
            item["delta_cos_vs_copy_last"] = cos - _number(baseline, "test_cos")
            item["delta_cos_trans_vs_copy_last"] = trans - _number(baseline, "test_cos_trans")
        out.append(item)

    for horizon in sorted({r["horizon_sec"] for r in out}):
        group = [r for r in out if r["horizon_sec"] == horizon]
        ranked = sorted(group, key=lambda r: r["test_nmse"] if math.isfinite(r["test_nmse"]) else float("inf"))
        for rank, row in enumerate(ranked, 1):
            row["rank_nmse"] = rank
    return sorted(out, key=lambda r: (r["horizon_sec"], r["rank_nmse"], r["predictor"]))


def write_comparison_artifacts(rows: Iterable[Mapping], output_dir: Path) -> Tuple[Path, Path]:
    comparison = build_comparison(rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "comparison.csv"
    md_path = output_dir / "comparison.md"

    fields = list(comparison[0]) if comparison else []
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparison)

    with open(md_path, "w") as f:
        f.write("# Step 2 predictor comparison\n\n")
        encoders = sorted({f"{r['encoder']} ({r['feature_dim']}d)" for r in comparison})
        f.write(f"Features: {', '.join(encoders)}. Positive deltas mean improvement over copy-last. "
                "Models are ranked by normalized latent MSE.\n\n")
        f.write("| h | predictor | rank | nMSE ↓ | ΔnMSE | cosine ↑ | Δcos | transition cos ↑ | Δtransition |\n")
        f.write("|---:|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in comparison:
            f.write(
                f"| {r['horizon_sec']}s | {r['predictor']} | {r['rank_nmse']} "
                f"| {r['test_nmse']:.6f} | {r['delta_nmse_vs_copy_last']:+.6f} "
                f"| {r['test_cos']:.4f} | {r['delta_cos_vs_copy_last']:+.4f} "
                f"| {r['test_cos_trans']:.4f} | {r['delta_cos_trans_vs_copy_last']:+.4f} |\n"
            )
    return csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Step-2 predictors against copy-last.")
    parser.add_argument("--results", default="outputs/results.csv")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    results_path = Path(args.results)
    with open(results_path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = Path(args.output_dir) if args.output_dir else results_path.parent
    csv_path, md_path = write_comparison_artifacts(rows, out)
    print(f"Wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
