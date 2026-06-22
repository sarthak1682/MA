import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from models.predictor import LinearPredictor
from scripts.compare_results import build_comparison
from scripts.train import MetricAccumulator


class LinearBaselineTest(unittest.TestCase):
    def test_scales_velocity_to_horizon(self):
        context = torch.tensor([[[1.0, 2.0], [3.0, 5.0]]])
        pred = LinearPredictor(horizon_steps=4)(None, context)
        torch.testing.assert_close(pred, torch.tensor([[11.0, 17.0]]))

    def test_rejects_invalid_horizon(self):
        with self.assertRaises(ValueError):
            LinearPredictor(horizon_steps=0)


class MetricsTest(unittest.TestCase):
    def test_normalized_mse_and_strata(self):
        pred = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        target = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        acc = MetricAccumulator()
        acc.update(pred, target, torch.tensor([False, True]))
        metrics = acc.as_dict()
        self.assertAlmostEqual(metrics["nmse"], 0.5)
        self.assertAlmostEqual(metrics["cos_static"], 1.0)
        self.assertAlmostEqual(metrics["cos_trans"], 0.0)


class ComparisonTest(unittest.TestCase):
    def test_positive_deltas_mean_improvement_and_ranking(self):
        rows = [
            {"predictor": "copy_last", "horizon_sec": 5, "test_nmse": 0.2,
             "test_cos": 0.8, "test_cos_trans": 0.6, "test_cos_static": 0.9,
             "test_n": 10, "test_n_trans": 3},
            {"predictor": "mlp", "horizon_sec": 5, "test_nmse": 0.1,
             "test_cos": 0.9, "test_cos_trans": 0.75, "test_cos_static": 0.92,
             "test_n": 10, "test_n_trans": 3},
        ]
        result = {row["predictor"]: row for row in build_comparison(rows)}
        self.assertEqual(result["mlp"]["rank_nmse"], 1)
        self.assertAlmostEqual(result["mlp"]["delta_nmse_vs_copy_last"], 0.1)
        self.assertAlmostEqual(result["mlp"]["delta_cos_trans_vs_copy_last"], 0.15)
        self.assertFalse(math.isnan(result["copy_last"]["delta_cos_vs_copy_last"]))


if __name__ == "__main__":
    unittest.main()
