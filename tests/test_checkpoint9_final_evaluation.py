"""Synthetic unit tests for Checkpoint 9 final metric/bootstrap helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.checkpoint9_final_evaluation import (  # noqa: E402
    MODEL_ORDER,
    _baseline_estimator,
    _metric_tables,
    bootstrap_confidence_intervals,
    classification_metrics,
    stratified_bootstrap_indices,
)
from sklearn.pipeline import Pipeline  # noqa: E402


class Checkpoint9FinalEvaluationTests(unittest.TestCase):
    def test_locked_model_count_and_logistic_pipeline(self) -> None:
        self.assertEqual(len(MODEL_ORDER), 13)
        estimator = _baseline_estimator(
            "LogisticRegression",
            {"C": 1.0, "l1_ratio": 0.0, "solver": "lbfgs", "max_iter": 5000, "class_weight": None},
        )
        self.assertIsInstance(estimator, Pipeline)
        self.assertEqual(estimator.steps[0][0], "standard_scaler")
        self.assertEqual(estimator.steps[1][0], "classifier")

    def test_stratified_bootstrap_is_reproducible_and_paired(self) -> None:
        y = np.array([0] * 5 + [1] * 4 + [2] * 3)
        first = stratified_bootstrap_indices(y, n_replicates=25, seed=42)
        second = stratified_bootstrap_indices(y, n_replicates=25, seed=42)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (25, len(y)))
        for sample in first:
            np.testing.assert_array_equal(np.bincount(y[sample], minlength=3), [5, 4, 3])
        # One index matrix is passed to all models, making the bootstrap paired.
        ci = bootstrap_confidence_intervals(y, {"a": y.copy(), "b": y.copy()}, first)
        self.assertTrue(ci["paired_indices_shared_across_models"].all())
        self.assertTrue((ci["valid_replicates"] == 25).all())

    def test_metric_values_use_fixed_ordinal_order(self) -> None:
        y = np.array([0, 0, 1, 1, 2, 2])
        pred = np.array([0, 1, 1, 2, 2, 2])
        metrics = classification_metrics(y, pred)
        self.assertAlmostEqual(metrics["accuracy"], 4 / 6)
        self.assertAlmostEqual(metrics["ordinal_mae"], 2 / 6)
        self.assertTrue(np.isfinite(metrics["qwk"]))

    def test_uncovered_is_retained_and_ordinal_metrics_are_undefined(self) -> None:
        y = np.array([0, 1, 2])
        pred = np.array([0, -1, 2])
        metrics = classification_metrics(y, pred)
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertTrue(np.isnan(metrics["ordinal_mae"]))
        self.assertTrue(np.isnan(metrics["qwk"]))
        summary, per_class, confusion = _metric_tables(y, {"model": pred})
        self.assertEqual(int(summary.loc[0, "uncovered_predictions"]), 1)
        self.assertEqual(int(confusion["predicted_uncovered"].sum()), 1)
        self.assertEqual(len(per_class), 3)


if __name__ == "__main__":
    unittest.main()
