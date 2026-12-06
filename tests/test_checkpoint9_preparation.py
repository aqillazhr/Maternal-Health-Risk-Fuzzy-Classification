"""Tests for the no-test-data Checkpoint 9 preparation helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.checkpoint9_preparation import (  # noqa: E402
    ALL_FEATURES,
    TARGET,
    _baseline_candidates,
    _ordinal_labels,
    derive_s1_parameters,
    validate_input_frames,
)
from src.mamdani import FEATURES, TERMS  # noqa: E402


class Checkpoint9PreparationTests(unittest.TestCase):
    def test_s1_quantile_centers_and_group_standard_deviations(self) -> None:
        n = 90  # deterministic sample with all three labels
        frame = pd.DataFrame({feature: np.arange(n, dtype=float) + index for index, feature in enumerate(ALL_FEATURES)})
        frame[TARGET] = np.resize(np.array(["low risk", "mid risk", "high risk"]), n)
        config, table = derive_s1_parameters(frame)
        for feature_index, feature in enumerate(FEATURES):
            values = frame[feature]
            expected_centers = [values.quantile(q, interpolation="linear") for q in (1 / 6, 0.5, 5 / 6)]
            q1, q2 = values.quantile(1 / 3), values.quantile(2 / 3)
            groups = [values[values <= q1], values[(values > q1) & (values <= q2)], values[values > q2]]
            expected_sigmas = [group.std(ddof=1) for group in groups]
            np.testing.assert_allclose(config.centers[feature_index], expected_centers)
            np.testing.assert_allclose(config.sigmas[feature_index], expected_sigmas)
            self.assertTrue(np.all(np.diff(config.centers[feature_index]) > 0))
            self.assertTrue(np.all(config.sigmas[feature_index] > 0))
        self.assertEqual(len(table), 12)
        self.assertFalse(table["is_clinical_threshold"].any())

    def test_label_mapping_is_case_insensitive_without_changing_source(self) -> None:
        labels = np.array(["low risk", "Mid Risk", "HIGH RISK"])
        before = labels.copy()
        np.testing.assert_array_equal(_ordinal_labels(labels), [0, 1, 2])
        np.testing.assert_array_equal(labels, before)

    def test_input_validation_rejects_identity_columns(self) -> None:
        frame = pd.DataFrame({feature: np.arange(30, dtype=float) for feature in ALL_FEATURES})
        frame[TARGET] = np.resize(["low risk", "mid risk", "high risk"], 30)
        validate_input_frames(frame, frame.copy())
        bad = frame.assign(Name="private")
        with self.assertRaisesRegex(ValueError, "identity columns"):
            validate_input_frames(bad, frame)

    def test_baseline_grid_is_fixed_and_reproducible(self) -> None:
        candidates = _baseline_candidates()
        self.assertEqual(sum(model == "LogisticRegression" for model, _, _ in candidates), 3)
        self.assertEqual(sum(model == "DecisionTree" for model, _, _ in candidates), 9)
        self.assertEqual(sum(model == "RandomForest" for model, _, _ in candidates), 6)
        self.assertTrue(all(params.get("random_state") == 42 for model, params, _ in candidates if model != "LogisticRegression"))
        self.assertTrue(all(params.get("solver") == "lbfgs" for model, params, _ in candidates if model == "LogisticRegression"))
        self.assertEqual(TERMS, ("Low", "Medium", "High"))


if __name__ == "__main__":
    unittest.main()
