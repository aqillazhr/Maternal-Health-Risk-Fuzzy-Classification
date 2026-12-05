"""Unit and regression tests for Checkpoint 7 Mamdani inference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mamdani import (  # noqa: E402
    FEATURES,
    MamdaniInference,
    GaussianConfig,
    fuzzy_and,
    fuzzy_or,
    gaussian_memberships,
    load_rules_yaml,
)


class MamdaniUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rules = load_rules_yaml(ROOT / "configs" / "rules.yaml")
        params = pd.read_csv(ROOT / "outputs" / "tables" / "checkpoint_6_gaussian_parameters_representative.csv")
        cls.centers = np.vstack(
            [
                params.loc[params.feature.eq(feature)]
                .sort_values("cluster_rank")["center_median"]
                .to_numpy(dtype=float)
                for feature in FEATURES
            ]
        )
        cls.sigmas = np.vstack(
            [
                params.loc[params.feature.eq(feature)]
                .sort_values("cluster_rank")["sigma_median"]
                .to_numpy(dtype=float)
                for feature in FEATURES
            ]
        )
        train = pd.read_csv(
            ROOT / "dataset" / "processed" / "splits" / "train_fit.csv",
            usecols=list(FEATURES),
        )
        cls.X = train.loc[:, FEATURES].to_numpy(dtype=float)
        cls.engine = MamdaniInference(
            GaussianConfig(cls.centers, cls.sigmas),
            cls.rules,
            training_min=cls.X.min(axis=0),
            training_max=cls.X.max(axis=0),
            output_points=201,
            batch_size=128,
        )

    def test_gaussian_membership(self) -> None:
        values = np.array([[0.0]])
        membership = gaussian_memberships(values, np.array([[0.0, 1.0, 2.0]]), np.array([[2.0, 2.0, 2.0]]))
        np.testing.assert_allclose(membership[0, 0, 0], 1.0)
        np.testing.assert_allclose(membership[0, 0, 1], np.exp(-0.125))
        np.testing.assert_allclose(membership[0, 0, 2], np.exp(-0.5))

    def test_or_and_operators(self) -> None:
        np.testing.assert_array_equal(fuzzy_or(np.array([0.2, 0.8]), np.array([0.5, 0.1])), [0.5, 0.8])
        np.testing.assert_array_equal(fuzzy_and(np.array([0.2, 0.8]), np.array([0.5, 0.1])), [0.2, 0.1])

    def test_rule_base_and_activation(self) -> None:
        self.assertEqual(len(self.rules), 9)
        self.assertEqual(
            [rule.rule_id for rule in self.rules],
            ["G-L1", "G-L2", "G-L3", "G-M1", "G-M2", "G-M3", "G-H1", "G-H2", "G-H3"],
        )
        self.assertEqual({rule.consequent for rule in self.rules}, {"Low Risk", "Mid Risk", "High Risk"})
        sample = np.array([self.centers[0, 2], self.centers[1, 1], self.centers[2, 2], self.centers[3, 1]])
        result = self.engine.infer(sample)
        self.assertEqual(result.rule_firing.shape, (1, 9))
        self.assertTrue(np.isfinite(result.rule_firing).all())
        self.assertAlmostEqual(result.rule_firing[0, 3], 1.0, places=12)
        self.assertFalse(result.uncovered[0])

    def test_implication_aggregation_and_centroid(self) -> None:
        firing = np.zeros(9, dtype=float)
        firing[0] = 1.0  # clip only the Low Risk output set at full height
        result = self.engine.aggregate_rule_firing(firing, include_curve=True)
        self.assertEqual(result["aggregate_curve"].shape, (1, 201))
        np.testing.assert_allclose(result["class_strength"], [[1.0, 0.0, 0.0]])
        self.assertAlmostEqual(result["output_area"][0], 35.0, places=10)
        self.assertAlmostEqual(result["centroid"][0], 18.5714285714, delta=0.02)

    def test_invalid_input_and_uncovered_are_distinguished(self) -> None:
        invalid = self.engine.infer(np.array([[np.nan, 80.0, 25.0, 21.0]]))
        self.assertFalse(invalid.input_valid[0])
        self.assertTrue(invalid.uncovered[0])
        self.assertEqual(invalid.uncovered_reason[0], "invalid_input")
        self.assertEqual(invalid.risk_class[0], "UNCOVERED")

        extreme = self.engine.infer(np.array([[1e50, 1e50, 1e50, 1e50]]))
        self.assertTrue(extreme.input_valid[0])
        self.assertTrue(extreme.out_of_domain[0])
        self.assertTrue(extreme.uncovered[0])
        self.assertEqual(extreme.uncovered_reason[0], "no_positive_finite_rule_firing")

    def test_out_of_domain_with_positive_firing_is_still_inferred(self) -> None:
        sample = self.X[0].copy()
        sample[0] = self.engine.training_min[0] - 0.1
        result = self.engine.infer(sample)
        self.assertTrue(result.out_of_domain[0])
        self.assertFalse(result.uncovered[0])
        self.assertTrue(np.isfinite(result.centroid[0]))

    def test_checkpoint7_numerical_audit_regression(self) -> None:
        result = self.engine.infer(self.X)
        self.assertEqual(len(self.X), 3877)
        self.assertEqual(int(result.uncovered.sum()), 0)
        self.assertEqual(int(result.input_valid.sum()), 3877)
        self.assertEqual(int(result.small_area_warning.sum()), 1)
        self.assertAlmostEqual(float(result.max_rule_firing.mean()), 0.2583050383, delta=1e-9)
        self.assertAlmostEqual(float(np.median(result.max_rule_firing)), 0.1843844093, delta=1e-9)
        self.assertEqual(int(result.low_activation.sum()), 1666)
        counts = {label: int(np.sum(result.risk_class == label)) for label in ("Low Risk", "Mid Risk", "High Risk")}
        self.assertEqual(counts, {"Low Risk": 2209, "Mid Risk": 1004, "High Risk": 664})
        self.assertAlmostEqual(float(result.centroid.mean()), 38.6928434362, delta=1e-8)


if __name__ == "__main__":
    unittest.main()
