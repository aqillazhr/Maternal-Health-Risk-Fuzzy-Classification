"""Vectorized Mamdani inference engine for the Maternal Health Risk project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml


FEATURES = (
    "Diastolic Blood Pressure(mm Hg)",
    "Heart rate(bpm)",
    "Age",
    "BMI(kg/m 2)",
)
TERMS = ("Low", "Medium", "High")
OUTPUT_CLASSES = ("Low Risk", "Mid Risk", "High Risk")
CLASS_KEYS = ("low risk", "mid risk", "high risk")
DEFAULT_RULES_PATH = Path(__file__).resolve().parents[1] / "configs" / "rules.yaml"


@dataclass(frozen=True)
class GaussianConfig:
    """Input Gaussian parameters in canonical feature order and ascending rank."""

    centers: np.ndarray
    sigmas: np.ndarray
    features: tuple[str, ...] = FEATURES

    def __post_init__(self) -> None:
        centers = np.asarray(self.centers, dtype=np.float64)
        sigmas = np.asarray(self.sigmas, dtype=np.float64)
        if tuple(self.features) != FEATURES:
            raise ValueError(f"features must use canonical order: {FEATURES}")
        expected_shape = (len(FEATURES), len(TERMS))
        if centers.shape != expected_shape or sigmas.shape != expected_shape:
            raise ValueError(f"centers and sigmas must both have shape {expected_shape}")
        if not np.isfinite(centers).all():
            raise ValueError("centers must be finite")
        if not np.isfinite(sigmas).all() or np.any(sigmas <= 0):
            raise ValueError("sigmas must be finite and strictly positive")
        if np.any(np.diff(centers, axis=1) <= 0):
            raise ValueError("centers must be strictly ascending for Low/Medium/High")
        centers = centers.copy()
        sigmas = sigmas.copy()
        centers.setflags(write=False)
        sigmas.setflags(write=False)
        object.__setattr__(self, "centers", centers)
        object.__setattr__(self, "sigmas", sigmas)
        object.__setattr__(self, "features", tuple(self.features))


@dataclass(frozen=True)
class Rule:
    """A four-input rule; each antecedent entry is an OR-set of term indices."""

    rule_id: str
    antecedent: tuple[tuple[int, ...], ...]
    consequent: str
    expression: str = ""
    rationale: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if len(self.antecedent) != len(FEATURES):
            raise ValueError(f"{self.rule_id}: antecedent must cover all four features")
        if any(not terms for terms in self.antecedent):
            raise ValueError(f"{self.rule_id}: every feature needs at least one term")
        if any(any(term not in (0, 1, 2) for term in terms) for terms in self.antecedent):
            raise ValueError(f"{self.rule_id}: term indices must be 0, 1, or 2")
        if self.consequent not in OUTPUT_CLASSES:
            raise ValueError(f"{self.rule_id}: invalid consequent {self.consequent!r}")


def load_rules_yaml(path: str | Path = DEFAULT_RULES_PATH) -> tuple[Rule, ...]:
    """Load and validate the common S1/S2/S3 rule base from YAML."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if tuple(data.get("features", ())) != FEATURES:
        raise ValueError("rule config features do not match canonical model inputs")
    parsed: list[Rule] = []
    for item in data.get("rules", []):
        and_items = item.get("antecedent", {}).get("and", [])
        feature_terms: dict[str, tuple[int, ...]] = {}
        for clause in and_items:
            feature = clause.get("feature")
            if feature not in FEATURES or feature in feature_terms:
                raise ValueError(f"{item.get('id')}: invalid or duplicate feature {feature!r}")
            names = tuple(clause.get("or", ()))
            if not names or any(name not in TERMS for name in names):
                raise ValueError(f"{item.get('id')}: invalid OR term set for {feature}")
            indices = tuple(TERMS.index(name) for name in names)
            if tuple(sorted(set(indices))) != indices:
                raise ValueError(f"{item.get('id')}: OR terms must be unique and ascending")
            if any(b - a != 1 for a, b in zip(indices, indices[1:])):
                raise ValueError(f"{item.get('id')}: only adjacent terms may be OR-grouped")
            feature_terms[feature] = indices
        if tuple(feature_terms) != FEATURES:
            raise ValueError(f"{item.get('id')}: clauses must cover features in canonical order")
        parsed.append(
            Rule(
                rule_id=str(item["id"]),
                antecedent=tuple(feature_terms[feature] for feature in FEATURES),
                consequent=str(item["consequent"]),
                expression=str(item.get("expression", "")),
                rationale=str(item.get("rationale", "")),
                source=str(item.get("source", "")),
            )
        )
    if len(parsed) != 9 or len({rule.rule_id for rule in parsed}) != len(parsed):
        raise ValueError("the approved generalized configuration must contain nine unique rules")
    if {rule.consequent for rule in parsed} != set(OUTPUT_CLASSES):
        raise ValueError("all three output classes must be represented")
    return tuple(parsed)


def gaussian_memberships(
    values: np.ndarray,
    centers: np.ndarray,
    sigmas: np.ndarray,
) -> np.ndarray:
    """Return Gaussian memberships with shape (observations, features, terms)."""
    x = np.asarray(values, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2 or c.ndim != 2 or c.shape != s.shape or x.shape[1] != c.shape[0]:
        raise ValueError("values must be (n, p), centers/sigmas must be matching (p, 3)")
    valid_rows = np.isfinite(x).all(axis=1)
    result = np.full((x.shape[0], c.shape[0], c.shape[1]), np.nan, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        z = (x[valid_rows, :, None] - c[None, :, :]) / s[None, :, :]
        result[valid_rows] = np.exp(-0.5 * z * z)
    return result


def fuzzy_or(*values: np.ndarray | float) -> np.ndarray:
    """Fuzzy OR using maximum; broadcasts inputs."""
    if not values:
        raise ValueError("fuzzy_or requires at least one value")
    return np.maximum.reduce(np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in values]))


def fuzzy_and(*values: np.ndarray | float) -> np.ndarray:
    """Fuzzy AND using minimum; broadcasts inputs."""
    if not values:
        raise ValueError("fuzzy_and requires at least one value")
    return np.minimum.reduce(np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in values]))


def trapezoidal_membership(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Vectorized trapezoidal membership, including shoulder cases a=b or c=d."""
    x = np.asarray(x, dtype=np.float64)
    if not a <= b <= c <= d:
        raise ValueError("trapezoid parameters must satisfy a <= b <= c <= d")
    y = np.zeros_like(x)
    if b > a:
        rising = (x > a) & (x < b)
        y[rising] = (x[rising] - a) / (b - a)
    y[(x >= b) & (x <= c)] = 1.0
    if d > c:
        falling = (x > c) & (x < d)
        y[falling] = (d - x[falling]) / (d - c)
    return np.clip(y, 0.0, 1.0)


def triangular_membership(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Vectorized triangular membership."""
    x = np.asarray(x, dtype=np.float64)
    if not a < b < c:
        raise ValueError("triangle parameters must satisfy a < b < c")
    y = np.zeros_like(x)
    rising = (x >= a) & (x <= b)
    falling = (x >= b) & (x <= c)
    y[rising] = (x[rising] - a) / (b - a)
    y[falling] = (c - x[falling]) / (c - b)
    y[x == b] = 1.0
    return np.clip(y, 0.0, 1.0)


@dataclass
class InferenceResult:
    """Array-valued diagnostics returned by :meth:`MamdaniInference.infer`."""

    rule_firing: np.ndarray
    max_rule_firing: np.ndarray
    output_area: np.ndarray
    centroid: np.ndarray
    risk_class: np.ndarray
    uncovered: np.ndarray
    uncovered_reason: np.ndarray
    low_activation: np.ndarray
    small_area_warning: np.ndarray
    out_of_domain: np.ndarray
    input_valid: np.ndarray


class MamdaniInference:
    """Reusable vectorized Mamdani engine with configurable Gaussian inputs."""

    def __init__(
        self,
        gaussian: GaussianConfig,
        rules: Iterable[Rule] | None = None,
        training_min: np.ndarray | None = None,
        training_max: np.ndarray | None = None,
        output_points: int = 201,
        batch_size: int = 128,
        small_area_threshold: float = 1e-12,
    ) -> None:
        self.gaussian = gaussian
        self.rules = tuple(rules if rules is not None else load_rules_yaml())
        if len(self.rules) != 9 or {rule.consequent for rule in self.rules} != set(OUTPUT_CLASSES):
            raise ValueError("engine requires nine rules representing all three output classes")
        if output_points < 2 or batch_size < 1:
            raise ValueError("output_points must be >=2 and batch_size must be positive")
        if not np.isfinite(small_area_threshold) or small_area_threshold < 0:
            raise ValueError("small_area_threshold must be finite and nonnegative")
        self.output_points = int(output_points)
        self.batch_size = int(batch_size)
        self.small_area_threshold = float(small_area_threshold)
        self.universe = np.linspace(0.0, 100.0, self.output_points, dtype=np.float64)
        self.output_mfs = np.vstack(
            [
                trapezoidal_membership(self.universe, 0, 0, 20, 50),
                triangular_membership(self.universe, 20, 50, 80),
                trapezoidal_membership(self.universe, 50, 80, 100, 100),
            ]
        )
        self._rule_classes = np.array([OUTPUT_CLASSES.index(rule.consequent) for rule in self.rules])
        self.training_min = self._validate_range(training_min, "training_min")
        self.training_max = self._validate_range(training_max, "training_max")
        if self.training_min is not None and self.training_max is not None:
            if np.any(self.training_min > self.training_max):
                raise ValueError("training_min cannot exceed training_max")

    @staticmethod
    def _validate_range(values: np.ndarray | None, name: str) -> np.ndarray | None:
        if values is None:
            return None
        array = np.asarray(values, dtype=np.float64)
        if array.shape != (len(FEATURES),) or not np.isfinite(array).all():
            raise ValueError(f"{name} must be a finite vector with four entries")
        return array.copy()

    def _prepare_input(self, values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != len(FEATURES):
            raise ValueError(f"input must have shape (n, {len(FEATURES)}) in canonical feature order")
        return x

    def _firing_for_batch(self, memberships: np.ndarray) -> np.ndarray:
        n = memberships.shape[0]
        firing = np.empty((n, len(self.rules)), dtype=np.float64)
        for k, rule in enumerate(self.rules):
            per_feature = np.column_stack(
                [np.max(memberships[:, j, rule.antecedent[j]], axis=1) for j in range(len(FEATURES))]
            )
            firing[:, k] = np.min(per_feature, axis=1)
        return firing

    def _aggregate_batch(
        self,
        firing: np.ndarray,
        include_curve: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        valid_firing = np.isfinite(firing) & (firing >= 0.0)
        safe_firing = np.where(valid_firing, firing, 0.0)
        class_strength = np.zeros((firing.shape[0], len(OUTPUT_CLASSES)), dtype=np.float64)
        for class_index in range(len(OUTPUT_CLASSES)):
            mask = self._rule_classes == class_index
            if np.any(mask):
                class_strength[:, class_index] = np.max(safe_firing[:, mask], axis=1)
        clipped = np.minimum(class_strength[:, :, None], self.output_mfs[None, :, :])
        aggregate = np.max(clipped, axis=1)
        area = np.trapezoid(aggregate, self.universe, axis=1)
        moment = np.trapezoid(aggregate * self.universe[None, :], self.universe, axis=1)
        centroid = np.full(firing.shape[0], np.nan, dtype=np.float64)
        ok = np.isfinite(area) & (area > 0.0) & np.isfinite(moment)
        centroid[ok] = moment[ok] / area[ok]
        return area, centroid, class_strength, aggregate if include_curve else None

    def aggregate_rule_firing(
        self,
        firing: np.ndarray,
        include_curve: bool = False,
    ) -> dict[str, np.ndarray]:
        """Apply implication, max aggregation, output area and centroid to firing rows."""
        values = np.asarray(firing, dtype=np.float64)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != len(self.rules):
            raise ValueError(f"firing must have shape (n, {len(self.rules)})")
        area, centroid, class_strength, curve = self._aggregate_batch(values, include_curve)
        result = {
            "class_strength": class_strength,
            "output_area": area,
            "centroid": centroid,
        }
        if curve is not None:
            result["aggregate_curve"] = curve
        return result

    def infer(self, values: np.ndarray) -> InferenceResult:
        """Infer a batch of rows; output rows retain order and invalid rows are not dropped."""
        x = self._prepare_input(values)
        n = len(x)
        input_valid = np.isfinite(x).all(axis=1)
        firing = np.full((n, len(self.rules)), np.nan, dtype=np.float64)
        area = np.full(n, np.nan, dtype=np.float64)
        centroid = np.full(n, np.nan, dtype=np.float64)
        for start in range(0, n, self.batch_size):
            stop = min(start + self.batch_size, n)
            local_valid = input_valid[start:stop]
            if not np.any(local_valid):
                continue
            row_indices = np.arange(start, stop)[local_valid]
            memberships = gaussian_memberships(x[row_indices], self.gaussian.centers, self.gaussian.sigmas)
            local_firing = self._firing_for_batch(memberships)
            firing[row_indices] = local_firing
            local_area, local_centroid, _, _ = self._aggregate_batch(local_firing)
            area[row_indices] = local_area
            centroid[row_indices] = local_centroid

        finite_positive_firing = np.isfinite(firing) & (firing > 0.0)
        has_positive_firing = np.any(finite_positive_firing, axis=1)
        max_firing = np.full(n, np.nan, dtype=np.float64)
        if np.any(np.isfinite(firing)):
            max_firing[input_valid] = np.max(np.where(np.isfinite(firing[input_valid]), firing[input_valid], 0.0), axis=1)
        centroid_valid = np.isfinite(centroid)
        area_valid = np.isfinite(area) & (area > 0.0)
        uncovered = (~has_positive_firing) | (~area_valid) | (~centroid_valid)
        uncovered_reason = np.full(n, "", dtype=object)
        uncovered_reason[~input_valid] = "invalid_input"
        no_rule = input_valid & ~has_positive_firing
        uncovered_reason[no_rule] = "no_positive_finite_rule_firing"
        bad_area = input_valid & has_positive_firing & ~area_valid
        uncovered_reason[bad_area] = "nonpositive_or_nonfinite_aggregate_area"
        bad_centroid = input_valid & has_positive_firing & area_valid & ~centroid_valid
        uncovered_reason[bad_centroid] = "nonfinite_centroid"

        risk_class = np.full(n, "UNCOVERED", dtype=object)
        risk_class[~uncovered & (centroid < 35.0)] = "Low Risk"
        risk_class[~uncovered & (centroid >= 35.0) & (centroid < 65.0)] = "Mid Risk"
        risk_class[~uncovered & (centroid >= 65.0)] = "High Risk"

        if self.training_min is None or self.training_max is None:
            out_of_domain = np.zeros(n, dtype=bool)
        else:
            out_of_domain = input_valid & np.any(
                (x < self.training_min[None, :]) | (x > self.training_max[None, :]), axis=1
            )
        low_activation = input_valid & np.isfinite(max_firing) & (max_firing < 0.1)
        small_area_warning = area_valid & (area < self.small_area_threshold)
        return InferenceResult(
            rule_firing=firing,
            max_rule_firing=max_firing,
            output_area=area,
            centroid=centroid,
            risk_class=risk_class,
            uncovered=uncovered,
            uncovered_reason=uncovered_reason,
            low_activation=low_activation,
            small_area_warning=small_area_warning,
            out_of_domain=out_of_domain,
            input_valid=input_valid,
        )

    def explain(self, values: np.ndarray) -> dict[str, Any]:
        """Explain one row, including fuzzification, active rules, output curve and centroid."""
        x = self._prepare_input(values)
        if len(x) != 1:
            raise ValueError("explain accepts exactly one observation")
        valid = np.isfinite(x[0]).all()
        if not valid:
            result = self.infer(x)
            return {
                "input_valid": False,
                "uncovered": bool(result.uncovered[0]),
                "uncovered_reason": str(result.uncovered_reason[0]),
                "rule_firing": {},
                "aggregate_curve": np.full_like(self.universe, np.nan),
                "centroid": np.nan,
                "risk_class": "UNCOVERED",
            }
        memberships = gaussian_memberships(x, self.gaussian.centers, self.gaussian.sigmas)
        firing = self._firing_for_batch(memberships)
        area, centroid, _, aggregate = self._aggregate_batch(firing, include_curve=True)
        result = self.infer(x)
        return {
            "input_valid": True,
            "out_of_domain": bool(result.out_of_domain[0]),
            "memberships": {
                feature: {term: float(memberships[0, j, k]) for k, term in enumerate(TERMS)}
                for j, feature in enumerate(FEATURES)
            },
            "rule_firing": {
                rule.rule_id: {
                    "consequent": rule.consequent,
                    "strength": float(firing[0, k]),
                    "active": bool(firing[0, k] > 0.0),
                }
                for k, rule in enumerate(self.rules)
            },
            "maximum_rule_firing": float(np.max(firing[0])),
            "output_area": float(area[0]),
            "small_area_warning": bool(area[0] < self.small_area_threshold),
            "aggregate_curve": aggregate[0],
            "universe": self.universe.copy(),
            "centroid": float(centroid[0]),
            "risk_class": str(result.risk_class[0]),
            "uncovered": bool(result.uncovered[0]),
        }
