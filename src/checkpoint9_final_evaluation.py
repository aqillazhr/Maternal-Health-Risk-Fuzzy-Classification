"""One-pass final test evaluation for the locked Checkpoint 9 models.

The preflight audit runs before the test CSV is read. No selection or fitting is
performed on validation/test; baseline estimators are refit on train_fit only.
No per-observation test predictions are persisted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.checkpoint9_preparation import (
    ALL_FEATURES,
    CLASS_TO_ORDINAL,
    ORDINAL_LABELS,
    TARGET,
    _ordinal_labels,
    derive_s1_parameters,
    load_s2_parameters,
    load_s3_parameters,
    validate_input_frames,
    verify_s3_seed42_selected,
)
from src.mamdani import FEATURES, GaussianConfig, MamdaniInference, load_rules_yaml


MODEL_ORDER = (
    "Mamdani_S1_empirical",
    "Mamdani_S2_FCM_Checkpoint6",
    "Mamdani_S3_seed_11",
    "Mamdani_S3_seed_21",
    "Mamdani_S3_seed_42",
    "Mamdani_S3_seed_73",
    "Mamdani_S3_seed_101",
    "LogisticRegression_4_features",
    "DecisionTree_4_features",
    "RandomForest_4_features",
    "LogisticRegression_8_features",
    "DecisionTree_8_features",
    "RandomForest_8_features",
)
MAMDANI_MODEL_NAMES = MODEL_ORDER[:7]
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class FinalEvaluationPaths:
    train_fit: Path
    validation: Path
    test: Path
    selected_configs: Path
    s1_parameters: Path
    s2_parameters: Path
    s3_parameters_by_seed: Path
    s3_selected_parameters: Path
    rules: Path
    preparation_report: Path
    tables: Path
    figures: Path
    final_report: Path

    @classmethod
    def from_root(cls, root: Path) -> "FinalEvaluationPaths":
        return cls(
            train_fit=root / "dataset/processed/splits/train_fit.csv",
            validation=root / "dataset/processed/splits/val.csv",
            test=root / "dataset/processed/splits/test.csv",
            selected_configs=root / "outputs/tables/checkpoint_9_selected_configurations.json",
            s1_parameters=root / "outputs/tables/checkpoint_9_s1_empirical_parameters.csv",
            s2_parameters=root / "outputs/tables/checkpoint_6_gaussian_parameters_representative.csv",
            s3_parameters_by_seed=root / "outputs/tables/checkpoint_8_pso_parameters_by_seed.csv",
            s3_selected_parameters=root / "outputs/tables/checkpoint_8_pso_selected_parameters.csv",
            rules=root / "configs/rules.yaml",
            preparation_report=root / "docs/checkpoints/checkpoint_9_evaluation_preparation.md",
            tables=root / "outputs/tables",
            figures=root / "outputs/figures",
            final_report=root / "docs/checkpoints/checkpoint_9_final_evaluation.md",
        )


def audit_final_readiness(root: Path) -> dict[str, Any]:
    """Audit every locked input before any read of the test file content."""
    paths = FinalEvaluationPaths.from_root(root)
    required = (
        paths.train_fit,
        paths.validation,
        paths.selected_configs,
        paths.s1_parameters,
        paths.s2_parameters,
        paths.s3_parameters_by_seed,
        paths.s3_selected_parameters,
        paths.rules,
        paths.preparation_report,
    )
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"final evaluation preflight missing required inputs: {missing}")
    if not paths.test.is_file():
        raise FileNotFoundError("test split file is missing; stopping before test data read")

    selected = json.loads(paths.selected_configs.read_text(encoding="utf-8"))
    expected_pairs = {
        (scope, model)
        for scope in ("mamdani_4_features", "all_8_features")
        for model in ("LogisticRegression", "DecisionTree", "RandomForest")
    }
    actual_pairs = {(entry["scope"], entry["model"]) for entry in selected.get("baselines", [])}
    if len(selected.get("baselines", [])) != 6 or actual_pairs != expected_pairs:
        raise ValueError("selected baseline configuration artifact is incomplete or has unexpected scope")
    for entry in selected["baselines"]:
        expected_features = list(FEATURES) if entry["scope"] == "mamdani_4_features" else list(ALL_FEATURES)
        if entry.get("features") != expected_features:
            raise ValueError(f"selected feature scope does not match configuration for {entry['model']}")

    train_fit = pd.read_csv(paths.train_fit)
    validation = pd.read_csv(paths.validation)
    validate_input_frames(train_fit, validation)
    recomputed_s1, _ = derive_s1_parameters(train_fit)
    saved_s1 = pd.read_csv(paths.s1_parameters)
    s1_centers, s1_sigmas = _arrays_from_parameters(saved_s1, center_col="center", sigma_col="sigma")
    np.testing.assert_allclose(s1_centers, recomputed_s1.centers, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(s1_sigmas, recomputed_s1.sigmas, rtol=0.0, atol=1e-12)
    s2 = load_s2_parameters(paths.s2_parameters)
    s3 = load_s3_parameters(paths.s3_parameters_by_seed)
    verify_s3_seed42_selected(paths.s3_parameters_by_seed, paths.s3_selected_parameters)
    rules = load_rules_yaml(paths.rules)
    if len(rules) != 9 or [rule.rule_id for rule in rules] != [
        "G-L1", "G-L2", "G-L3", "G-M1", "G-M2", "G-M3", "G-H1", "G-H2", "G-H3"
    ]:
        raise ValueError("approved nine-rule Mamdani configuration is unavailable or changed")
    if s2.centers.shape != (4, 3) or set(s3) != {11, 21, 42, 73, 101}:
        raise ValueError("S2/S3 Gaussian artifacts do not match the frozen specifications")
    expected_mamdani = {
        "S1_empirical", "S2_FCM_Checkpoint6",
        "S3_PSO_seed_11", "S3_PSO_seed_21", "S3_PSO_seed_42",
        "S3_PSO_seed_73", "S3_PSO_seed_101",
    }
    actual_mamdani = set(selected.get("mamdani", {}).get("S3_PSO_seeds", []))
    if actual_mamdani != {11, 21, 42, 73, 101} or selected["mamdani"].get("S3_validation_selected_seed") != 42:
        raise ValueError("Mamdani S3 seed selection metadata is incomplete or inconsistent")

    return {
        "ready": True,
        "test_file_exists_but_contents_not_read_during_audit": True,
        "baseline_configurations": len(actual_pairs),
        "mamdani_configurations": len(expected_mamdani),
        "s3_seeds": [11, 21, 42, 73, 101],
        "seed_42_matches_selected_artifact": True,
        "rules": [rule.rule_id for rule in rules],
        "s1_parameters_match_recomputation": True,
        "baseline_estimators_persisted": False,
        "baseline_refit_source": "train_fit",
    }


def _arrays_from_parameters(
    table: pd.DataFrame,
    *,
    center_col: str,
    sigma_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    centers = np.empty((len(FEATURES), 3), dtype=float)
    sigmas = np.empty_like(centers)
    term_rank = {"Low": 0, "Medium": 1, "High": 2}
    for feature_index, feature in enumerate(FEATURES):
        rows = table.loc[table["feature"].eq(feature)].copy()
        rows["_rank"] = rows["term"].map(term_rank) if "term" in rows else rows["cluster_rank"] - 1
        rows = rows.sort_values("_rank")
        if len(rows) != 3:
            raise ValueError(f"expected three Gaussian terms for {feature}; got {len(rows)}")
        centers[feature_index] = rows[center_col].to_numpy(dtype=float)
        sigmas[feature_index] = rows[sigma_col].to_numpy(dtype=float)
    return centers, sigmas


def _ordinal_predictions(values: Iterable[Any]) -> np.ndarray:
    result: list[int] = []
    for value in values:
        normalized = str(value).strip().lower()
        if normalized in CLASS_TO_ORDINAL:
            result.append(CLASS_TO_ORDINAL[normalized])
        elif normalized == "uncovered":
            result.append(-1)
        else:
            raise ValueError(f"unknown predicted class: {value!r}")
    return np.asarray(result, dtype=np.int64)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute metrics without dropping uncovered predictions.

    Accuracy and class PR/F1 count uncovered outputs as errors. Ordinal MAE and
    QWK are undefined if an output has no ordinal class, so they are NaN then.
    """
    truth = np.asarray(y_true, dtype=np.int64)
    predicted = np.asarray(y_pred, dtype=np.int64)
    if truth.ndim != 1 or predicted.shape != truth.shape or not np.isin(truth, [0, 1, 2]).all():
        raise ValueError("truth/prediction arrays must be aligned 1D ordinal labels")
    precision, recall, _, _ = precision_recall_fscore_support(
        truth, predicted, labels=[0, 1, 2], zero_division=0
    )
    valid_pred = np.isin(predicted, [0, 1, 2])
    ordinal_mae = float(np.mean(np.abs(truth[valid_pred] - predicted[valid_pred]))) if valid_pred.all() else float("nan")
    qwk = (
        float(cohen_kappa_score(truth, predicted, labels=[0, 1, 2], weights="quadratic"))
        if valid_pred.all()
        else float("nan")
    )
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
        "ordinal_mae": ordinal_mae,
        "qwk": qwk,
    }
    for index, name in enumerate(("low", "mid", "high")):
        metrics[f"precision_{name}"] = float(precision[index])
        metrics[f"recall_{name}"] = float(recall[index])
    return metrics


def stratified_bootstrap_indices(
    y_true: np.ndarray,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Generate reusable, class-stratified test indices for paired bootstrap."""
    truth = np.asarray(y_true, dtype=np.int64)
    if truth.ndim != 1 or not np.isin(truth, [0, 1, 2]).all():
        raise ValueError("bootstrap labels must be a 1D vector of ordinal classes 0, 1, 2")
    if n_replicates < 1 or set(np.unique(truth)) != {0, 1, 2}:
        raise ValueError("stratified bootstrap requires positive replicates and all three classes")
    rng = np.random.default_rng(seed)
    class_indices = [np.flatnonzero(truth == label) for label in (0, 1, 2)]
    result = np.empty((n_replicates, len(truth)), dtype=np.int64)
    for b in range(n_replicates):
        sampled = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in class_indices]
        )
        result[b] = rng.permutation(sampled)
    return result


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    indices: np.ndarray,
) -> pd.DataFrame:
    """Percentile 95% CIs using identical stratified resamples for each model."""
    truth = np.asarray(y_true, dtype=np.int64)
    metric_names = (
        "accuracy", "macro_f1", "ordinal_mae", "qwk",
        "precision_low", "recall_low", "precision_mid", "recall_mid",
        "precision_high", "recall_high",
    )
    rows: list[dict[str, Any]] = []
    for model_name, y_pred in predictions.items():
        predicted = np.asarray(y_pred, dtype=np.int64)
        if predicted.shape != truth.shape:
            raise ValueError(f"{model_name}: prediction length does not match test labels")
        distributions: dict[str, list[float]] = {name: [] for name in metric_names}
        for sample_indices in indices:
            metrics = classification_metrics(truth[sample_indices], predicted[sample_indices])
            for name in metric_names:
                value = metrics[name]
                if np.isfinite(value):
                    distributions[name].append(float(value))
        for name in metric_names:
            values = np.asarray(distributions[name], dtype=float)
            rows.append(
                {
                    "model": model_name,
                    "metric": name,
                    "ci_level": 0.95,
                    "lower_percentile_2_5": float(np.quantile(values, 0.025)) if len(values) else np.nan,
                    "upper_percentile_97_5": float(np.quantile(values, 0.975)) if len(values) else np.nan,
                    "valid_replicates": int(len(values)),
                    "total_replicates": int(len(indices)),
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "paired_indices_shared_across_models": True,
                }
            )
    return pd.DataFrame(rows)


def _baseline_estimator(model_name: str, params: dict[str, Any]) -> Any:
    if model_name == "LogisticRegression":
        return Pipeline(
            [("standard_scaler", StandardScaler()), ("classifier", LogisticRegression(**params))]
        )
    if model_name == "DecisionTree":
        return DecisionTreeClassifier(**params)
    if model_name == "RandomForest":
        return RandomForestClassifier(**params)
    raise ValueError(f"unknown locked baseline model {model_name}")


def _predict_baselines(
    train_fit: pd.DataFrame,
    test: pd.DataFrame,
    selected_configs: dict[str, Any],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    y_train = _ordinal_labels(train_fit[TARGET])
    x_train: dict[str, np.ndarray] = {
        "mamdani_4_features": train_fit.loc[:, FEATURES].to_numpy(dtype=float),
        "all_8_features": train_fit.loc[:, ALL_FEATURES].to_numpy(dtype=float),
    }
    x_test: dict[str, np.ndarray] = {
        "mamdani_4_features": test.loc[:, FEATURES].to_numpy(dtype=float),
        "all_8_features": test.loc[:, ALL_FEATURES].to_numpy(dtype=float),
    }
    predictions: dict[str, np.ndarray] = {}
    records: list[dict[str, Any]] = []
    for config in selected_configs["baselines"]:
        estimator = _baseline_estimator(config["model"], config["hyperparameters"])
        scope = config["scope"]
        estimator.fit(x_train[scope], y_train)
        prediction = np.asarray(estimator.predict(x_test[scope]), dtype=np.int64)
        model_name = f"{config['model']}_{4 if scope == 'mamdani_4_features' else 8}_features"
        predictions[model_name] = prediction
        records.append(
            {
                "model": model_name,
                "source": "checkpoint_9_selected_configurations.json",
                "hyperparameters": config["hyperparameters"],
                "fit_rows": int(len(train_fit)),
                "fit_partition": "train_fit",
                "scaler_fit_partition": "train_fit" if config["model"] == "LogisticRegression" else "not_applicable",
            }
        )
    return predictions, records


def _predict_mamdani(
    root: Path,
    train_fit: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, np.ndarray]]:
    paths = FinalEvaluationPaths.from_root(root)
    train_values = train_fit.loc[:, FEATURES].to_numpy(dtype=float)
    test_values = test.loc[:, FEATURES].to_numpy(dtype=float)
    train_min, train_max = train_values.min(axis=0), train_values.max(axis=0)
    s1_table = pd.read_csv(paths.s1_parameters)
    s1_centers, s1_sigmas = _arrays_from_parameters(s1_table, center_col="center", sigma_col="sigma")
    configs: dict[str, GaussianConfig] = {
        "Mamdani_S1_empirical": GaussianConfig(s1_centers, s1_sigmas),
        "Mamdani_S2_FCM_Checkpoint6": load_s2_parameters(paths.s2_parameters),
    }
    configs.update(
        {
            f"Mamdani_S3_seed_{seed}": config
            for seed, config in load_s3_parameters(paths.s3_parameters_by_seed).items()
        }
    )
    rules = load_rules_yaml(paths.rules)
    predictions: dict[str, np.ndarray] = {}
    diagnostic_rows: list[dict[str, Any]] = []
    detail: dict[str, np.ndarray] = {}
    for model_name in MAMDANI_MODEL_NAMES:
        engine = MamdaniInference(
            configs[model_name],
            rules=rules,
            training_min=train_min,
            training_max=train_max,
            output_points=201,
            batch_size=128,
        )
        result = engine.infer(test_values)
        predictions[model_name] = _ordinal_predictions(result.risk_class)
        detail[model_name] = result.centroid
        finite_firing = result.max_rule_firing[np.isfinite(result.max_rule_firing)]
        finite_area = result.output_area[np.isfinite(result.output_area)]
        diagnostic_rows.append(
            {
                "model": model_name,
                "test_rows": int(len(test)),
                "out_of_domain_count": int(result.out_of_domain.sum()),
                "maximum_rule_firing_mean": float(np.mean(finite_firing)) if len(finite_firing) else np.nan,
                "maximum_rule_firing_median": float(np.median(finite_firing)) if len(finite_firing) else np.nan,
                "maximum_rule_firing_min": float(np.min(finite_firing)) if len(finite_firing) else np.nan,
                "maximum_rule_firing_max": float(np.max(finite_firing)) if len(finite_firing) else np.nan,
                "low_activation_count_lt_0_1": int(result.low_activation.sum()),
                "aggregate_area_mean": float(np.mean(finite_area)) if len(finite_area) else np.nan,
                "aggregate_area_min": float(np.min(finite_area)) if len(finite_area) else np.nan,
                "aggregate_area_max": float(np.max(finite_area)) if len(finite_area) else np.nan,
                "small_area_warning_count": int(result.small_area_warning.sum()),
                "centroid_invalid_count": int((~np.isfinite(result.centroid)).sum()),
                "uncovered_count": int(result.uncovered.sum()),
                "uncovered_reasons": json.dumps(
                    {str(key): int(value) for key, value in zip(*np.unique(result.uncovered_reason[result.uncovered], return_counts=True))},
                    sort_keys=True,
                ),
            }
        )
    return predictions, pd.DataFrame(diagnostic_rows), detail


def _metric_tables(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    pred_class_names = (*ORDINAL_LABELS, "UNCOVERED")
    for model_name, y_pred in predictions.items():
        metrics = classification_metrics(y_true, y_pred)
        summary_rows.append({"model": model_name, "n_test": int(len(y_true)), **metrics, "uncovered_predictions": int((y_pred < 0).sum())})
        precision, recall, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
        for index, label in enumerate(ORDINAL_LABELS):
            class_rows.append(
                {
                    "model": model_name,
                    "class": label,
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                }
            )
        matrix = np.zeros((3, 4), dtype=np.int64)
        for actual in range(3):
            for predicted in range(3):
                matrix[actual, predicted] = int(np.sum((y_true == actual) & (y_pred == predicted)))
            matrix[actual, 3] = int(np.sum((y_true == actual) & (y_pred == -1)))
        for actual_index, actual_name in enumerate(ORDINAL_LABELS):
            row = {"model": model_name, "actual_class": actual_name}
            row.update({f"predicted_{pred_class_names[j].replace(' ', '_').lower()}": int(matrix[actual_index, j]) for j in range(4)})
            confusion_rows.append(row)
    return pd.DataFrame(summary_rows), pd.DataFrame(class_rows), pd.DataFrame(confusion_rows)


def _s3_seed_summary(summary: pd.DataFrame) -> pd.DataFrame:
    seed_rows = summary.loc[summary["model"].str.startswith("Mamdani_S3_seed_")].copy()
    metrics = ["accuracy", "macro_f1", "ordinal_mae", "qwk"]
    rows = seed_rows[["model", "accuracy", "macro_f1", "ordinal_mae", "qwk"]].to_dict("records")
    for statistic, method in (("mean_5_seeds", "mean"), ("sd_5_seeds", "std")):
        record: dict[str, Any] = {"model": f"Mamdani_S3_{statistic}"}
        for metric in metrics:
            record[metric] = float(getattr(seed_rows[metric], method)(ddof=1)) if method == "std" else float(getattr(seed_rows[metric], method)())
        rows.append(record)
    return pd.DataFrame(rows)


def _comparison_deltas(summary: pd.DataFrame) -> pd.DataFrame:
    by_name = summary.set_index("model")
    comparisons: list[tuple[str, str, str]] = [
        ("S1_vs_S2", "Mamdani_S1_empirical", "Mamdani_S2_FCM_Checkpoint6"),
        ("S3_seed42_vs_S2", "Mamdani_S3_seed_42", "Mamdani_S2_FCM_Checkpoint6"),
    ]
    for model in ("LogisticRegression", "DecisionTree", "RandomForest"):
        comparisons.append((f"{model}_8f_vs_4f", f"{model}_8_features", f"{model}_4_features"))
    rows = []
    for comparison, left, right in comparisons:
        rows.append(
            {
                "comparison": comparison,
                "left_model": left,
                "right_model": right,
                "accuracy_delta_left_minus_right": float(by_name.loc[left, "accuracy"] - by_name.loc[right, "accuracy"]),
                "macro_f1_delta_left_minus_right": float(by_name.loc[left, "macro_f1"] - by_name.loc[right, "macro_f1"]),
                "ordinal_mae_delta_left_minus_right": float(by_name.loc[left, "ordinal_mae"] - by_name.loc[right, "ordinal_mae"]),
                "qwk_delta_left_minus_right": float(by_name.loc[left, "qwk"] - by_name.loc[right, "qwk"]),
            }
        )
    return pd.DataFrame(rows)


def _save_figures(
    figures_dir: Path,
    summary: pd.DataFrame,
    confusion: pd.DataFrame,
    bootstrap: pd.DataFrame,
    s3_summary: pd.DataFrame,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    sns.set_theme(style="whitegrid")

    model_order = [model for model in MODEL_ORDER if model in set(summary["model"])]
    confusion_matrix_path = figures_dir / "checkpoint_9_confusion_matrices.png"
    fig, axes = plt.subplots(4, 4, figsize=(20, 17))
    for axis, model in zip(axes.flat, model_order):
        rows = confusion.loc[confusion["model"].eq(model)].set_index("actual_class")
        columns = ["predicted_low_risk", "predicted_mid_risk", "predicted_high_risk", "predicted_uncovered"]
        matrix = rows.loc[list(ORDINAL_LABELS), columns].to_numpy(dtype=int)
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Low", "Mid", "High", "Uncovered"],
            yticklabels=["Low", "Mid", "High"],
            ax=axis,
        )
        axis.set_title(model.replace("_", " "))
        axis.set_xlabel("Prediksi")
        axis.set_ylabel("Aktual")
    for axis in axes.flat[len(model_order):]:
        axis.axis("off")
    fig.suptitle("Confusion Matrix — Evaluasi Final Test", fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(confusion_matrix_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs.append(confusion_matrix_path)

    score_path = figures_dir / "checkpoint_9_accuracy_macro_f1.png"
    plot_data = summary.melt(id_vars="model", value_vars=["accuracy", "macro_f1"], var_name="metrik", value_name="skor")
    fig, ax = plt.subplots(figsize=(16, 7))
    sns.barplot(data=plot_data, x="model", y="skor", hue="metrik", order=model_order, ax=ax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
    ax.set_ylabel("Skor")
    ax.set_title("Accuracy dan Macro-F1 pada Test")
    ax.tick_params(axis="x", rotation=65)
    fig.tight_layout()
    fig.savefig(score_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs.append(score_path)

    mae_path = figures_dir / "checkpoint_9_ordinal_mae.png"
    fig, ax = plt.subplots(figsize=(15, 6))
    sns.barplot(data=summary, x="model", y="ordinal_mae", order=model_order, color="#4C78A8", ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("Ordinal MAE (kelas)")
    ax.set_title("Ordinal MAE pada Test (lebih rendah lebih baik)")
    ax.tick_params(axis="x", rotation=65)
    fig.tight_layout()
    fig.savefig(mae_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs.append(mae_path)

    ci_path = figures_dir / "checkpoint_9_bootstrap_confidence_intervals.png"
    primary = bootstrap.loc[bootstrap["metric"].isin(["accuracy", "macro_f1"])].copy()
    primary["model"] = pd.Categorical(primary["model"], categories=model_order, ordered=True)
    primary = primary.sort_values(["metric", "model"])
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=True)
    for axis, metric in zip(axes, ("accuracy", "macro_f1")):
        data = primary.loc[primary["metric"].eq(metric)]
        y = np.arange(len(data))
        center = (data["lower_percentile_2_5"].to_numpy() + data["upper_percentile_97_5"].to_numpy()) / 2
        err = np.vstack(
            [center - data["lower_percentile_2_5"].to_numpy(), data["upper_percentile_97_5"].to_numpy() - center]
        )
        axis.errorbar(center, y, xerr=err, fmt="o", capsize=3)
        axis.set_yticks(y, data["model"].astype(str))
        axis.set_xlim(0, 1)
        axis.set_title(metric.replace("_", " ").title())
        axis.set_xlabel("Bootstrap percentile CI 95%")
        axis.grid(axis="x", alpha=0.3)
    fig.suptitle("Paired Stratified Bootstrap Confidence Intervals")
    fig.tight_layout()
    fig.savefig(ci_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs.append(ci_path)

    s3_path = figures_dir / "checkpoint_9_s3_seed_comparison.png"
    seeds = s3_summary.loc[s3_summary["model"].str.match(r"Mamdani_S3_seed_\d+")].copy()
    seeds["seed"] = seeds["model"].str.extract(r"(\d+)$").astype(int)
    seeds = seeds.sort_values("seed")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.barplot(data=seeds, x="seed", y="macro_f1", color="#59A14F", ax=axes[0])
    axes[0].axhline(float(seeds["macro_f1"].mean()), color="black", linestyle="--", label="Mean 5 seed")
    axes[0].set_title("S3 — Macro-F1")
    axes[0].set_xlabel("Seed")
    axes[0].legend()
    sns.barplot(data=seeds, x="seed", y="ordinal_mae", color="#E15759", ax=axes[1])
    axes[1].axhline(float(seeds["ordinal_mae"].mean()), color="black", linestyle="--", label="Mean 5 seed")
    axes[1].set_title("S3 — Ordinal MAE")
    axes[1].set_xlabel("Seed")
    axes[1].legend()
    fig.suptitle("Stabilitas antar-seed PSO pada Test")
    fig.tight_layout()
    fig.savefig(s3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs.append(s3_path)
    return outputs


def _table(frame: pd.DataFrame, columns: list[str] | None = None, digits: int = 4) -> str:
    view = frame.loc[:, columns].copy() if columns else frame.copy()
    for column in view.select_dtypes(include=["number"]).columns:
        view[column] = view[column].map(lambda value: "NaN" if pd.isna(value) else f"{value:.{digits}f}")
    headers = [str(column) for column in view.columns]
    rows = [[str(value) for value in row] for row in view.itertuples(index=False, name=None)]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def write_final_report(
    path: Path,
    summary: pd.DataFrame,
    per_class: pd.DataFrame,
    confusion: pd.DataFrame,
    bootstrap: pd.DataFrame,
    diagnostics: pd.DataFrame,
    s3_summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    test_rows: int,
) -> None:
    ci_primary = bootstrap.loc[bootstrap["metric"].isin(["accuracy", "macro_f1", "ordinal_mae", "qwk"])].copy()
    confusion_display = confusion.rename(
        columns={
            "predicted_low_risk": "pred_low",
            "predicted_mid_risk": "pred_mid",
            "predicted_high_risk": "pred_high",
            "predicted_uncovered": "pred_uncovered",
        }
    )
    s3_stats = s3_summary.loc[
        s3_summary["model"].str.contains("seed_|mean_5_seeds|sd_5_seeds", regex=True)
    ].copy()
    by_model = summary.set_index("model")
    s1 = by_model.loc["Mamdani_S1_empirical"]
    s2 = by_model.loc["Mamdani_S2_FCM_Checkpoint6"]
    s3_42 = by_model.loc["Mamdani_S3_seed_42"]
    s3_mean = s3_summary.loc[s3_summary["model"].eq("Mamdani_S3_mean_5_seeds")].iloc[0]
    s3_sd = s3_summary.loc[s3_summary["model"].eq("Mamdani_S3_sd_5_seeds")].iloc[0]
    rf4 = by_model.loc["RandomForest_4_features"]
    dt8 = by_model.loc["DecisionTree_8_features"]
    rf8 = by_model.loc["RandomForest_8_features"]
    recall_lookup = per_class.set_index(["model", "class"])["recall"]
    s1_low_recall = float(recall_lookup.loc[("Mamdani_S1_empirical", "low risk")])
    s2_high_recall = float(recall_lookup.loc[("Mamdani_S2_FCM_Checkpoint6", "high risk")])
    s3_high_recall = float(recall_lookup.loc[("Mamdani_S3_seed_42", "high risk")])
    rf8_high_recall = float(recall_lookup.loc[("RandomForest_8_features", "high risk")])
    s3_42_conf = confusion.loc[confusion["model"].eq("Mamdani_S3_seed_42")].set_index("actual_class")
    rf8_conf = confusion.loc[confusion["model"].eq("RandomForest_8_features")].set_index("actual_class")
    s3_mid_to_low = int(s3_42_conf.loc["mid risk", "predicted_low_risk"])
    s3_high_to_mid = int(s3_42_conf.loc["high risk", "predicted_mid_risk"])
    rf8_mid_to_low = int(rf8_conf.loc["mid risk", "predicted_low_risk"])
    rf8_high_to_mid = int(rf8_conf.loc["high risk", "predicted_mid_risk"])
    max_seed_row = s3_summary.loc[
        s3_summary["model"].str.match(r"Mamdani_S3_seed_\d+")
    ].sort_values("macro_f1", ascending=False).iloc[0]
    s3_test_rank_note = (
        f"Seed {max_seed_row['model'].rsplit('_', 1)[-1]} memiliki Macro-F1 test terbesar "
        f"({max_seed_row['macro_f1']:.4f}) di antara lima seed pada hasil ini. Ini hanya deskripsi hasil; "
        "seed 42 tetap konfigurasi yang dipilih melalui validation dan tidak diganti berdasarkan test."
    )
    interpretation = f"""### Temuan aktual

- S1 memperoleh Macro-F1 {s1['macro_f1']:.4f} dan ordinal MAE {s1['ordinal_mae']:.4f}; S2 memperoleh {s2['macro_f1']:.4f} dan {s2['ordinal_mae']:.4f}. Seed 42 S3 memperoleh {s3_42['macro_f1']:.4f} dan {s3_42['ordinal_mae']:.4f}. Mean lima seed S3 adalah Macro-F1 {s3_mean['macro_f1']:.4f} (SD {s3_sd['macro_f1']:.4f}) dan ordinal MAE {s3_mean['ordinal_mae']:.4f} (SD {s3_sd['ordinal_mae']:.4f}).
- S1 memiliki recall Low Risk {s1_low_recall:.4f}; S2 recall High Risk {s2_high_recall:.4f}; seed 42 S3 recall High Risk {s3_high_recall:.4f}. Ini menunjukkan bahwa agregat Macro-F1 perlu dibaca bersama perilaku per kelas.
- Pada seed 42 S3, {s3_mid_to_low} kelas Mid aktual diprediksi Low dan {s3_high_to_mid} kelas High diprediksi Mid. Random Forest delapan fitur mencatat {rf8['macro_f1']:.4f} Macro-F1 dan {rf8['ordinal_mae']:.4f} ordinal MAE; kesalahan Mid→Low sebanyak {rf8_mid_to_low}, High→Mid sebanyak {rf8_high_to_mid}, dengan recall High {rf8_high_recall:.4f}.
- Random Forest empat fitur memperoleh Macro-F1 {rf4['macro_f1']:.4f}; Decision Tree dan Random Forest delapan fitur memperoleh {dt8['macro_f1']:.4f} dan {rf8['macro_f1']:.4f}. Delta Macro-F1 Random Forest 8 fitur terhadap 4 fitur adalah {rf8['macro_f1'] - rf4['macro_f1']:+.4f}. Kinerja tinggi tersebut bertahan pada test split ini, tetapi belum menjelaskan mekanisme pembentukan label atau validitas klinis.
- {s3_test_rank_note}

"""
    body = f"""# Checkpoint 9 — Evaluasi Final pada Test

## Protokol

Evaluasi ini memakai {test_rows:,} baris test satu kali. Sebelum isi test dibaca, preflight memvalidasi konfigurasi baseline, S1/S2/S3, kesamaan parameter S3 seed 42 dengan artefak terpilih validation, dan rule base. Baseline yang terpilih di-fit ulang hanya pada train_fit; StandardScaler Logistic Regression berada di dalam Pipeline sehingga fit hanya pada train_fit. Validation tidak digunakan kembali. Tidak ada tuning, pemilihan model/seed, perubahan parameter, atau perubahan threshold berdasarkan test.

Urutan label metrik: Low Risk=0, Mid Risk=1, High Risk=2. Skor Mamdani tetap dipetakan dengan threshold 35/65. QWK menggunakan bobot kuadratik. Bootstrap menggunakan 2.000 replikasi stratified berdasarkan kelas aktual, seed 42, percentile 2,5–97,5%; indeks resampling yang sama digunakan untuk semua model agar perbandingan paired. CI tidak digunakan untuk memilih model.

S1 adalah baseline empiris kuantil train_fit, bukan ambang klinis. S2 menggunakan parameter FCM Checkpoint 6 tanpa perubahan. S3 mencakup kelima hasil PSO tersimpan; seed 42 ditampilkan khusus karena dipilih melalui validation. Tidak ada FCM/PSO yang diulang.

## Ringkasan seluruh 13 konfigurasi

{_table(summary, ['model','n_test','accuracy','macro_f1','ordinal_mae','qwk','uncovered_predictions'])}

## Precision dan recall per kelas

{_table(per_class, ['model','class','precision','recall'])}

## Confusion matrix

Setiap baris adalah kelas aktual; kolom prediksi mencakup `pred_uncovered` agar keluaran tidak terdefinisi tetap dihitung dan tidak dibuang.

{_table(confusion_display, ['model','actual_class','pred_low','pred_mid','pred_high','pred_uncovered'], digits=0)}

## Bootstrap CI 95% untuk metrik keseluruhan

Interval lengkap termasuk precision/recall per kelas berada di `outputs/tables/checkpoint_9_bootstrap_confidence_intervals.csv`. Kolom `valid_replicates` menunjukkan jumlah replikasi yang menghasilkan metrik finite; total yang diharapkan adalah 2.000.

{_table(ci_primary, ['model','metric','lower_percentile_2_5','upper_percentile_97_5','valid_replicates','total_replicates'])}

## Diagnostik Mamdani

Low activation (<0,1) adalah diagnostik dan bukan uncovered. Uncovered/centroid invalid dihitung secara eksplisit; luas agregat kecil dipertahankan tanpa mengubah hasil.

{_table(diagnostics)}

## Hasil lima seed S3

Seed 42 dilaporkan tersendiri sebagai pilihan validation. Mean dan SD merangkum variasi antar-seed; keduanya berbeda dari bootstrap CI.

{_table(s3_stats, ['model','accuracy','macro_f1','ordinal_mae','qwk'])}

## Perbandingan yang telah ditetapkan

Delta didefinisikan sebagai kiri dikurangi kanan. Ordinal MAE yang lebih kecil lebih baik; delta negatif berarti nilai kiri lebih rendah.

{_table(comparisons)}

## Interpretasi dan batas klaim

Bandingkan S1/S2/S3 sebagai perubahan konfigurasi membership dengan rule base dan inferensi tetap. Perbandingan S2 terhadap seed S3 menunjukkan perbedaan prediksi pada split ini, bukan bukti sebab-akibat klinis. Baseline empat fitur dibandingkan dengan baseline delapan fitur menggunakan konfigurasi yang dipilih sebelum test.

{interpretation}

Jika baseline delapan fitur tetap sangat tinggi, itu menunjukkan label pada dataset sangat dapat diprediksi oleh fitur tersebut pada test split ini. Hal tersebut sendiri tidak membuktikan kebocoran train-test dan tidak membuktikan validitas klinis; interpretasi perlu mempertimbangkan definisi label sumber dan kemungkinan hubungan konstruksi label dengan fitur. Skor bukan probabilitas atau diagnosis.

Tidak ada baris prediksi pasien yang disimpan oleh evaluasi ini. Artefak hanya berisi agregat, confusion matrix, konfigurasi, diagnostik, dan visualisasi.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def run_final_evaluation(root: Path) -> dict[str, Any]:
    """Run the locked final evaluation once after a successful preflight audit."""
    root = Path(root).resolve()
    audit = audit_final_readiness(root)
    paths = FinalEvaluationPaths.from_root(root)
    selected_configs = json.loads(paths.selected_configs.read_text(encoding="utf-8"))

    # Load only the fitting partition and the required test features/target.
    train_fit = pd.read_csv(paths.train_fit, usecols=[*ALL_FEATURES, TARGET])
    test = pd.read_csv(paths.test, usecols=[*ALL_FEATURES, TARGET])
    validate_input_frames(train_fit, test)
    y_test = _ordinal_labels(test[TARGET])

    baseline_predictions, fitted_baselines = _predict_baselines(train_fit, test, selected_configs)
    mamdani_predictions, diagnostics, _ = _predict_mamdani(root, train_fit, test)
    predictions = {**mamdani_predictions, **baseline_predictions}
    if set(predictions) != set(MODEL_ORDER) or len(predictions) != 13:
        raise AssertionError("final evaluation did not produce exactly the locked 13 configurations")

    summary, per_class, confusion = _metric_tables(y_test, predictions)
    bootstrap_indices = stratified_bootstrap_indices(y_test, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED)
    bootstrap = bootstrap_confidence_intervals(y_test, predictions, bootstrap_indices)
    s3_summary = _s3_seed_summary(summary)
    comparisons = _comparison_deltas(summary)

    paths.tables.mkdir(parents=True, exist_ok=True)
    paths.figures.mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths.tables / "checkpoint_9_final_metrics.csv", index=False)
    s3_summary.to_csv(paths.tables / "checkpoint_9_s3_seed_summary.csv", index=False)
    per_class.to_csv(paths.tables / "checkpoint_9_final_per_class_metrics.csv", index=False)
    confusion.to_csv(paths.tables / "checkpoint_9_final_confusion_matrices.csv", index=False)
    bootstrap.to_csv(paths.tables / "checkpoint_9_bootstrap_confidence_intervals.csv", index=False)
    diagnostics.to_csv(paths.tables / "checkpoint_9_final_mamdani_diagnostics.csv", index=False)
    comparisons.to_csv(paths.tables / "checkpoint_9_model_comparison_deltas.csv", index=False)
    (paths.tables / "checkpoint_9_final_fitted_baseline_configs.json").write_text(
        json.dumps(fitted_baselines, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    figures = _save_figures(paths.figures, summary, confusion, bootstrap, s3_summary)
    write_final_report(
        paths.final_report,
        summary,
        per_class,
        confusion,
        bootstrap,
        diagnostics,
        s3_summary,
        comparisons,
        len(test),
    )
    manifest = {
        "stage": "final_test_evaluation_complete",
        "test_rows": int(len(test)),
        "test_read_calls": 1,
        "models_evaluated": list(MODEL_ORDER),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_indices_shared_across_models": True,
        "test_used_for_model_selection": False,
        "fcm_or_pso_rerun": False,
        "audit": audit,
        "figures": [str(path.relative_to(root)) for path in figures],
    }
    (paths.tables / "checkpoint_9_final_evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "manifest": manifest,
        "summary": summary,
        "s3_summary": s3_summary,
        "per_class": per_class,
        "diagnostics": diagnostics,
        "report": str(paths.final_report),
        "figures": figures,
    }
