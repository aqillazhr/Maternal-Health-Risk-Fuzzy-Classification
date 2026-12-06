"""Leakage-aware preparation for the Checkpoint 9 final evaluation.

This module deliberately accepts only train_fit and validation data. It does not
open or evaluate the held-out test partition.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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

from src.mamdani import (
    CLASS_KEYS,
    FEATURES,
    OUTPUT_CLASSES,
    TERMS,
    GaussianConfig,
    MamdaniInference,
    load_rules_yaml,
)


ROOT = Path(__file__).resolve().parents[1]
ALL_FEATURES = (
    "Age",
    "Body Temperature(F) ",
    "Heart rate(bpm)",
    "Systolic Blood Pressure(mm Hg)",
    "Diastolic Blood Pressure(mm Hg)",
    "BMI(kg/m 2)",
    "Blood Glucose(HbA1c)",
    "Blood Glucose(Fasting hour-mg/dl)",
)
TARGET = "Status"
CLASS_TO_ORDINAL = {label: index for index, label in enumerate(CLASS_KEYS)}
ORDINAL_LABELS = ("low risk", "mid risk", "high risk")


@dataclass(frozen=True)
class PreparationPaths:
    train_fit: Path
    validation: Path
    s2_parameters: Path
    s3_parameters_by_seed: Path
    s3_selected_parameters: Path
    rules: Path
    tables: Path
    report: Path

    @classmethod
    def from_root(cls, root: Path = ROOT) -> "PreparationPaths":
        return cls(
            train_fit=root / "dataset/processed/splits/train_fit.csv",
            validation=root / "dataset/processed/splits/val.csv",
            s2_parameters=root / "outputs/tables/checkpoint_6_gaussian_parameters_representative.csv",
            s3_parameters_by_seed=root / "outputs/tables/checkpoint_8_pso_parameters_by_seed.csv",
            s3_selected_parameters=root / "outputs/tables/checkpoint_8_pso_selected_parameters.csv",
            rules=root / "configs/rules.yaml",
            tables=root / "outputs/tables",
            report=root / "docs/checkpoints/checkpoint_9_evaluation_preparation.md",
        )


def _ordinal_labels(values: pd.Series | np.ndarray) -> np.ndarray:
    normalized = np.char.strip(np.char.lower(np.asarray(values, dtype=str)))
    unexpected = sorted(set(normalized) - set(CLASS_TO_ORDINAL))
    if unexpected:
        raise ValueError(f"unexpected Status labels: {unexpected}")
    return np.asarray([CLASS_TO_ORDINAL[value] for value in normalized], dtype=np.int64)


def validate_input_frames(train_fit: pd.DataFrame, validation: pd.DataFrame) -> None:
    """Validate both partitions without touching any other partition."""
    required = set(ALL_FEATURES) | {TARGET}
    for name, frame in (("train_fit", train_fit), ("validation", validation)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{name} is missing required columns: {missing}")
        identity_columns = [
            str(column)
            for column in frame.columns
            if "patient id" in str(column).lower() or str(column).strip().lower() == "name"
        ]
        if identity_columns:
            raise ValueError(f"identity columns are forbidden in {name}: {identity_columns}")
        if frame[list(ALL_FEATURES)].isna().any().any():
            raise ValueError(f"{name} contains missing feature values")
        numeric = frame[list(ALL_FEATURES)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if not np.isfinite(numeric).all():
            raise ValueError(f"{name} contains non-numeric or non-finite feature values")
        _ordinal_labels(frame[TARGET])


def derive_s1_parameters(train_fit: pd.DataFrame) -> tuple[GaussianConfig, pd.DataFrame]:
    """Derive empirical S1 centers and sigmas using the approved quantile recipe.

    Centers are Q(1/6), Q(1/2), and Q(5/6), with pandas linear interpolation.
    Sigma is the sample standard deviation (ddof=1) inside the three groups
    split by Q(1/3) and Q(2/3): x<=Q1/3, Q1/3<x<=Q2/3, and x>Q2/3.
    """
    validate_input_frames(train_fit, train_fit)
    centers = np.empty((len(FEATURES), len(TERMS)), dtype=float)
    sigmas = np.empty_like(centers)
    records: list[dict[str, Any]] = []
    center_quantiles = (1 / 6, 1 / 2, 5 / 6)
    for feature_index, feature in enumerate(FEATURES):
        values = pd.to_numeric(train_fit[feature], errors="raise")
        q_low = float(values.quantile(1 / 3, interpolation="linear"))
        q_high = float(values.quantile(2 / 3, interpolation="linear"))
        groups = (
            values.loc[values <= q_low],
            values.loc[(values > q_low) & (values <= q_high)],
            values.loc[values > q_high],
        )
        feature_centers = [float(values.quantile(q, interpolation="linear")) for q in center_quantiles]
        feature_sigmas = [float(group.std(ddof=1)) for group in groups]
        if not np.all(np.isfinite(feature_centers)) or not np.all(np.isfinite(feature_sigmas)):
            raise ValueError(f"non-finite empirical S1 parameters for {feature}")
        if np.any(np.diff(feature_centers) <= 0) or np.any(np.asarray(feature_sigmas) <= 0):
            raise ValueError(f"S1 center order or positive-sigma condition failed for {feature}")
        centers[feature_index] = feature_centers
        sigmas[feature_index] = feature_sigmas
        for rank, term in enumerate(TERMS):
            records.append(
                {
                    "feature": feature,
                    "term": term,
                    "center": feature_centers[rank],
                    "center_quantile": center_quantiles[rank],
                    "sigma": feature_sigmas[rank],
                    "sigma_method": "sample_sd_within_Q1_3_Q2_3_tertile_group_ddof_1",
                    "group_lower_quantile": (None, 1 / 3, 2 / 3)[rank],
                    "group_upper_quantile": (1 / 3, 2 / 3, None)[rank],
                    "group_n": int(len(groups[rank])),
                    "group_min": float(groups[rank].min()),
                    "group_max": float(groups[rank].max()),
                    "is_clinical_threshold": False,
                }
            )
    return GaussianConfig(centers, sigmas), pd.DataFrame.from_records(records)


def load_s2_parameters(path: Path) -> GaussianConfig:
    """Load Checkpoint 6 medians without modifying them."""
    table = pd.read_csv(path)
    centers, sigmas = _parameter_arrays(table, center_column="center_median", sigma_column="sigma_median")
    return GaussianConfig(centers, sigmas)


def _parameter_arrays(
    table: pd.DataFrame,
    *,
    center_column: str = "center",
    sigma_column: str = "sigma",
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    subset = table if seed is None or "seed" not in table.columns else table.loc[table["seed"].astype(int).eq(seed)]
    centers = np.empty((len(FEATURES), len(TERMS)), dtype=float)
    sigmas = np.empty_like(centers)
    for feature_index, feature in enumerate(FEATURES):
        rows = subset.loc[subset["feature"].eq(feature)].copy()
        if "term" in rows.columns:
            rows["_term_rank"] = rows["term"].map({term: i for i, term in enumerate(TERMS)})
            rows = rows.sort_values("_term_rank")
        elif "cluster_rank" in rows.columns:
            rows = rows.sort_values("cluster_rank")
        if len(rows) != len(TERMS):
            raise ValueError(f"expected three parameters for {feature}; got {len(rows)}")
        centers[feature_index] = rows[center_column].to_numpy(dtype=float)
        sigmas[feature_index] = rows[sigma_column].to_numpy(dtype=float)
    return centers, sigmas


def load_s3_parameters(path: Path) -> dict[int, GaussianConfig]:
    """Load the five saved PSO solutions; no FCM or PSO is rerun."""
    table = pd.read_csv(path)
    if "seed" not in table.columns:
        raise ValueError("Checkpoint 8 per-seed parameter artifact has no seed column")
    configurations: dict[int, GaussianConfig] = {}
    for seed in sorted(table["seed"].astype(int).unique()):
        centers, sigmas = _parameter_arrays(table, seed=seed)
        configurations[seed] = GaussianConfig(centers, sigmas)
    if len(configurations) != 5 or 42 not in configurations:
        raise ValueError("expected the five saved PSO seeds including seed 42")
    return configurations


def verify_s3_seed42_selected(per_seed_path: Path, selected_path: Path) -> None:
    """Ensure the saved selected parameters are exactly the seed-42 solution."""
    per_seed = pd.read_csv(per_seed_path)
    selected = pd.read_csv(selected_path)
    c42, s42 = _parameter_arrays(per_seed, seed=42)
    cs, ss = _parameter_arrays(selected)
    np.testing.assert_array_equal(cs, c42)
    np.testing.assert_array_equal(ss, s42)


def _model_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(3), zero_division=0
    )
    result: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=np.arange(3), average="macro", zero_division=0)),
        "ordinal_mae": float(np.mean(np.abs(y_pred - y_true))),
        "qwk": float(cohen_kappa_score(y_true, y_pred, labels=np.arange(3), weights="quadratic")),
    }
    for index, label in enumerate(("low", "mid", "high")):
        result[f"precision_{label}"] = float(precision[index])
        result[f"recall_{label}"] = float(recall[index])
    return result


def _confusion_rows(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    model: str,
    scope: str,
    candidate_id: str,
) -> list[dict[str, Any]]:
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(3))
    return [
        {
            "model": model,
            "scope": scope,
            "candidate_id": candidate_id,
            "actual_class": ORDINAL_LABELS[row],
            "predicted_class": ORDINAL_LABELS[column],
            "count": int(matrix[row, column]),
        }
        for row in range(3)
        for column in range(3)
    ]


def _baseline_candidates() -> list[tuple[str, dict[str, Any], tuple[Any, ...]]]:
    candidates: list[tuple[str, dict[str, Any], tuple[Any, ...]]] = []
    for c in (0.1, 1.0, 10.0):
        # l1_ratio=0 expresses L2 regularization in the installed sklearn API.
        params = {"C": c, "l1_ratio": 0.0, "solver": "lbfgs", "max_iter": 5000, "class_weight": None}
        candidates.append(("LogisticRegression", params, (c,)))
    for depth in (3, 5, None):
        for leaf in (1, 5, 10):
            params = {"max_depth": depth, "min_samples_leaf": leaf, "criterion": "gini", "random_state": 42}
            candidates.append(("DecisionTree", params, (10**9 if depth is None else depth, -leaf)))
    for depth in (5, 10, None):
        for leaf in (1, 5):
            params = {
                "n_estimators": 300,
                "max_features": "sqrt",
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "random_state": 42,
                "n_jobs": -1,
            }
            candidates.append(("RandomForest", params, (10**9 if depth is None else depth, -leaf)))
    return candidates


def _estimator(model: str, params: dict[str, Any]) -> Any:
    if model == "LogisticRegression":
        return Pipeline(
            [
                ("standard_scaler", StandardScaler()),
                ("classifier", LogisticRegression(**params)),
            ]
        )
    if model == "DecisionTree":
        return DecisionTreeClassifier(**params)
    if model == "RandomForest":
        return RandomForestClassifier(**params)
    raise ValueError(f"unknown baseline model: {model}")


def _select_baselines(
    train_fit: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    y_train = _ordinal_labels(train_fit[TARGET])
    y_val = _ordinal_labels(validation[TARGET])
    metric_rows: list[dict[str, Any]] = []
    selected_confusion: list[dict[str, Any]] = []
    selected_records: list[dict[str, Any]] = []
    features_by_scope = {"mamdani_4_features": tuple(FEATURES), "all_8_features": ALL_FEATURES}
    for scope, features in features_by_scope.items():
        x_train = train_fit.loc[:, features].to_numpy(dtype=float)
        x_val = validation.loc[:, features].to_numpy(dtype=float)
        for model_name in ("LogisticRegression", "DecisionTree", "RandomForest"):
            candidate_runs: list[dict[str, Any]] = []
            for candidate_index, (candidate_model, params, complexity) in enumerate(_baseline_candidates()):
                if candidate_model != model_name:
                    continue
                estimator = _estimator(model_name, params)
                estimator.fit(x_train, y_train)
                y_pred = np.asarray(estimator.predict(x_val), dtype=np.int64)
                metrics = _model_metrics(y_val, y_pred)
                candidate_id = f"{scope}__{model_name}__{candidate_index:02d}"
                row = {
                    "scope": scope,
                    "model": model_name,
                    "candidate_id": candidate_id,
                    "hyperparameters_json": json.dumps(params, sort_keys=True),
                    "complexity_order": json.dumps(complexity),
                    **metrics,
                }
                metric_rows.append(row)
                candidate_runs.append({"row": row, "params": params, "complexity": complexity, "pred": y_pred})
            candidate_runs.sort(
                key=lambda item: (
                    -item["row"]["macro_f1"],
                    item["row"]["ordinal_mae"],
                    item["complexity"],
                )
            )
            chosen = candidate_runs[0]
            record = {
                "scope": scope,
                "model": model_name,
                "features": list(features),
                "selected_candidate_id": chosen["row"]["candidate_id"],
                "hyperparameters": chosen["params"],
                "selection_rule": "validation Macro-F1 descending; ordinal MAE ascending; simpler model tie-break",
                "validation_metrics": {
                    key: value
                    for key, value in chosen["row"].items()
                    if key in {"accuracy", "macro_f1", "ordinal_mae", "qwk"}
                    or key.startswith("precision_")
                    or key.startswith("recall_")
                },
            }
            selected_records.append(record)
            selected_confusion.extend(
                _confusion_rows(
                    y_val,
                    chosen["pred"],
                    model=model_name,
                    scope=scope,
                    candidate_id=chosen["row"]["candidate_id"],
                )
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(selected_confusion), selected_records, metric_rows


def _evaluate_mamdani_validation(
    validation: pd.DataFrame,
    configs: dict[str, GaussianConfig],
    rules_path: Path,
    train_fit: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y_true = _ordinal_labels(validation[TARGET])
    x_val = validation.loc[:, FEATURES].to_numpy(dtype=float)
    x_train = train_fit.loc[:, FEATURES].to_numpy(dtype=float)
    train_min, train_max = x_train.min(axis=0), x_train.max(axis=0)
    rules = load_rules_yaml(rules_path)
    metric_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    for configuration, gaussian in configs.items():
        engine = MamdaniInference(
            gaussian,
            rules=rules,
            training_min=train_min,
            training_max=train_max,
            output_points=201,
            batch_size=128,
        )
        result = engine.infer(x_val)
        if result.uncovered.any():
            raise RuntimeError(f"{configuration}: validation contains uncovered Mamdani observations")
        y_pred = _ordinal_labels(result.risk_class)
        metrics = _model_metrics(y_true, y_pred)
        metric_rows.append({"configuration": configuration, **metrics})
        confusion_rows.extend(
            _confusion_rows(
                y_true,
                y_pred,
                model="Mamdani",
                scope=configuration,
                candidate_id=configuration,
            )
        )
        diagnostics.append(
            {
                "configuration": configuration,
                "n_validation": int(len(validation)),
                "uncovered_count": int(result.uncovered.sum()),
                "low_activation_count_lt_0_1": int(result.low_activation.sum()),
                "out_of_domain_count": int(result.out_of_domain.sum()),
                "small_area_warning_count": int(result.small_area_warning.sum()),
                "mean_max_rule_firing": float(np.nanmean(result.max_rule_firing)),
                "minimum_output_area": float(np.nanmin(result.output_area)),
                "mean_output_area": float(np.nanmean(result.output_area)),
                "mean_centroid_score": float(np.nanmean(result.centroid)),
                "sd_centroid_score": float(np.nanstd(result.centroid, ddof=1)),
            }
        )
    return pd.DataFrame(metric_rows), pd.DataFrame(confusion_rows), pd.DataFrame(diagnostics)


def _markdown_table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    view = frame.loc[:, columns] if columns else frame
    headers = [str(c) for c in view.columns]
    rows = [[str(value) for value in row] for row in view.itertuples(index=False, name=None)]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def write_preparation_report(
    path: Path,
    s1_parameters: pd.DataFrame,
    baseline_candidates: pd.DataFrame,
    baseline_selected: list[dict[str, Any]],
    mamdani_metrics: pd.DataFrame,
    mamdani_diagnostics: pd.DataFrame,
    train_rows: int,
    validation_rows: int,
) -> None:
    selected_rows = []
    for record in baseline_selected:
        selected_rows.append(
            {
                "Cakupan": record["scope"],
                "Model": record["model"],
                "Konfigurasi terpilih": json.dumps(record["hyperparameters"], ensure_ascii=False, sort_keys=True),
                "Macro-F1 val": f"{record['validation_metrics']['macro_f1']:.6f}",
                "Ordinal MAE val": f"{record['validation_metrics']['ordinal_mae']:.6f}",
            }
        )
    s1_view = s1_parameters.assign(
        center=s1_parameters["center"].map(lambda x: f"{x:.6f}"),
        sigma=s1_parameters["sigma"].map(lambda x: f"{x:.6f}"),
    )
    baseline_view = baseline_candidates.copy()
    for col in ("accuracy", "macro_f1", "ordinal_mae", "qwk"):
        baseline_view[col] = baseline_view[col].map(lambda x: f"{x:.6f}")
    mamdani_view = mamdani_metrics.copy()
    for col in mamdani_view.columns:
        if col != "configuration":
            mamdani_view[col] = mamdani_view[col].map(lambda x: f"{x:.6f}")
    body = f"""# Checkpoint 9 — Persiapan Evaluasi Final

## Cakupan dan batas data

Persiapan ini membaca `train_fit.csv` ({train_rows:,} baris) dan `val.csv` ({validation_rows:,} baris). Fitting baseline dan seluruh scaler hanya menggunakan train_fit. Validation digunakan untuk memilih konfigurasi baseline serta mencatat performa Mamdani. Partisi test tidak dibuka atau dievaluasi dalam tahap ini.

Label target dipetakan hanya untuk metrik: Low Risk=0, Mid Risk=1, High Risk=2. Label pada data sumber tidak diubah. Metrik yang dicatat adalah accuracy, Macro-F1, precision/recall per kelas, ordinal MAE, QWK, dan confusion matrix.

## S1 — baseline empiris

S1 bukan parameter klinis, ambang klinis, atau diagnosis. Center dihitung sebagai kuantil train_fit Q(1/6), Q(1/2), Q(5/6), dengan interpolasi linear. Sigma dihitung sebagai sample standard deviation (`ddof=1`) dalam tiga kelompok yang dibatasi Q(1/3) dan Q(2/3): nilai <= Q(1/3), Q(1/3)<nilai<=Q(2/3), dan nilai >Q(2/3). Tidak ada clipping atau sigma floor.

| Fitur | Term | Center | Sigma | Jumlah dalam kelompok |
| --- | --- | ---: | ---: | ---: |
{_markdown_table(s1_view, ['feature','term','center','sigma','group_n']).splitlines()[2:] and chr(10).join(_markdown_table(s1_view, ['feature','term','center','sigma','group_n']).splitlines()[2:])}

Pendekatan ini reproducible dan berbasis distribusi lokal, tetapi tidak membawa justifikasi klinis; bentuknya juga sensitif terhadap distribusi dan pengikatan nilai kuantil.

## Baseline: kandidat dan pemilihan validation

Logistic Regression memakai StandardScaler di dalam Pipeline. Decision Tree dan Random Forest tidak diskalakan. Seluruh konfigurasi di bawah dilatih pada train_fit dan dibandingkan pada validation. Pemilihan dilakukan dengan Macro-F1 tertinggi, ordinal MAE terendah sebagai tie-break, lalu aturan kompleksitas yang telah ditetapkan.

### Seluruh kandidat

{_markdown_table(baseline_view, ['scope','model','candidate_id','hyperparameters_json','accuracy','macro_f1','ordinal_mae','qwk'])}

### Konfigurasi baseline terpilih

{_markdown_table(pd.DataFrame(selected_rows))}

Confusion matrix untuk konfigurasi terpilih disimpan di `outputs/tables/checkpoint_9_baseline_validation_confusion.csv`. Artefak konfigurasi terpilih menyimpan daftar fitur dan hyperparameter agar konfigurasi dapat dikunci tanpa menyimpan rekaman prediksi per observasi.

## Mamdani S1, S2, dan S3

Ketiga skenario memakai implementasi `src/mamdani.py`, rule base `configs/rules.yaml`, sembilan aturan yang sama, operator yang sama, output MF yang sama, centroid 201 titik, dan mapping score yang sama. S2 dibaca dari parameter median Checkpoint 6 tanpa modifikasi. S3 dibaca dari seluruh lima hasil PSO tersimpan; seed 42 ditandai sebagai seed terpilih validation. Tidak ada FCM atau PSO yang dijalankan ulang.

### Hasil validation

{_markdown_table(mamdani_view)}

### Diagnostik inferensi

{_markdown_table(mamdani_diagnostics)}

Firing rendah adalah diagnostik activation, bukan otomatis uncovered. Uncovered dihitung hanya menurut status yang dikembalikan mesin Mamdani (firing/area/centroid tidak valid). Out-of-domain dibandingkan terhadap rentang train_fit.

## Hal yang dibekukan sebelum test

- S1: kuantil empiris train_fit seperti definisi di atas; tidak dioptimasi PSO.
- S2: parameter asli Checkpoint 6.
- S3: kelima solusi tersimpan; seed 42 ditandai pilihan validation.
- Baseline: konfigurasi validation terpilih untuk cakupan empat dan delapan fitur.
- Rule base dan mesin inferensi Mamdani identik di S1/S2/S3.
- Tidak ada evaluasi test dalam checkpoint persiapan ini. Hasil validation hanya dipakai untuk seleksi yang ditetapkan; test tetap menjadi evaluasi final sekali setelah persetujuan.

## Deviasi metodologis dan batasan

Brief awal mendefinisikan S1 sebagai jangkar klinis/domain. Keputusan Checkpoint 9 yang disetujui menggantinya dengan baseline empiris berbasis kuantil. Deviasi ini dicatat secara eksplisit; parameter S1 tidak boleh ditafsirkan sebagai ambang klinis. Validation dipakai untuk memilih konfigurasi baseline sebagaimana brief, sehingga metrik validation bukan estimasi generalisasi final. Hasil final test belum dihitung.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def run_checkpoint9_preparation(root: Path = ROOT) -> dict[str, Any]:
    """Fit/tune on train_fit and validation, save frozen artifacts, never load test."""
    paths = PreparationPaths.from_root(root)
    required_paths = (
        paths.train_fit,
        paths.validation,
        paths.s2_parameters,
        paths.s3_parameters_by_seed,
        paths.s3_selected_parameters,
        paths.rules,
    )
    missing = [str(path.relative_to(root)) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing required checkpoint preparation inputs: {missing}")

    train_fit = pd.read_csv(paths.train_fit)
    validation = pd.read_csv(paths.validation)
    validate_input_frames(train_fit, validation)

    s1, s1_table = derive_s1_parameters(train_fit)
    s2 = load_s2_parameters(paths.s2_parameters)
    s3_by_seed = load_s3_parameters(paths.s3_parameters_by_seed)
    verify_s3_seed42_selected(paths.s3_parameters_by_seed, paths.s3_selected_parameters)
    rules = load_rules_yaml(paths.rules)
    if len(rules) != 9:
        raise AssertionError("S1/S2/S3 must share the approved nine-rule base")

    baseline_candidates, baseline_confusion, baseline_selected, _ = _select_baselines(train_fit, validation)
    mamdani_configs = {"S1_empirical": s1, "S2_FCM_Checkpoint6": s2}
    mamdani_configs.update({f"S3_PSO_seed_{seed}": config for seed, config in s3_by_seed.items()})
    mamdani_metrics, mamdani_confusion, mamdani_diagnostics = _evaluate_mamdani_validation(
        validation, mamdani_configs, paths.rules, train_fit
    )

    paths.tables.mkdir(parents=True, exist_ok=True)
    s1_table.to_csv(paths.tables / "checkpoint_9_s1_empirical_parameters.csv", index=False)
    baseline_candidates.to_csv(paths.tables / "checkpoint_9_baseline_validation_candidates.csv", index=False)
    baseline_confusion.to_csv(paths.tables / "checkpoint_9_baseline_validation_confusion.csv", index=False)
    mamdani_metrics.to_csv(paths.tables / "checkpoint_9_mamdani_validation_metrics.csv", index=False)
    mamdani_confusion.to_csv(paths.tables / "checkpoint_9_mamdani_validation_confusion.csv", index=False)
    mamdani_diagnostics.to_csv(paths.tables / "checkpoint_9_mamdani_validation_diagnostics.csv", index=False)

    selected_payload = {
        "selection_metric": "validation_macro_f1_desc_then_ordinal_mae_asc_then_simplicity",
        "feature_scopes": {"mamdani_4_features": list(FEATURES), "all_8_features": list(ALL_FEATURES)},
        "baselines": baseline_selected,
        "mamdani": {
            "S1_empirical": {"source": "train_fit empirical quantiles; see parameter CSV", "optimized_by_pso": False},
            "S2_FCM_Checkpoint6": {"source": "checkpoint_6_gaussian_parameters_representative.csv", "modified": False},
            "S3_PSO_seeds": [int(seed) for seed in sorted(s3_by_seed)],
            "S3_validation_selected_seed": 42,
            "shared_rule_config": "configs/rules.yaml",
            "shared_inference": {"output_points": 201, "batch_size": 128, "class_thresholds": [35, 65]},
        },
        "test_partition_opened": False,
    }
    selected_path = paths.tables / "checkpoint_9_selected_configurations.json"
    selected_path.write_text(
        json.dumps(
            selected_payload,
            indent=2,
            ensure_ascii=False,
            default=lambda value: value.item() if isinstance(value, np.generic) else str(value),
        ),
        encoding="utf-8",
    )
    manifest = {
        "checkpoint": 9,
        "stage": "preparation_only",
        "train_fit_rows": int(len(train_fit)),
        "validation_rows": int(len(validation)),
        "feature_columns": list(ALL_FEATURES),
        "target_column": TARGET,
        "label_order": list(ORDINAL_LABELS),
        "baseline_candidate_count": int(len(baseline_candidates)),
        "baseline_selected_count": int(len(baseline_selected)),
        "mamdani_configurations_evaluated_on_validation": list(mamdani_metrics["configuration"]),
        "s3_seeds": [int(seed) for seed in sorted(s3_by_seed)],
        "seed_42_parameters_match_selected_artifact": True,
        "rule_count": len(rules),
        "test_data_read_or_evaluated": False,
        "fcm_or_pso_rerun": False,
    }
    (paths.tables / "checkpoint_9_preparation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_preparation_report(
        paths.report,
        s1_table,
        baseline_candidates,
        baseline_selected,
        mamdani_metrics,
        mamdani_diagnostics,
        len(train_fit),
        len(validation),
    )
    return {
        "manifest": manifest,
        "baseline_selected": baseline_selected,
        "mamdani_validation_metrics": mamdani_metrics,
        "mamdani_validation_diagnostics": mamdani_diagnostics,
        "report": str(paths.report),
    }


if __name__ == "__main__":
    summary = run_checkpoint9_preparation()
    print(json.dumps(summary["manifest"], indent=2, ensure_ascii=False))
