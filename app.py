"""Streamlit demo for the final S3 seed-42 Mamdani classifier.

The app performs inference only. It does not load patient records, train models,
run FCM/PSO, persist user-entered values, or call external services.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.mamdani import (
    FEATURES,
    OUTPUT_CLASSES,
    TERMS,
    GaussianConfig,
    MamdaniInference,
    gaussian_memberships,
    load_rules_yaml,
)

ROOT = Path(__file__).resolve().parent
PARAMETERS_PATH = ROOT / "outputs" / "tables" / "checkpoint_8_pso_parameters_by_seed.csv"
SELECTED_PARAMETERS_PATH = ROOT / "outputs" / "tables" / "checkpoint_8_pso_selected_parameters.csv"
RULES_PATH = ROOT / "configs" / "rules.yaml"
FCM_CENTERS_PATH = ROOT / "outputs" / "tables" / "checkpoint_6_gaussian_parameters_representative.csv"

FEATURE_LABELS = {
    FEATURES[0]: ("Diastolic Blood Pressure", "mmHg", 1.0),
    FEATURES[1]: ("Heart Rate", "bpm", 1.0),
    FEATURES[2]: ("Age", "years", 1.0),
    FEATURES[3]: ("BMI", "kg/m²", 0.05),
}
TERM_COLORS = {"Low": "#2A9D8F", "Medium": "#E9A23B", "High": "#D95D5D"}
RISK_COLORS = {"Low Risk": "#2A9D8F", "Mid Risk": "#E9A23B", "High Risk": "#D95D5D"}


def _arrays_from_table(table: pd.DataFrame, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    if seed is not None:
        if "seed" not in table:
            raise ValueError("Parameter artifact does not contain a seed column.")
        table = table.loc[pd.to_numeric(table["seed"], errors="coerce").eq(seed)]
    centers = np.empty((len(FEATURES), len(TERMS)), dtype=float)
    sigmas = np.empty_like(centers)
    for feature_index, feature in enumerate(FEATURES):
        rows = table.loc[table["feature"].eq(feature)].copy()
        rows["_rank"] = rows["term"].map({term: i for i, term in enumerate(TERMS)})
        if rows["_rank"].isna().any():
            raise ValueError(f"Unknown linguistic term in parameter artifact for {feature}.")
        rows = rows.sort_values("_rank")
        if len(rows) != len(TERMS):
            raise ValueError(f"Expected three terms for {feature}; found {len(rows)}.")
        centers[feature_index] = pd.to_numeric(rows["center"], errors="raise").to_numpy(float)
        sigmas[feature_index] = pd.to_numeric(rows["sigma"], errors="raise").to_numpy(float)
    return centers, sigmas


def _training_ranges(seed_rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.empty(len(FEATURES), dtype=float)
    maximum = np.empty(len(FEATURES), dtype=float)
    for index, feature in enumerate(FEATURES):
        rows = seed_rows.loc[seed_rows["feature"].eq(feature)]
        lows = pd.to_numeric(rows["center_lower_bound"], errors="raise").unique()
        highs = pd.to_numeric(rows["center_upper_bound"], errors="raise").unique()
        if len(rows) != len(TERMS) or len(lows) != 1 or len(highs) != 1:
            raise ValueError(f"Training-domain bounds are inconsistent for {feature}.")
        minimum[index], maximum[index] = float(lows[0]), float(highs[0])
        if not np.isfinite([minimum[index], maximum[index]]).all() or minimum[index] > maximum[index]:
            raise ValueError(f"Invalid training-domain bounds for {feature}.")
    return minimum, maximum


@lru_cache(maxsize=1)
def load_s3_seed42_model() -> tuple[MamdaniInference, GaussianConfig, np.ndarray, np.ndarray]:
    """Load the stored S3 seed-42 parameters and the common final rule base."""
    if not PARAMETERS_PATH.is_file():
        raise FileNotFoundError(f"Missing S3 parameter artifact: {PARAMETERS_PATH}")
    if not SELECTED_PARAMETERS_PATH.is_file():
        raise FileNotFoundError(f"Missing selected S3 parameter artifact: {SELECTED_PARAMETERS_PATH}")
    if not RULES_PATH.is_file():
        raise FileNotFoundError(f"Missing Mamdani rule configuration: {RULES_PATH}")

    all_parameters = pd.read_csv(PARAMETERS_PATH)
    seed_rows = all_parameters.loc[pd.to_numeric(all_parameters["seed"], errors="coerce").eq(42)].copy()
    centers, sigmas = _arrays_from_table(seed_rows)
    selected = pd.read_csv(SELECTED_PARAMETERS_PATH)
    selected_centers, selected_sigmas = _arrays_from_table(selected)
    np.testing.assert_array_equal(centers, selected_centers)
    np.testing.assert_array_equal(sigmas, selected_sigmas)

    gaussian = GaussianConfig(centers=centers, sigmas=sigmas)
    training_min, training_max = _training_ranges(seed_rows)
    rules = load_rules_yaml(RULES_PATH)
    engine = MamdaniInference(
        gaussian=gaussian,
        rules=rules,
        training_min=training_min,
        training_max=training_max,
        output_points=201,
        batch_size=128,
    )
    return engine, gaussian, training_min, training_max



@lru_cache(maxsize=1)
def load_featurewise_fcm_centers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Checkpoint 6 feature-wise FCM centers and saved training-domain bounds."""
    if not FCM_CENTERS_PATH.is_file():
        raise FileNotFoundError(f"Missing Checkpoint 6 feature-wise FCM artifact: {FCM_CENTERS_PATH}")
    table = pd.read_csv(FCM_CENTERS_PATH)
    centers = np.empty((len(FEATURES), len(TERMS)), dtype=float)
    for i, feature in enumerate(FEATURES):
        rows = table.loc[table["feature"].eq(feature)].sort_values("cluster_rank")
        if len(rows) != 3 or rows["cluster_rank"].astype(int).tolist() != [1, 2, 3]:
            raise ValueError(f"Expected three ordered FCM centers for {feature}.")
        centers[i] = pd.to_numeric(rows["center_median"], errors="raise").to_numpy(float)
        if not np.isfinite(centers[i]).all() or not np.all(np.diff(centers[i]) > 0):
            raise ValueError(f"FCM centers must be finite and ascending for {feature}.")
    _, _, train_min, train_max = load_s3_seed42_model()
    return centers, train_min.copy(), train_max.copy()


def featurewise_fcm_memberships(values: np.ndarray, centers: np.ndarray, m: float = 2.0) -> np.ndarray:
    """Compute independent scalar FCM memberships for each feature (m=2)."""
    values = np.asarray(values, dtype=float).reshape(len(FEATURES))
    if centers.shape != (len(FEATURES), len(TERMS)) or m <= 1:
        raise ValueError("Invalid feature-wise FCM centers or fuzzifier.")
    result = np.zeros_like(centers, dtype=float)
    for i, value in enumerate(values):
        distances = np.abs(value - centers[i])
        exact = np.flatnonzero(distances == 0)
        if exact.size:
            result[i, exact[0]] = 1.0
        else:
            inverse_power = distances ** (-2.0 / (m - 1.0))
            result[i] = inverse_power / inverse_power.sum()
    if not np.isfinite(result).all() or not np.allclose(result.sum(axis=1), 1.0, atol=1e-12):
        raise FloatingPointError("FCM membership rows failed finite/normalization checks.")
    return result


def input_memberships(values: np.ndarray, gaussian: GaussianConfig) -> np.ndarray:
    """Return the final S3 input memberships in canonical feature/term order."""
    return gaussian_memberships(
        np.asarray(values, dtype=float).reshape(1, len(FEATURES)),
        gaussian.centers,
        gaussian.sigmas,
    )[0]


def membership_frame(memberships: np.ndarray) -> pd.DataFrame:
    rows = []
    for feature_index, feature in enumerate(FEATURES):
        label, unit, _ = FEATURE_LABELS[feature]
        rows.append(
            {
                "Feature": f"{label} ({unit})",
                "Low": float(memberships[feature_index, 0]),
                "Medium": float(memberships[feature_index, 1]),
                "High": float(memberships[feature_index, 2]),
            }
        )
    return pd.DataFrame(rows)


def input_dominance_intervals(
    feature_index: int,
    gaussian: GaussianConfig,
    training_min: np.ndarray,
    training_max: np.ndarray,
    grid_points: int = 20_001,
) -> dict[str, list[tuple[float, float]]]:
    """Estimate term-dominance intervals only on the stored train_fit domain."""
    if grid_points < 2:
        raise ValueError("grid_points must be at least 2.")
    lower = float(training_min[feature_index])
    upper = float(training_max[feature_index])
    if not np.isfinite([lower, upper]).all() or lower > upper:
        raise ValueError("Training-domain bounds must be finite and ordered.")

    grid = np.linspace(lower, upper, grid_points)
    centers = gaussian.centers[feature_index]
    sigmas = gaussian.sigmas[feature_index]
    degrees = np.exp(-0.5 * ((grid[:, None] - centers[None, :]) / sigmas[None, :]) ** 2)
    dominant = np.argmax(degrees, axis=1)
    changes = np.flatnonzero(dominant[1:] != dominant[:-1]) + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes - 1, grid_points - 1]
    intervals = {term: [] for term in TERMS}

    for start, end in zip(starts, ends):
        term = TERMS[int(dominant[start])]
        interval_low = lower if start == 0 else float((grid[start - 1] + grid[start]) / 2)
        interval_high = upper if end == grid_points - 1 else float((grid[end] + grid[end + 1]) / 2)
        intervals[term].append((interval_low, interval_high))
    return intervals


def _format_dominance_interval(feature: str, interval: tuple[float, float]) -> str:
    precision = 2 if feature == FEATURES[3] else 1
    return f"{interval[0]:.{precision}f}–{interval[1]:.{precision}f}"


def _dominance_html(feature: str, intervals: dict[str, list[tuple[float, float]]]) -> str:
    rows = []
    for term in TERMS:
        spans = intervals[term]
        text = ", ".join(_format_dominance_interval(feature, span) for span in spans)
        if not text:
            text = "Tidak dominan pada training domain"
        rows.append(
            f'<div style="color:{TERM_COLORS[term]};font-size:.82rem;line-height:1.45">'
            f'<strong>{term}:</strong> {text}</div>'
        )
    return '<div style="margin-top:-.35rem;margin-bottom:.65rem">' + "".join(rows) + "</div>"


def _output_memberships_at(engine: MamdaniInference, score: float) -> dict[str, float]:
    """Interpolate the engine's actual output MF arrays at a centroid score."""
    return {
        label: float(np.interp(score, engine.universe, engine.output_mfs[index]))
        for index, label in enumerate(OUTPUT_CLASSES)
    }


def _input_plot(
    feature: str,
    feature_index: int,
    value: float,
    gaussian: GaussianConfig,
    training_min: np.ndarray,
    training_max: np.ndarray,
) -> plt.Figure:
    label, unit, _ = FEATURE_LABELS[feature]
    centers = gaussian.centers[feature_index]
    sigmas = gaussian.sigmas[feature_index]
    base_low = min(training_min[feature_index], float(np.min(centers - 4.0 * sigmas)))
    base_high = max(training_max[feature_index], float(np.max(centers + 4.0 * sigmas)))
    span = max(base_high - base_low, float(np.max(sigmas)), 1e-9)
    plot_low = min(base_low, value - 0.06 * span)
    plot_high = max(base_high, value + 0.06 * span)
    x = np.linspace(plot_low, plot_high, 500)
    curves = np.exp(-0.5 * ((x[:, None] - centers[None, :]) / sigmas[None, :]) ** 2)
    current_degree = np.exp(-0.5 * ((value - centers) / sigmas) ** 2)
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    fig.subplots_adjust(top=0.68, bottom=0.20, left=0.12, right=0.97)
    for i, term in enumerate(TERMS):
        ax.plot(x, curves[:, i], color=TERM_COLORS[term], linewidth=2.2, label=term)
        ax.scatter([value], [current_degree[i]], color=TERM_COLORS[term], edgecolor="white", s=55, zorder=5)
    ax.axvspan(training_min[feature_index], training_max[feature_index], color="#78909C", alpha=0.10, label="Training domain")
    ax.axvline(value, color="#263238", linestyle="--", linewidth=1.4, label="Input")
    ax.set_xlabel(f"{label} ({unit})")
    ax.set_ylabel("Membership degree")
    ax.set_ylim(-0.03, 1.08)
    ax.grid(alpha=0.22)
    return fig


def _output_mf_plot(engine: MamdaniInference, explanation: dict | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    fig.subplots_adjust(top=0.77, bottom=0.16, left=0.10, right=0.98)
    for index, label in enumerate(OUTPUT_CLASSES):
        ax.plot(engine.universe, engine.output_mfs[index], color=RISK_COLORS[label], linewidth=2.7, label=label)
    if explanation is not None:
        centroid = float(explanation["centroid"])
        degrees = _output_memberships_at(engine, centroid)
        ax.axvline(centroid, color="#202124", linestyle="-.", linewidth=1.8, label="Centroid")
        for label in OUTPUT_CLASSES:
            ax.scatter([centroid], [degrees[label]], color=RISK_COLORS[label], edgecolor="white", linewidth=0.9, s=58, zorder=5)
    ax.set_xlabel("Risk score (0–100)")
    ax.set_ylabel("Membership degree")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.03, 1.08)
    ax.grid(alpha=0.22)
    return fig


def _inference_plot(engine: MamdaniInference, explanation: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.0, 3.2), constrained_layout=True)
    for index, label in enumerate(OUTPUT_CLASSES):
        ax.plot(
            engine.universe,
            engine.output_mfs[index],
            color=RISK_COLORS[label],
            linestyle=":",
            linewidth=1.4,
            alpha=0.85,
            label=f"{label} MF",
        )
    aggregate = np.asarray(explanation["aggregate_curve"], dtype=float)
    ax.fill_between(
        engine.universe,
        aggregate,
        color="#536DFE",
        alpha=0.30,
        label="Aggregated fuzzy output",
    )
    ax.plot(engine.universe, aggregate, color="#3949AB", linewidth=2.3)
    centroid = float(explanation["centroid"])
    ax.axvline(
        centroid,
        color="#202124",
        linewidth=2,
        linestyle="--",
        label=f"Centroid = {centroid:.2f}",
    )
    ax.set_title("Actual Mamdani Aggregation and Centroid")
    ax.set_xlabel("Risk score (0–100)")
    ax.set_ylabel("Membership degree")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.03, 1.08)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=2)
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Maternal Health Risk Classification",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(135deg, #f4f8fb 0%, #eef3f7 100%); }
        .block-container { max-width: 1320px; padding-top: 1.1rem; padding-bottom: 2rem; }
        [data-testid="stVerticalBlock"] { gap: .8rem; }
        .hero { padding: 1rem 1.35rem; border-radius: 16px; background: #ffffff;
                border: 1px solid #dce5ec; box-shadow: 0 6px 20px rgba(24,49,70,.05); }
        .hero h1 { margin: 0; color: #183247; font-size: 1.8rem; }
        .hero p { margin: .2rem 0 0; color: #547083; font-size: .98rem; }
        .panel { height: 100%; padding: 1rem 1.1rem; border-radius: 14px; background: #ffffff;
                 border: 1px solid #dce5ec; }
        .panel h3 { margin: 0 0 .35rem; color: #183247; }
        .risk-card { padding: .9rem 1.1rem; border-radius: 14px; color: white;
                     box-shadow: 0 6px 18px rgba(24,49,70,.10); }
        .risk-card .label { font-size: .9rem; opacity: .9; }
        .risk-card .value { font-size: 1.7rem; font-weight: 750; margin-top: .1rem; }
        div[data-testid="stTabs"] button { padding-top: .45rem; padding-bottom: .45rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
          <h1>Maternal Health Risk Classification</h1>
          <p>Mamdani fuzzy inference · S3 PSO seed 42</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        engine, gaussian, training_min, training_max = load_s3_seed42_model()
    except Exception as exc:
        st.error(f"Model configuration could not be loaded: {exc}")
        st.stop()

    with st.sidebar:
        st.header("About the Model")
        st.write(
            "FCM menginisialisasi fungsi keanggotaan Gaussian dan PSO mengoptimalkan "
            "parameternya menggunakan train_fit. Inferensi Mamdani memakai empat input "
            "dan sembilan generalized rules."
        )
        st.info("Model: S3, PSO seed 42, dipilih melalui validation.")
        st.caption(
            "Demonstrasi penelitian ini bukan alat diagnosis medis atau pengganti "
            "penilaian klinis. Skor ordinal bukan probabilitas."
        )
        st.caption("Input diproses lokal, tidak dikirim ke API, dan tidak disimpan.")

    input_col, action_col = st.columns([1.85, 1], gap="large", vertical_alignment="top")
    input_values: list[float] = []
    with input_col:
        st.subheader("Input Maternal")
        st.caption(
            "Batas rentang menunjukkan domain train_fit. Nilai di luar rentang tetap "
            "diproses apa adanya tanpa clipping."
        )
        for row_start in (0, 2):
            input_grid = st.columns(2, gap="medium")
            for offset, index in enumerate(range(row_start, row_start + 2)):
                feature = FEATURES[index]
                label, unit, step = FEATURE_LABELS[feature]
                default = float(gaussian.centers[index, 1])
                with input_grid[offset]:
                    value = float(
                        st.number_input(
                            f"{label} ({unit})",
                            value=default,
                            step=float(step),
                            format="%.2f" if feature == FEATURES[3] else "%.1f",
                            help=f"Training domain: {training_min[index]:g}–{training_max[index]:g} {unit}.",
                            key=f"input_{index}",
                        )
                    )
                    st.markdown(
                        _dominance_html(
                            feature,
                            input_dominance_intervals(index, gaussian, training_min, training_max),
                        ),
                        unsafe_allow_html=True,
                    )
                input_values.append(value)
        st.caption(
            "Rentang menunjukkan area ketika suatu membership function memiliki derajat "
            "keanggotaan tertinggi. Kurva Gaussian saling overlap sehingga batas antar-term "
            "bukan batas tegas. Rentang ini bukan batas klinis atau batas mutlak kategori."
        )

    with action_col:
        st.markdown(
            """
            <div class="panel">
              <h3>Classification</h3>
              <p><strong>Mamdani · S3 PSO seed 42</strong></p>
              <p>Parameter Gaussian dipilih melalui validation. Inferensi memakai rule base dan
              desain output penelitian yang tetap.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        predict_clicked = st.button("Predict Risk", type="primary", width="stretch", key="predict_risk")

    values = np.asarray(input_values, dtype=float)
    if not np.isfinite(values).all():
        st.error("Semua input harus berupa nilai finite.")
        st.stop()

    out_of_domain = (values < training_min) | (values > training_max)
    if np.any(out_of_domain):
        outside = [
            f"{FEATURE_LABELS[FEATURES[i]][0]} ({FEATURE_LABELS[FEATURES[i]][1]})"
            for i in np.flatnonzero(out_of_domain)
        ]
        st.warning(
            "Input berada di luar rentang pengamatan train_fit untuk: "
            + ", ".join(outside)
            + ". Nilai tetap digunakan apa adanya."
        )

    memberships = input_memberships(values, gaussian)
    if predict_clicked:
        st.session_state["prediction_snapshot"] = {
            "values": values.copy(),
            "explanation": engine.explain(values),
        }

    saved_prediction = st.session_state.get("prediction_snapshot")
    prediction_is_current = (
        saved_prediction is not None
        and np.array_equal(values, np.asarray(saved_prediction["values"], dtype=float))
    )
    explanation = saved_prediction["explanation"] if prediction_is_current else None
    if saved_prediction is not None and not prediction_is_current:
        st.warning("Input berubah sejak prediksi terakhir. Tekan Predict Risk untuk memperbarui hasil.")

    if explanation is not None and explanation.get("uncovered", False):
        st.error(
            "Inferensi tidak menghasilkan centroid yang valid: "
            f"{explanation.get('uncovered_reason', 'output uncovered')}."
        )

    if explanation is not None and not explanation.get("uncovered", False):
        category = str(explanation["risk_class"])
        score = float(explanation["centroid"])
        st.markdown("### Prediksi Risiko")
        result_col, threshold_col = st.columns([1, 1.5], vertical_alignment="center")
        with result_col:
            st.markdown(
                f"""
                <div class="risk-card" style="background:{RISK_COLORS[category]}">
                  <div class="label">Predicted Risk Category</div>
                  <div class="value">{category}</div>
                  <div>Centroid score: {score:.2f} / 100</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with threshold_col:
            st.metric("Centroid score", f"{score:.2f} / 100")
            st.caption("Threshold final: skor <35 Low Risk · 35–<65 Mid Risk · ≥65 High Risk.")

    fcm_tab, input_tab, output_tab, details_tab = st.tabs(
        ["Hasil Clustering FCM", "Input Membership", "Output Membership", "Inference Details"]
    )
    with fcm_tab:
        st.subheader("Feature-wise Fuzzy C-Means")
        st.caption("FCM independen per fitur; c=3, m=2, train_fit (3.877 observasi). Center berasal dari median representatif Checkpoint 6.")
        fcm_centers, fcm_min, fcm_max = load_featurewise_fcm_centers()
        fcm_memberships = featurewise_fcm_memberships(values, fcm_centers, m=2.0)
        training_rows = []
        input_rows = []
        for i, feature in enumerate(FEATURES):
            label, unit, _ = FEATURE_LABELS[feature]
            dominant = TERMS[int(np.argmax(fcm_memberships[i]))]
            training_rows.append({"Fitur": f"{label} ({unit})", "Rentang train_fit": f"{fcm_min[i]:g}–{fcm_max[i]:g}", "Center Low": fcm_centers[i, 0], "Center Medium": fcm_centers[i, 1], "Center High": fcm_centers[i, 2]})
            input_rows.append({"Fitur": f"{label} ({unit})", "Input": values[i], "Cluster Low": fcm_memberships[i, 0], "Cluster Medium": fcm_memberships[i, 1], "Cluster High": fcm_memberships[i, 2], "Dominant Cluster": dominant})
        st.markdown("**Ringkasan hasil training**")
        st.dataframe(pd.DataFrame(training_rows).style.format({"Center Low":"{:.3f}","Center Medium":"{:.3f}","Center High":"{:.3f}"}), hide_index=True, width="stretch")
        st.markdown("**Cluster dominan untuk input saat ini**")
        st.dataframe(pd.DataFrame(input_rows).style.format({"Input":"{:.3f}","Cluster Low":"{:.4f}","Cluster Medium":"{:.4f}","Cluster High":"{:.4f}"}), hide_index=True, width="stretch")
        st.caption("Low, Medium, High adalah urutan center nilai fitur, bukan kelas risiko. Membership FCM bukan probabilitas; prediksi risiko tetap berasal dari inferensi Mamdani S3 PSO seed 42.")
    with input_tab:
        st.subheader("Input Membership Functions")
        st.caption(
            "Kurva Gaussian menggunakan center dan sigma S3 seed 42. Garis vertikal "
            "menunjukkan input dan titik menandai derajat keanggotaannya."
        )
        chart_columns = st.columns(2, gap="medium")
        for index, feature in enumerate(FEATURES):
            with chart_columns[index % 2]:
                label, unit, _ = FEATURE_LABELS[feature]
                st.markdown(f"#### {label}")
                degree_cols = st.columns(3, gap="small")
                for degree_col, term_index, term in zip(degree_cols, range(3), TERMS):
                    with degree_col:
                        st.markdown(
                            f'<div style="color:{TERM_COLORS[term]};font-weight:700">{term}</div>'
                            f'<div>{memberships[index, term_index]:.3f}</div>',
                            unsafe_allow_html=True,
                        )
                fig = _input_plot(feature, index, values[index], gaussian, training_min, training_max)
                st.pyplot(fig, width="stretch")
                plt.close(fig)
        st.markdown("**Derajat keanggotaan input**")
        st.dataframe(membership_frame(memberships), hide_index=True, width="stretch")

    with output_tab:
        st.subheader("Output Membership Functions — Risk Level")
        st.markdown(
            f'<div style="display:flex;gap:1.4rem;flex-wrap:wrap;margin:.25rem 0 .65rem">'
            f'<span style="color:{RISK_COLORS["Low Risk"]}">● Low Risk</span>'
            f'<span style="color:{RISK_COLORS["Mid Risk"]}">● Mid Risk</span>'
            f'<span style="color:{RISK_COLORS["High Risk"]}">● High Risk</span></div>',
            unsafe_allow_html=True,
        )
        if explanation is not None and not explanation.get("uncovered", False):
            centroid = float(explanation["centroid"])
            degrees = _output_memberships_at(engine, centroid)
            score_cols = st.columns(3, gap="medium")
            for col, label in zip(score_cols, OUTPUT_CLASSES):
                with col:
                    st.markdown(
                        f'<div style="padding:.45rem .7rem;background:#fff;border-radius:8px;'
                        f'border-left:4px solid {RISK_COLORS[label]}">'
                        f'<small>{label} membership degree</small><br>'
                        f'<strong style="color:{RISK_COLORS[label]}">{degrees[label]:.3f}</strong></div>',
                        unsafe_allow_html=True,
                    )
            st.caption(f'Centroid score: {centroid:.2f} · Predicted category: {explanation["risk_class"]}')
        if explanation is None:
            st.caption(
                "Penanda centroid, threshold, dan derajat keanggotaan akan muncul setelah "
                "menekan Predict Risk."
            )
        else:
            st.caption(
                "Garis putus-putus menandai threshold kelas. Titik dan label menunjukkan "
                "derajat keanggotaan output tepat pada centroid hasil inferensi."
            )
        output_fig = _output_mf_plot(engine, explanation)
        st.pyplot(output_fig, width="stretch")
        plt.close(output_fig)
        if explanation is not None and not explanation.get("uncovered", False):
            centroid = float(explanation["centroid"])
            degrees = _output_memberships_at(engine, centroid)
            summary_cols = st.columns(5, gap="small")
            summary = [
                ("Centroid score", f"{centroid:.2f} / 100", "#263238"),
                ("Predicted category", str(explanation["risk_class"]), RISK_COLORS[str(explanation["risk_class"])]),
                ("Low Risk MF", f"{degrees['Low Risk']:.4f}", RISK_COLORS["Low Risk"]),
                ("Mid Risk MF", f"{degrees['Mid Risk']:.4f}", RISK_COLORS["Mid Risk"]),
                ("High Risk MF", f"{degrees['High Risk']:.4f}", RISK_COLORS["High Risk"]),
            ]
            for column, (label, value, color) in zip(summary_cols, summary):
                with column:
                    st.markdown(
                        f'<div style="border-left:4px solid {color};padding:.35rem .55rem;'
                        f'background:#ffffff;border-radius:6px"><small>{label}</small><br>'
                        f'<strong style="color:{color}">{value}</strong></div>',
                        unsafe_allow_html=True,
                    )
            st.caption("Membership degree menyatakan derajat keanggotaan fuzzy, bukan probabilitas risiko.")

    with details_tab:
        if explanation is None:
            st.info("Tekan Predict Risk untuk menampilkan aktivasi aturan dan hasil agregasi aktual.")
        elif explanation.get("uncovered", False):
            st.info("Output agregat tidak menghasilkan centroid valid untuk input ini.")
        else:
            firing_rows = []
            for rule in engine.rules:
                info = explanation["rule_firing"][rule.rule_id]
                firing_rows.append(
                    {
                        "Rule": rule.rule_id,
                        "Antecedent": rule.expression,
                        "Consequent": rule.consequent,
                        "Firing strength": float(info["strength"]),
                        "Active": bool(info["active"]),
                    }
                )
            st.markdown("**Firing strength sembilan aturan**")
            st.dataframe(
                pd.DataFrame(firing_rows).style.format({"Firing strength": "{:.6f}"}),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                f"Maximum rule firing: {float(explanation['maximum_rule_firing']):.6f} · "
                f"Aggregated output area: {float(explanation['output_area']):.6g}"
            )
            if explanation.get("small_area_warning", False):
                st.warning("Luas agregat sangat kecil menurut diagnostik model; hasil tetap ditampilkan.")
            inference_fig = _inference_plot(engine, explanation)
            st.pyplot(inference_fig, width="stretch")
            plt.close(inference_fig)


if __name__ == "__main__":
    main()
