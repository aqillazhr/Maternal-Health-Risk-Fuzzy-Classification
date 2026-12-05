"""Descriptive EDA on train_fit only; writes CSV tables, PNG figures, and report."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "dataset/processed/splits/train_fit.csv"
FIGURES = ROOT / "outputs/figures"
TABLES = ROOT / "outputs/tables"
REPORT = ROOT / "docs/checkpoints/checkpoint_2_eda.md"
TARGET = "Status"
FEATURES = [
    "Age",
    "Body Temperature(F) ",
    "Heart rate(bpm)",
    "Systolic Blood Pressure(mm Hg)",
    "Diastolic Blood Pressure(mm Hg)",
    "BMI(kg/m 2)",
    "Blood Glucose(HbA1c)",
    "Blood Glucose(Fasting hour-mg/dl)",
]
LABELS = {
    "Age": "Usia (tahun)",
    "Body Temperature(F) ": "Suhu tubuh (°F)",
    "Heart rate(bpm)": "Detak jantung (bpm)",
    "Systolic Blood Pressure(mm Hg)": "Tekanan sistolik (mmHg)",
    "Diastolic Blood Pressure(mm Hg)": "Tekanan diastolik (mmHg)",
    "BMI(kg/m 2)": "BMI (kg/m²)",
    "Blood Glucose(HbA1c)": "HbA1c (unit belum jelas)",
    "Blood Glucose(Fasting hour-mg/dl)": "Glukosa puasa (unit belum jelas)",
}
CLASS_ORDER = ["low risk", "mid risk", "high risk"]
CLASS_LABELS = {"low risk": "Low Risk", "mid risk": "Mid Risk", "high risk": "High Risk"}
PALETTE = {"low risk": "#4c956c", "mid risk": "#e0a526", "high risk": "#c8553d"}


def fmt(value: object, digits: int = 2) -> str:
    """Format report numbers with Indonesian decimal and grouping separators."""
    if pd.isna(value):
        return "—"
    return f"{float(value):,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def save_tables(data: pd.DataFrame, numeric: pd.DataFrame) -> dict[str, pd.DataFrame]:
    describe = numeric.describe(percentiles=[0.25, 0.5, 0.75]).T
    describe = describe.rename(columns={"25%": "q1", "50%": "median", "75%": "q3"})
    describe["iqr"] = describe["q3"] - describe["q1"]
    describe["skewness"] = numeric.skew()
    describe["cv_percent"] = describe["std"] / describe["mean"].abs() * 100
    describe["tukey_outlier_count"] = [
        int(((numeric[column] < describe.loc[column, "q1"] - 1.5 * describe.loc[column, "iqr"]) |
             (numeric[column] > describe.loc[column, "q3"] + 1.5 * describe.loc[column, "iqr"])).sum())
        for column in FEATURES
    ]
    describe.index.name = "feature"
    describe = describe.rename_axis(index={None: "feature"}).reset_index()
    tukey = describe[["feature", "q1", "q3", "iqr", "tukey_outlier_count"]].copy()
    tukey["lower_fence"] = tukey["q1"] - 1.5 * tukey["iqr"]
    tukey["upper_fence"] = tukey["q3"] + 1.5 * tukey["iqr"]

    counts = data[TARGET].value_counts().reindex(CLASS_ORDER, fill_value=0)
    classes = pd.DataFrame({"status": [CLASS_LABELS[c] for c in CLASS_ORDER], "count": counts.values})
    classes["percent"] = classes["count"] / len(data) * 100

    grouped = data.groupby(TARGET, observed=False)[FEATURES].agg(["count", "mean", "median", "std", "min", "max"])
    grouped.index = grouped.index.str.casefold()
    grouped = grouped.reindex(CLASS_ORDER)
    grouped.columns = [f"{feature}__{stat}" for feature, stat in grouped.columns]
    grouped.insert(0, "status", [CLASS_LABELS[c] for c in grouped.index])
    grouped = grouped.reset_index(drop=True)

    correlations = numeric.corr(method="pearson")
    correlations.index.name = "feature"
    correlations = correlations.reset_index()

    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    outputs = {
        "eda_train_fit_descriptive_stats.csv": describe,
        "eda_train_fit_class_distribution.csv": classes,
        "eda_train_fit_class_feature_summary.csv": grouped,
        "eda_train_fit_correlation.csv": correlations,
        "eda_train_fit_tukey_outliers.csv": tukey,
    }
    for filename, table in outputs.items():
        table.to_csv(TABLES / filename, index=False, encoding="utf-8-sig")
    return {"stats": describe, "classes": classes, "grouped": grouped, "correlations": correlations}


def make_figures(data: pd.DataFrame, numeric: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=0.9)
    fig, axes = plt.subplots(4, 2, figsize=(13, 17))
    for feature, ax in zip(FEATURES, axes.flat):
        sns.histplot(data=numeric, x=feature, bins="auto", color="#336b87", edgecolor="white", ax=ax)
        ax.set(title=LABELS[feature], xlabel=LABELS[feature], ylabel="Jumlah")
    fig.suptitle("Distribusi fitur klinis — train_fit", fontsize=17, y=1.005)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_histograms.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    plot_data = data.copy()
    plot_data["_status_key"] = plot_data[TARGET].str.casefold()
    fig, axes = plt.subplots(4, 2, figsize=(14, 18))
    for feature, ax in zip(FEATURES, axes.flat):
        sns.boxplot(
            data=plot_data, x="_status_key", y=feature, order=CLASS_ORDER,
            hue="_status_key", hue_order=CLASS_ORDER, palette=PALETTE,
            legend=False, showfliers=True, ax=ax,
        )
        ax.set(title=LABELS[feature], xlabel="Kelas risiko", ylabel=LABELS[feature])
        ax.set_xticks(range(len(CLASS_ORDER)), [CLASS_LABELS[c] for c in CLASS_ORDER])
    fig.suptitle("Distribusi fitur menurut kelas risiko — train_fit", fontsize=17, y=1.005)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_boxplots_by_status.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    corr = numeric.corr(method="pearson")
    labels = [LABELS[f] for f in FEATURES]
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Korelasi Pearson antarfitur — train_fit", pad=16)
    ax.tick_params(axis="x", rotation=40)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_feature_correlation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_report(data: pd.DataFrame, numeric: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> str:
    stats = tables["stats"].set_index("feature")
    classes = tables["classes"]
    grouped = tables["grouped"]
    corr = numeric.corr(method="pearson")
    report = [
        "# Checkpoint 2 — EDA Deskriptif `train_fit`", "",
        "## Cakupan dan metode", "",
        f"Analisis hanya menggunakan `{INPUT.relative_to(ROOT)}` ({len(data):,} baris). Validation dan test tidak dibaca. Dataset tidak diubah. Tidak dilakukan feature engineering, scaling, normalisasi, seleksi fitur final, atau pemodelan. Analisis dan visualisasi dibuat dengan Pandas, NumPy, Matplotlib, dan Seaborn. Kuartil memakai interpolasi linear Pandas; standar deviasi adalah sampel (`ddof=1`); korelasi menggunakan Pearson.", "",
        "## Struktur dan tipe data", "",
        f"Ada {len(data):,} observasi, delapan fitur numerik, dan satu target kategorikal. Semua kolom memenuhi tipe yang diharapkan dan tidak mengandung missing value. Kolom identitas tidak terdapat pada input.", "",
        "| Kolom | Tipe | Missing |", "|---|---|---:|",
    ]
    for column in FEATURES:
        report.append(f"| `{column.rstrip()}` | {data[column].dtype} | {int(data[column].isna().sum())} |")
    report.append(f"| `{TARGET}` | {data[TARGET].dtype} / kategorikal | {int(data[TARGET].isna().sum())} |")
    report += ["", "## Statistik deskriptif", "", "| Fitur | Mean | Median | SD | Min | Q1 | Q3 | Maks | CV (%) | Skewness | Flag Tukey |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for feature in FEATURES:
        row = stats.loc[feature]
        report.append(f"| {LABELS[feature]} | {fmt(row['mean'])} | {fmt(row['median'])} | {fmt(row['std'])} | {fmt(row['min'])} | {fmt(row['q1'])} | {fmt(row['q3'])} | {fmt(row['max'])} | {fmt(row['cv_percent'])} | {fmt(row['skewness'])} | {int(row['tukey_outlier_count']):,} |")

    report += ["", "## Distribusi kelas target", "", "| Kelas | Jumlah | Persentase |", "|---|---:|---:|"]
    for _, row in classes.iterrows():
        report.append(f"| {row['status']} | {int(row['count']):,} | {fmt(row['percent'])}% |")

    report += ["", "## Pengamatan objektif", "", "### Distribusi, variasi, dan flag statistik", ""]
    for feature in FEATURES:
        row = stats.loc[feature]
        skew = row["skewness"]
        shape = "condong ke kanan" if skew > 0.5 else "condong ke kiri" if skew < -0.5 else "relatif simetris menurut skewness"
        report.append(f"- **{LABELS[feature]}:** rentang {fmt(row['min'])}–{fmt(row['max'])}; skewness {fmt(skew)} ({shape}); CV {fmt(row['cv_percent'])}%; {int(row['tukey_outlier_count']):,} nilai berada di luar pagar Tukey 1,5×IQR.")
    report += ["", "CV tertinggi adalah detak jantung; terendah adalah suhu tubuh. CV merupakan variasi relatif, sedangkan standar deviasi memakai skala asli dan tidak layak dibandingkan langsung antarfitur bersatuan berbeda.", "", "Flag Tukey merupakan indikator statistik, bukan bukti kesalahan atau alasan menghapus observasi. Jumlah flag suhu yang besar dapat timbul karena kuartil dan IQR suhu sangat rapat; amati histogram dan boxplot bersama-sama. Seluruh nilai tetap dipertahankan.", "", "### Perbedaan menurut kelas", "", "Median tiap kelas (Low / Mid / High Risk):", ""]
    for feature in FEATURES:
        key = feature + "__median"
        medians = grouped.set_index("status")[key]
        vals = [medians[CLASS_LABELS[c]] for c in CLASS_ORDER]
        ordering = "semua sama" if np.allclose(vals, vals[0]) else "tidak semua sama"
        report.append(f"- **{LABELS[feature]}:** {fmt(vals[0])} / {fmt(vals[1])} / {fmt(vals[2])} ({ordering}).")
    report += ["", "Untuk suhu, median ketiga kelas dapat sama sementara sebaran berbeda; boxplot menunjukkan rentang dan variasi antarkelas yang tidak tertangkap oleh median saja.", "", "### Korelasi antarfitur", ""]
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().sort_values(key=lambda s: s.abs(), ascending=False)
    for (left, right), value in upper.head(6).items():
        report.append(f"- {LABELS[left]} — {LABELS[right]}: Pearson r = {fmt(value, 3)}.")
    report += ["", "Heatmap dan koefisien merangkum asosiasi linear bivariat. Korelasi tidak membuktikan sebab-akibat dan dapat melewatkan pola non-linear.", "", "## Interpretasi", ""]
    report += [
        "- Usia dan detak jantung menunjukkan kemencengan ke kanan dan variasi relatif lebih tinggi daripada fitur lain menurut CV.",
        "- Suhu memiliki median yang sama di ketiga kelas, tetapi penyebarannya berbeda; khususnya variasi pada High Risk lebih besar. Ini pola deskriptif dan bukan bukti kausal.",
        "- Tekanan sistolik memiliki median yang berdekatan antarkelas. Tekanan diastolik memperlihatkan perbedaan median yang lebih terlihat, meski distribusi kelas tetap tumpang tindih.",
        "- BMI dan kedua fitur glukosa menunjukkan perbedaan median yang relatif kecil dalam ringkasan ini. Satuan HbA1c dan glukosa puasa masih belum terverifikasi; nilainya tidak dikonversi dan ambang klinis tidak diterapkan.",
        "- Flag Tukey pada suhu dan detak jantung perlu dibaca bersama bentuk distribusi dan konteks sumber. Tidak ada outlier yang dihapus atau dinyatakan salah pada tahap ini.",
        "", "Perbedaan distribusi terhadap label target bersifat deskriptif pada `train_fit`, bukan klaim bahwa fitur menyebabkan kelas risiko. EDA ini tidak digunakan untuk menilai performa model.",
        "", "## Usulan awal fitur untuk Mamdani", "",
        "Kandidat awal untuk dibahas, belum final: **tekanan diastolik, suhu tubuh, tekanan sistolik, usia, dan detak jantung**. Usulan menggabungkan relevansi klinis dengan pola deskriptif yang terlihat di `train_fit`; suhu menunjukkan perbedaan sebaran meski mediannya sama. Kedua fitur glukosa ditunda sebagai kandidat sampai satuannya dapat dipastikan. Keputusan input final menunggu tahap feature selection dan persetujuan pengguna.",
        "", "## Artefak", "",
        "Tabel CSV: `eda_train_fit_descriptive_stats.csv`, `eda_train_fit_class_distribution.csv`, `eda_train_fit_class_feature_summary.csv`, `eda_train_fit_correlation.csv`, dan `eda_train_fit_tukey_outliers.csv` di `outputs/tables/`.",
        "", "Grafik PNG 300 DPI: `eda_histograms.png`, `eda_boxplots_by_status.png`, `eda_feature_correlation.png` di `outputs/figures/`.", "",
    ]
    return "\n".join(report)


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Input EDA tidak ditemukan: {INPUT.relative_to(ROOT)}")
    data = pd.read_csv(INPUT)
    if len(data.columns) != 9 or set(data.columns) != set(FEATURES + [TARGET]):
        raise ValueError("Skema input harus tepat delapan fitur klinis dan target Status; identitas tidak diperbolehkan.")
    if data.isna().any().any():
        raise ValueError("Missing value ditemukan; EDA dihentikan tanpa mengubah data.")
    if not data[TARGET].astype(str).str.casefold().isin(CLASS_ORDER).all():
        raise ValueError("Label target di luar tiga kelas yang diharapkan.")
    numeric = data[FEATURES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Nilai non-finite ditemukan pada fitur numerik.")
    tables = save_tables(data, numeric)
    make_figures(data, numeric)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(build_report(data, numeric, tables), encoding="utf-8")
    print(f"EDA selesai: {len(data)} baris, {len(FEATURES)} fitur; hanya train_fit.")
    print(f"Laporan: {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
