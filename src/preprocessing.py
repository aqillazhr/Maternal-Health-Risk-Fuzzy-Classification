"""Clean and verify the maternal-risk source CSV without modifying the raw file."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "dataset" / "raw" / "Mathernal_Risk.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "dataset" / "processed" / "maternal_risk_clean.csv"
DEFAULT_REPORT = PROJECT_ROOT / "docs" / "checkpoints" / "checkpoint_1_cleaning_verification.md"

IDENTITY_COLUMNS = ("Patient ID", "Name")
TARGET_COLUMN = "Status"
CLINICAL_FEATURES = (
    "Age",
    "Body Temperature(F) ",
    "Heart rate(bpm)",
    "Systolic Blood Pressure(mm Hg)",
    "Diastolic Blood Pressure(mm Hg)",
    "BMI(kg/m 2)",
    "Blood Glucose(HbA1c)",
    "Blood Glucose(Fasting hour-mg/dl)",
)
OUTPUT_COLUMNS = (*CLINICAL_FEATURES, TARGET_COLUMN)
EXPECTED_CRITERION_COUNTS = {"age": 1, "temperature": 43, "diastolic": 1}
EXPECTED_REMOVED_UNIQUE = 45
EXPECTED_CLASS_COUNTS = {"high risk": 2016, "mid risk": 2043, "low risk": 1999}
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none"}


def _number(value: str, column: str, row_number: int) -> float:
    """Parse a numeric cell without exposing its value in any error message."""
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Nilai pada kolom {column!r} bukan numerik (baris data {row_number})."
        ) from exc


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV and reject malformed row widths without printing row contents."""
    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames:
            raise ValueError("CSV tidak memiliki header.")
        columns = list(reader.fieldnames)
        rows: list[dict[str, str]] = []
        for row_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Jumlah sel tidak konsisten pada baris data {row_number}.")
            rows.append({column: row[column] for column in columns})
    return columns, rows


def _format_number(value: float) -> str:
    """Format aggregate numeric summaries compactly."""
    return f"{value:g}"


def _count_missing(rows: list[dict[str, str]], columns: list[str]) -> dict[str, int]:
    return {
        column: sum(row[column].strip().casefold() in MISSING_TOKENS for row in rows)
        for column in columns
    }


def _profile_counter(rows: list[dict[str, str]]) -> Counter[tuple[str, ...]]:
    return Counter(tuple(row[column] for column in CLINICAL_FEATURES) for row in rows)


def _validate_schema(columns: list[str]) -> None:
    required = set((*IDENTITY_COLUMNS, *OUTPUT_COLUMNS))
    missing = sorted(required.difference(columns))
    if missing:
        # Missing column names are schema metadata, not patient values.
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing!r}")
    if len(columns) != 11:
        raise ValueError(f"Skema sumber berubah: diharapkan 11 kolom, ditemukan {len(columns)}.")


def clean_and_verify(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
) -> dict[str, Any]:
    """Apply article criteria, remove identity columns, and verify saved aggregates.

    Raw rows and labels are never edited. The output is written only after all
    expected removal counts and target class counts have been checked.
    """
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    report_path = report_path.resolve()
    if input_path == output_path:
        raise ValueError("File keluaran tidak boleh menimpa CSV mentah.")

    source_columns, source_rows = _read_csv(input_path)
    _validate_schema(source_columns)

    flagged_age: set[int] = set()
    flagged_temperature: set[int] = set()
    flagged_diastolic: set[int] = set()
    for index, row in enumerate(source_rows):
        row_number = index + 2
        if _number(row["Age"], "Age", row_number) > 100:
            flagged_age.add(index)
        temperature = _number(row["Body Temperature(F) "], "Body Temperature(F) ", row_number)
        if temperature < 95 or temperature > 105:
            flagged_temperature.add(index)
        if _number(
            row["Diastolic Blood Pressure(mm Hg)"],
            "Diastolic Blood Pressure(mm Hg)",
            row_number,
        ) < 50:
            flagged_diastolic.add(index)

    flagged_union = flagged_age | flagged_temperature | flagged_diastolic
    criterion_counts = {
        "age": len(flagged_age),
        "temperature": len(flagged_temperature),
        "diastolic": len(flagged_diastolic),
    }
    overlaps = {
        "age_and_temperature": len(flagged_age & flagged_temperature),
        "age_and_diastolic": len(flagged_age & flagged_diastolic),
        "temperature_and_diastolic": len(flagged_temperature & flagged_diastolic),
    }

    retained_source_rows = [row for index, row in enumerate(source_rows) if index not in flagged_union]
    class_counts = Counter(row[TARGET_COLUMN].strip().casefold() for row in retained_source_rows)
    if criterion_counts != EXPECTED_CRITERION_COUNTS or len(flagged_union) != EXPECTED_REMOVED_UNIQUE:
        raise ValueError(
            "Cleaning dihentikan sebelum menulis output: jumlah kriteria tidak sesuai audit. "
            f"Terkumpul={criterion_counts}; gabungan unik={len(flagged_union)}."
        )
    if dict(class_counts) != EXPECTED_CLASS_COUNTS:
        raise ValueError(
            "Cleaning dihentikan sebelum menulis output: distribusi target setelah kriteria "
            f"berbeda dari target verifikasi. Distribusi aktual={dict(class_counts)}."
        )

    # Verify that identical clinical profiles are retained exactly as many times
    # as they occur among non-flagged source rows. This does not group patients.
    source_profile_counts = _profile_counter(retained_source_rows)
    source_profile_label_counts = Counter(
        (tuple(row[column] for column in CLINICAL_FEATURES), row[TARGET_COLUMN])
        for row in retained_source_rows
    )

    output_rows = [{column: row[column] for column in OUTPUT_COLUMNS} for row in retained_source_rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=OUTPUT_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(output_rows)

    output_columns, saved_rows = _read_csv(output_path)
    if output_columns != list(OUTPUT_COLUMNS):
        raise ValueError("Verifikasi gagal: header output tidak sesuai delapan fitur dan target.")
    if _profile_counter(saved_rows) != source_profile_counts:
        raise ValueError("Verifikasi gagal: jumlah profil fitur identik berubah pada output.")
    saved_profile_label_counts = Counter(
        (tuple(row[column] for column in CLINICAL_FEATURES), row[TARGET_COLUMN])
        for row in saved_rows
    )
    if saved_profile_label_counts != source_profile_label_counts:
        raise ValueError("Verifikasi gagal: profil fitur/label tidak dipertahankan pada output.")

    missing_counts = _count_missing(saved_rows, output_columns)
    ranges: dict[str, tuple[float, float]] = {}
    for column in CLINICAL_FEATURES:
        values = [_number(row[column], column, index + 2) for index, row in enumerate(saved_rows)]
        ranges[column] = (min(values), max(values))
    output_class_counts = Counter(row[TARGET_COLUMN].strip().casefold() for row in saved_rows)
    profile_groups = sum(1 for count in _profile_counter(saved_rows).values() if count > 1)
    repeated_profile_rows = sum(count for count in _profile_counter(saved_rows).values() if count > 1)
    duplicate_excess = sum(count - 1 for count in _profile_counter(saved_rows).values() if count > 1)
    conflicting_profiles: dict[tuple[str, ...], set[str]] = {}
    for row in saved_rows:
        profile = tuple(row[column] for column in CLINICAL_FEATURES)
        conflicting_profiles.setdefault(profile, set()).add(row[TARGET_COLUMN])
    conflict_count = sum(1 for labels in conflicting_profiles.values() if len(labels) > 1)

    summary: dict[str, Any] = {
        "input_rows": len(source_rows),
        "input_columns": len(source_columns),
        "output_rows": len(saved_rows),
        "output_columns": len(output_columns),
        "criterion_counts": criterion_counts,
        "overlap_counts": overlaps,
        "removed_unique": len(flagged_union),
        "class_counts": dict(output_class_counts),
        "ranges": ranges,
        "missing_counts": missing_counts,
        "identity_columns_present": [column for column in IDENTITY_COLUMNS if column in output_columns],
        "repeated_profile_groups": profile_groups,
        "rows_in_repeated_profiles": repeated_profile_rows,
        "repeated_profile_excess": duplicate_excess,
        "conflicting_label_profiles": conflict_count,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(summary, input_path, output_path), encoding="utf-8")
    return summary


def _render_report(summary: dict[str, Any], input_path: Path, output_path: Path) -> str:
    class_labels = (("high risk", "High Risk"), ("mid risk", "Mid Risk"), ("low risk", "Low Risk"))
    lines = [
        "# Checkpoint 1 — Verifikasi Data Cleaning",
        "",
        f"**Sumber:** `{input_path.relative_to(PROJECT_ROOT)}`  ",
        f"**Hasil:** `{output_path.relative_to(PROJECT_ROOT)}`  ",
        "**Status:** cleaning dan verifikasi selesai; tidak ada split, EDA, seleksi fitur, scaling, atau pemodelan.",
        "",
        "CSV mentah tidak ditimpa. Kolom identitas tidak disertakan dalam output. Nilai numerik, satuan, dan label target dipertahankan seperti sumber; tidak dilakukan konversi.",
        "",
        "## Ringkasan ukuran data",
        "",
        "| Tahap | Baris | Kolom |",
        "|---|---:|---:|",
        f"| Sebelum cleaning | {summary['input_rows']:,} | {summary['input_columns']} |".replace(",", "."),
        f"| Setelah cleaning | {summary['output_rows']:,} | {summary['output_columns']} |".replace(",", "."),
        "",
        "## Kriteria dan baris yang dikeluarkan",
        "",
        "| Kriteria | Jumlah baris |",
        "|---|---:|",
        f"| Age > 100 tahun | {summary['criterion_counts']['age']} |",
        f"| Suhu < 95 °F atau > 105 °F | {summary['criterion_counts']['temperature']} |",
        f"| Diastolic BP < 50 mmHg | {summary['criterion_counts']['diastolic']} |",
        f"| Gabungan baris unik | **{summary['removed_unique']}** |",
        "",
        "Jumlah pasangan kriteria yang overlap: "
        + ", ".join(
            f"{label} = {summary['overlap_counts'][key]}"
            for key, label in (
                ("age_and_temperature", "usia dan suhu"),
                ("age_and_diastolic", "usia dan diastolik"),
                ("temperature_and_diastolic", "suhu dan diastolik"),
            )
        )
        + ". Tidak ada baris yang dihitung dua kali dalam gabungan penghapusan.",
        "",
        "## Rentang fitur setelah cleaning",
        "",
        "| Fitur | Minimum | Maksimum |",
        "|---|---:|---:|",
    ]
    for feature, (minimum, maximum) in summary["ranges"].items():
        lines.append(f"| `{feature.strip()}` | {_format_number(minimum)} | {_format_number(maximum)} |")
    lines.extend(["", "## Missing value setelah cleaning", "", "| Kolom | Missing |", "|---|---:|"])
    for column, count in summary["missing_counts"].items():
        lines.append(f"| `{column.strip()}` | {count} |")
    lines.extend(["", "## Distribusi target", "", "| Kelas | Jumlah |", "|---|---:|"])
    for key, label in class_labels:
        lines.append(f"| {label} | {summary['class_counts'].get(key, 0):,} |".replace(",", "."))
    lines.extend(
        [
            "",
            "## Privasi dan profil fitur identik",
            "",
            "- `Patient ID` dan `Name` tidak ada dalam header dataset hasil cleaning.",
            "- Delapan fitur klinis dan kolom target `Status` dipertahankan; label tidak diubah.",
            f"- Profil fitur identik berulang: {summary['repeated_profile_groups']} grup, mencakup {summary['rows_in_repeated_profiles']} baris ({summary['repeated_profile_excess']} duplikasi berlebih). Semua baris yang lolos kriteria cleaning dipertahankan; tidak ada observasi dihapus karena profil identik.",
            f"- Profil fitur dengan label berbeda: {summary['conflicting_label_profiles']}.",
            "- Nilai nama dan ID pasien tidak dicetak atau ditulis ke laporan.",
            "",
            "## Keputusan dan batasan",
            "",
            "Kriteria diterapkan persis seperti yang disepakati pada checkpoint 1. Target jumlah dan distribusi cocok dengan hasil aktual, sehingga output disimpan. Nilai pada dua fitur glukosa tetap dalam bentuk numerik asli tanpa konversi; satuan/definisinya masih belum terverifikasi. CSV mentah tetap utuh. Dataset ini belum di-split dan belum digunakan untuk analisis atau pemodelan.",
            "",
            "Laporan ini berisi ringkasan agregat saja dan tidak memuat identitas atau contoh baris pasien.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    summary = clean_and_verify()
    print(f"Cleaning selesai: {summary['input_rows']} -> {summary['output_rows']} baris.")
    print(f"Kriteria: {summary['criterion_counts']}; gabungan unik: {summary['removed_unique']}.")
    print(f"Output memiliki {summary['output_columns']} kolom; kolom identitas tersisa: {summary['identity_columns_present']}.")
    print("Verifikasi distribusi target, missing value, rentang, dan retensi profil selesai.")


if __name__ == "__main__":
    main()
