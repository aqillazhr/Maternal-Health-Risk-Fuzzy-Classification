"""Create reproducible stratified partitions without splitting identical profiles."""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "dataset" / "processed" / "maternal_risk_clean.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed" / "splits"
DEFAULT_REPORT = PROJECT_ROOT / "docs" / "checkpoints" / "checkpoint_1_split_verification.md"
RANDOM_STATE = 42
TEST_FRACTION = 0.20
VAL_FRACTION_OF_REMAINDER = 0.20
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none"}
IDENTITY_COLUMNS = {"Patient ID", "Name"}
TARGET_COLUMN = "Status"
FEATURE_COLUMNS = (
    "Age",
    "Body Temperature(F) ",
    "Heart rate(bpm)",
    "Systolic Blood Pressure(mm Hg)",
    "Diastolic Blood Pressure(mm Hg)",
    "BMI(kg/m 2)",
    "Blood Glucose(HbA1c)",
    "Blood Glucose(Fasting hour-mg/dl)",
)
EXPECTED_COLUMNS = (*FEATURE_COLUMNS, TARGET_COLUMN)
PARTITION_NAMES = ("train_fit", "val", "test")
CLASS_LABELS = {"high risk": "High Risk", "mid risk": "Mid Risk", "low risk": "Low Risk"}


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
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


def _validate_input(columns: list[str], rows: list[dict[str, str]]) -> None:
    if set(columns) != set(EXPECTED_COLUMNS) or len(columns) != len(EXPECTED_COLUMNS):
        raise ValueError("Skema dataset bersih tidak sesuai delapan fitur klinis dan target Status.")
    if IDENTITY_COLUMNS.intersection(columns):
        raise ValueError("Input mengandung kolom identitas; splitting dihentikan.")
    for column in columns:
        if any(row[column].strip().casefold() in MISSING_TOKENS for row in rows):
            raise ValueError(f"Missing value ditemukan pada kolom {column!r}; splitting dihentikan.")


def _group_profiles(rows: list[dict[str, str]]) -> dict[tuple[str, ...], list[dict[str, str]]]:
    """Group using exact source strings for the eight clinical fields only."""
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    labels_by_profile: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for row in rows:
        profile = tuple(row[column] for column in FEATURE_COLUMNS)
        groups[profile].append(row)
        labels_by_profile[profile].add(row[TARGET_COLUMN])
    conflicts = sum(1 for labels in labels_by_profile.values() if len(labels) != 1)
    if conflicts:
        raise ValueError(
            "Splitting dihentikan sebelum menulis partisi: "
            f"{conflicts} profil delapan fitur memiliki lebih dari satu label Status."
        )
    return dict(groups)


def _class_row_counts(groups: dict[tuple[str, ...], list[dict[str, str]]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for rows in groups.values():
        counts[rows[0][TARGET_COLUMN]] += len(rows)
    return counts


def _rounded_total(value: float) -> int:
    return math.floor(value + 0.5)


def _class_quotas(
    groups: dict[tuple[str, ...], list[dict[str, str]]],
    fraction: float,
    rng: random.Random,
) -> dict[str, int]:
    """Allocate a rounded row target across classes by largest remainder."""
    counts = _class_row_counts(groups)
    overall_target = _rounded_total(sum(counts.values()) * fraction)
    exact = {label: count * fraction for label, count in counts.items()}
    quotas = {label: math.floor(value) for label, value in exact.items()}
    remaining = overall_target - sum(quotas.values())
    # Randomize only equal fractional remainders; fixed seed keeps ties reproducible.
    labels = list(counts)
    rng.shuffle(labels)
    tie_order = {label: index for index, label in enumerate(labels)}
    order = sorted(
        counts,
        key=lambda label: (-(exact[label] - quotas[label]), tie_order[label]),
    )
    for label in order[:remaining]:
        quotas[label] += 1
    return quotas


def _choose_groups_for_class(
    group_keys: list[tuple[str, ...]],
    groups: dict[tuple[str, ...], list[dict[str, str]]],
    row_quota: int,
    rng: random.Random,
) -> set[tuple[str, ...]]:
    """Choose whole groups with an exact row quota when group sizes permit it."""
    if row_quota == 0:
        return set()
    candidates = list(group_keys)
    rng.shuffle(candidates)
    if row_quota > sum(len(groups[key]) for key in candidates):
        raise ValueError("Kuota kelas melebihi jumlah baris yang tersedia dalam grup.")

    # Suffix subset-sum bitsets establish whether each remaining quota is feasible.
    suffix: list[int] = [0] * (len(candidates) + 1)
    suffix[-1] = 1
    mask = (1 << (row_quota + 1)) - 1
    for index in range(len(candidates) - 1, -1, -1):
        weight = len(groups[candidates[index]])
        suffix[index] = (suffix[index + 1] | (suffix[index + 1] << weight)) & mask
    if not ((suffix[0] >> row_quota) & 1):
        raise ValueError(
            "Kuota stratifikasi tidak dapat dicapai tanpa membagi profil identik; "
            "proses dihentikan agar grup tidak dipecah."
        )

    selected: set[tuple[str, ...]] = set()
    remaining = row_quota
    for index, key in enumerate(candidates):
        weight = len(groups[key])
        can_exclude = bool((suffix[index + 1] >> remaining) & 1)
        can_include = remaining >= weight and bool((suffix[index + 1] >> (remaining - weight)) & 1)
        if can_include and can_exclude:
            include = bool(rng.getrandbits(1))
        else:
            include = can_include
        if include:
            selected.add(key)
            remaining -= weight
    if remaining != 0:
        raise RuntimeError("Kesalahan internal: sisa kuota grup tidak nol.")
    return selected


def _stratified_group_holdout(
    groups: dict[tuple[str, ...], list[dict[str, str]]],
    fraction: float,
    rng: random.Random,
) -> tuple[set[tuple[str, ...]], dict[str, int]]:
    quotas = _class_quotas(groups, fraction, rng)
    by_class: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for key, rows in groups.items():
        by_class[rows[0][TARGET_COLUMN]].append(key)
    selected: set[tuple[str, ...]] = set()
    for label in sorted(by_class):
        selected.update(_choose_groups_for_class(by_class[label], groups, quotas[label], rng))
    return selected, quotas


def _counter_for_rows(rows: list[dict[str, str]], columns: list[str]) -> Counter[tuple[str, ...]]:
    return Counter(tuple(row[column] for column in columns) for row in rows)


def _format_count(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _format_percent(value: float) -> str:
    return f"{value:.2f}%"


def split_dataset(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Path = DEFAULT_REPORT,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Stratify by class while assigning each exact feature profile as one group."""
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    report_path = report_path.resolve()
    source_columns, source_rows = _read_csv(input_path)
    _validate_input(source_columns, source_rows)
    groups = _group_profiles(source_rows)

    rng = random.Random(random_state)
    test_groups, test_quotas = _stratified_group_holdout(groups, TEST_FRACTION, rng)
    train_val_groups = {key: rows for key, rows in groups.items() if key not in test_groups}
    val_groups, val_quotas = _stratified_group_holdout(
        train_val_groups, VAL_FRACTION_OF_REMAINDER, rng
    )
    train_groups = set(train_val_groups).difference(val_groups)
    group_partition = {
        **{key: "test" for key in test_groups},
        **{key: "val" for key in val_groups},
        **{key: "train_fit" for key in train_groups},
    }
    if len(group_partition) != len(groups):
        raise RuntimeError("Tidak semua profil grup memperoleh tepat satu partisi.")

    partition_rows: dict[str, list[dict[str, str]]] = {
        name: [] for name in PARTITION_NAMES
    }
    for row in source_rows:
        profile = tuple(row[column] for column in FEATURE_COLUMNS)
        partition_rows[group_partition[profile]].append(row)

    # Verify all partitions before saving any of them.
    profile_sets = {
        name: {tuple(row[column] for column in FEATURE_COLUMNS) for row in rows}
        for name, rows in partition_rows.items()
    }
    for index, left in enumerate(PARTITION_NAMES):
        for right in PARTITION_NAMES[index + 1 :]:
            if profile_sets[left] & profile_sets[right]:
                raise RuntimeError("Verifikasi gagal: profil identik tersebar lintas partisi.")
    if sum(len(rows) for rows in partition_rows.values()) != len(source_rows):
        raise RuntimeError("Verifikasi gagal: jumlah baris partisi tidak sama dengan input.")
    combined_rows = [row for name in PARTITION_NAMES for row in partition_rows[name]]
    if _counter_for_rows(combined_rows, source_columns) != _counter_for_rows(source_rows, source_columns):
        raise RuntimeError("Verifikasi gagal: ada baris hilang atau masuk lebih dari sekali.")
    if IDENTITY_COLUMNS.intersection(source_columns):
        raise RuntimeError("Verifikasi gagal: kolom identitas ada pada file partisi.")
    for name, rows in partition_rows.items():
        if source_columns != list(EXPECTED_COLUMNS):
            raise RuntimeError("Verifikasi gagal: kolom output tidak sama dengan delapan fitur dan Status.")
        for column in source_columns:
            if any(row[column].strip().casefold() in MISSING_TOKENS for row in rows):
                raise RuntimeError(f"Verifikasi gagal: missing value ditemukan pada {name}, kolom {column!r}.")

    # Write only the requested 9 data columns. No group key is ever serialized.
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in PARTITION_NAMES:
        output_path = output_dir / f"{name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=source_columns, extrasaction="raise")
            writer.writeheader()
            writer.writerows(partition_rows[name])

    # Read saved partitions back and verify the serialized files too.
    saved_partitions: dict[str, list[dict[str, str]]] = {}
    for name in PARTITION_NAMES:
        saved_columns, saved_rows = _read_csv(output_dir / f"{name}.csv")
        if saved_columns != source_columns:
            raise RuntimeError(f"Verifikasi gagal: header {name} tidak cocok.")
        saved_partitions[name] = saved_rows
    saved_all = [row for name in PARTITION_NAMES for row in saved_partitions[name]]
    if _counter_for_rows(saved_all, source_columns) != _counter_for_rows(source_rows, source_columns):
        raise RuntimeError("Verifikasi file gagal: ada baris hilang atau masuk lebih dari sekali.")
    saved_profiles = {
        name: {tuple(row[column] for column in FEATURE_COLUMNS) for row in rows}
        for name, rows in saved_partitions.items()
    }
    for index, left in enumerate(PARTITION_NAMES):
        for right in PARTITION_NAMES[index + 1 :]:
            if saved_profiles[left] & saved_profiles[right]:
                raise RuntimeError("Verifikasi file gagal: profil identik lintas partisi.")

    overall_class_counts = Counter(row[TARGET_COLUMN] for row in source_rows)
    partition_metrics: dict[str, dict[str, Any]] = {}
    for name, rows in saved_partitions.items():
        class_counts = Counter(row[TARGET_COLUMN] for row in rows)
        class_proportions = {
            label: count / len(rows) if rows else 0.0 for label, count in class_counts.items()
        }
        overall_proportions = {
            label: count / len(source_rows) for label, count in overall_class_counts.items()
        }
        partition_metrics[name] = {
            "rows": len(rows),
            "percent": len(rows) / len(source_rows) * 100,
            "class_counts": dict(class_counts),
            "class_proportions": class_proportions,
            "overall_class_proportions": overall_proportions,
        }

    summary: dict[str, Any] = {
        "input_rows": len(source_rows),
        "input_columns": len(source_columns),
        "unique_profiles": len(groups),
        "random_state": random_state,
        "test_quotas": test_quotas,
        "val_quotas": val_quotas,
        "overall_class_counts": dict(overall_class_counts),
        "partitions": partition_metrics,
        "missing_by_partition": {
            name: sum(
                1
                for row in rows
                for column in source_columns
                if row[column].strip().casefold() in MISSING_TOKENS
            )
            for name, rows in saved_partitions.items()
        },
        "identity_columns_present": sorted(IDENTITY_COLUMNS.intersection(source_columns)),
        "profile_overlap": False,
        "row_multiset_preserved": True,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(summary, input_path, output_dir), encoding="utf-8")
    return summary


def _render_report(summary: dict[str, Any], input_path: Path, output_dir: Path) -> str:
    lines = [
        "# Checkpoint 1 — Verifikasi Data Splitting",
        "",
        f"**Input:** `{input_path.relative_to(PROJECT_ROOT)}`  ",
        f"**Direktori output:** `{output_dir.relative_to(PROJECT_ROOT)}`  ",
        f"**Seed:** `{summary['random_state']}`  ",
        "**Metode:** stratified holdout pada tingkat grup profil fitur identik; tidak dilakukan EDA atau preprocessing.",
        "",
        "Group key sementara dibentuk dari delapan fitur klinis menggunakan nilai CSV persis. `Status` dikecualikan dari key dan digunakan hanya untuk memeriksa konsistensi label/stratifikasi. Group key tidak disimpan ke file keluaran. Pengelompokan ini berdasarkan profil fitur identik, bukan identitas pasien.",
        "",
        "## Ukuran partisi",
        "",
        "| Partisi | Baris | Persentase aktual | Target nominal |",
        "|---|---:|---:|---:|",
    ]
    targets = {"train_fit": 64.0, "val": 16.0, "test": 20.0}
    for name in PARTITION_NAMES:
        metrics = summary["partitions"][name]
        lines.append(
            f"| `{name}` | {_format_count(metrics['rows'])} | {_format_percent(metrics['percent'])} | {targets[name]:.0f}% |"
        )
    lines.extend(
        [
            "",
            f"Total baris partisi: **{_format_count(sum(m['rows'] for m in summary['partitions'].values()))}** dari **{_format_count(summary['input_rows'])}** baris input.",
            "",
            "## Distribusi kelas dan perbandingan proporsi",
            "",
            "Kolom ‘proporsi kelas’ adalah persentase kelas di dalam partisi. Kolom ‘proporsi keseluruhan’ adalah persentase kelas pada dataset bersih sebelum split.",
            "",
            "| Partisi | Kelas | Jumlah | Proporsi kelas | Proporsi keseluruhan |",
            "|---|---|---:|---:|---:|",
        ]
    )
    class_order = ("High Risk", "Mid Risk", "Low Risk")
    normalized_labels = {label.casefold(): label for label in CLASS_LABELS.values()}
    for name in PARTITION_NAMES:
        metrics = summary["partitions"][name]
        counts = metrics["class_counts"]
        for display_label in class_order:
            raw_label = next(
                (key for key in counts if normalized_labels.get(key.strip().casefold()) == display_label),
                None,
            )
            count = counts.get(raw_label, 0) if raw_label is not None else 0
            within = count / metrics["rows"] * 100 if metrics["rows"] else 0.0
            overall = summary["overall_class_counts"].get(raw_label, 0) / summary["input_rows"] * 100
            lines.append(
                f"| `{name}` | {display_label} | {_format_count(count)} | {_format_percent(within)} | {_format_percent(overall)} |"
            )
    lines.extend(
        [
            "",
            "## Verifikasi integritas dan privasi",
            "",
            f"- Profil delapan fitur identik hanya memiliki satu kelas target sebelum split: **terverifikasi**; jumlah profil unik = {_format_count(summary['unique_profiles'])}.",
            "- Tidak ada profil identik tersebar lintas partisi: **terverifikasi**.",
            "- Tidak ada kolom identitas dalam input maupun file hasil; group key tidak menjadi kolom output: **terverifikasi**.",
            f"- Missing value pada setiap partisi: train_fit = {summary['missing_by_partition']['train_fit']}, val = {summary['missing_by_partition']['val']}, test = {summary['missing_by_partition']['test']}.",
            "- Multiset seluruh baris ketiga partisi sama persis dengan input; tidak ada baris hilang atau tergandakan lintas partisi: **terverifikasi**.",
            "- Seed tetap 42; splitting dapat dijalankan ulang melalui `python3 src/splitting.py`.",
            "",
            "## Catatan metodologis",
            "",
            "Pembagian test dilakukan lebih dahulu sebesar 20%; validation diambil sebesar 20% dari sisa 80%. Alokasi distratifikasi menurut `Status` pada tingkat grup profil. Bila ukuran grup membuat proporsi nominal tidak dapat dicapai, grup tidak dipecah dan persentase aktual di atas menjadi acuan. Pembagian berdasarkan profil identik tidak mewakili pengelompokan pasien; batasan bahwa pengaitan pasien/sesi tidak dapat diverifikasi dari CSV tetap berlaku.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random state (default: 42).")
    args = parser.parse_args()
    summary = split_dataset(random_state=args.seed)
    print(f"Seed: {summary['random_state']}; profil unik: {summary['unique_profiles']}.")
    for name in PARTITION_NAMES:
        metrics = summary["partitions"][name]
        print(f"{name}: {metrics['rows']} baris ({metrics['percent']:.2f}%). kelas={metrics['class_counts']}.")
    print("Verifikasi profil, kolom, missing value, dan kelengkapan baris selesai.")


if __name__ == "__main__":
    main()
