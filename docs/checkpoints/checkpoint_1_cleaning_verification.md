# Checkpoint 1 — Verifikasi Data Cleaning

**Sumber:** `dataset/raw/Mathernal_Risk.csv`\
**Hasil:** `dataset/processed/maternal_risk_clean.csv`\
**Status:** cleaning dan verifikasi selesai; tidak ada split, EDA, seleksi fitur, scaling, atau pemodelan.

CSV mentah tidak ditimpa. Kolom identitas tidak disertakan dalam output. Nilai numerik, satuan, dan label target dipertahankan seperti sumber; tidak dilakukan konversi.

## Ringkasan ukuran data

| Tahap | Baris | Kolom |
|---|---:|---:|
| Sebelum cleaning | 6.103 | 11 |
| Setelah cleaning | 6.058 | 9 |

## Kriteria dan baris yang dikeluarkan

| Kriteria | Jumlah baris |
|---|---:|
| Age > 100 tahun | 1 |
| Suhu < 95 °F atau > 105 °F | 43 |
| Diastolic BP < 50 mmHg | 1 |
| Gabungan baris unik | **45** |

Jumlah pasangan kriteria yang overlap: usia dan suhu = 0, usia dan diastolik = 0, suhu dan diastolik = 0. Tidak ada baris yang dihitung dua kali dalam gabungan penghapusan.

## Rentang fitur setelah cleaning

| Fitur | Minimum | Maksimum |
|---|---:|---:|
| `Age` | 15 | 48 |
| `Body Temperature(F)` | 95 | 104 |
| `Heart rate(bpm)` | 45 | 150 |
| `Systolic Blood Pressure(mm Hg)` | 90 | 169 |
| `Diastolic Blood Pressure(mm Hg)` | 57 | 142 |
| `BMI(kg/m 2)` | 14.9 | 27.9 |
| `Blood Glucose(HbA1c)` | 30 | 50 |
| `Blood Glucose(Fasting hour-mg/dl)` | 3.5 | 8.9 |

## Missing value setelah cleaning

| Kolom | Missing |
|---|---:|
| `Age` | 0 |
| `Body Temperature(F)` | 0 |
| `Heart rate(bpm)` | 0 |
| `Systolic Blood Pressure(mm Hg)` | 0 |
| `Diastolic Blood Pressure(mm Hg)` | 0 |
| `BMI(kg/m 2)` | 0 |
| `Blood Glucose(HbA1c)` | 0 |
| `Blood Glucose(Fasting hour-mg/dl)` | 0 |
| `Status` | 0 |

## Distribusi target

| Kelas | Jumlah |
|---|---:|
| High Risk | 2.016 |
| Mid Risk | 2.043 |
| Low Risk | 1.999 |

## Privasi dan profil fitur identik

- `Patient ID` dan `Name` tidak ada dalam header dataset hasil cleaning.
- Delapan fitur klinis dan kolom target `Status` dipertahankan; label tidak diubah.
- Profil fitur identik berulang: 1 grup, mencakup 2 baris (1 duplikasi berlebih). Semua baris yang lolos kriteria cleaning dipertahankan; tidak ada observasi dihapus karena profil identik.
- Profil fitur dengan label berbeda: 0.
- Nilai nama dan ID pasien tidak dicetak atau ditulis ke laporan.

## Keputusan dan batasan

Kriteria diterapkan persis seperti yang disepakati pada checkpoint 1. Target jumlah dan distribusi cocok dengan hasil aktual, sehingga output disimpan. Nilai pada dua fitur glukosa tetap dalam bentuk numerik asli tanpa konversi; satuan/definisinya masih belum terverifikasi. CSV mentah tetap utuh. Dataset ini belum di-split dan belum digunakan untuk analisis atau pemodelan.

Laporan ini berisi ringkasan agregat saja dan tidak memuat identitas atau contoh baris pasien.
