# Checkpoint 2 — EDA Deskriptif `train_fit`

## Cakupan dan metode

Analisis hanya menggunakan `dataset/processed/splits/train_fit.csv` (3,877 baris). Validation dan test tidak dibaca. Dataset tidak diubah. Tidak dilakukan feature engineering, scaling, normalisasi, seleksi fitur final, atau pemodelan. Analisis dan visualisasi menggunakan Pandas, NumPy, Matplotlib, dan Seaborn. Kuartil menggunakan interpolasi linear Pandas, standar deviasi adalah sampel (`ddof=1`), korelasi menggunakan Pearson, dan flag outlier menggunakan pagar Tukey 1,5 × IQR.

## Struktur dan tipe data

Terdapat 3,877 observasi, delapan fitur numerik, dan satu target kategorikal. Tidak ada missing value. Kolom identitas tidak terdapat pada input.

| Kolom | Tipe | Missing |
|---|---|---:|
| `Age` | int64 | 0 |
| `Body Temperature(F)` | float64 | 0 |
| `Heart rate(bpm)` | int64 | 0 |
| `Systolic Blood Pressure(mm Hg)` | int64 | 0 |
| `Diastolic Blood Pressure(mm Hg)` | int64 | 0 |
| `BMI(kg/m 2)` | float64 | 0 |
| `Blood Glucose(HbA1c)` | int64 | 0 |
| `Blood Glucose(Fasting hour-mg/dl)` | float64 | 0 |
| `Status` | str / kategorikal | 0 |

## Statistik deskriptif fitur

| Fitur | Mean | Median | SD | Min | Q1 | Q3 | Maks | CV (%) | Skewness | Flag Tukey |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Usia (tahun) | 26,35 | 25,00 | 5,68 | 15,00 | 22,00 | 30,00 | 46,00 | 21,56 | 0,79 | 51 |
| Suhu tubuh (°F) | 98,70 | 98,60 | 1,34 | 95,00 | 98,60 | 98,80 | 104,00 | 1,36 | 0,85 | 1,094 |
| Detak jantung (bpm) | 86,39 | 81,00 | 22,84 | 45,00 | 72,00 | 91,00 | 150,00 | 26,44 | 1,11 | 495 |
| Tekanan sistolik (mmHg) | 129,45 | 128,00 | 17,09 | 93,00 | 120,00 | 141,00 | 169,00 | 13,20 | 0,23 | 0 |
| Tekanan diastolik (mmHg) | 87,43 | 87,00 | 7,66 | 57,00 | 82,00 | 92,00 | 125,00 | 8,76 | 0,12 | 85 |
| BMI (kg/m²) | 21,44 | 21,30 | 2,14 | 15,60 | 19,60 | 23,10 | 27,90 | 10,00 | 0,24 | 0 |
| HbA1c (unit belum jelas) | 37,89 | 38,00 | 4,41 | 30,00 | 34,00 | 41,00 | 50,00 | 11,64 | 0,42 | 0 |
| Glukosa puasa (unit belum jelas) | 5,50 | 5,70 | 0,90 | 3,50 | 4,80 | 6,00 | 8,20 | 16,42 | -0,03 | 17 |

## Distribusi target

| Kelas | Jumlah | Persentase |
|---|---:|---:|
| Low Risk | 1,279 | 32,99% |
| Mid Risk | 1,307 | 33,71% |
| High Risk | 1,291 | 33,30% |

## Pengamatan objektif

### Distribusi, variasi, dan flag statistik

- **Usia (tahun):** rentang 15,00–46,00; skewness 0,79 (condong ke kanan); CV 21,56%; 51 nilai di luar pagar Tukey 1,5×IQR.
- **Suhu tubuh (°F):** rentang 95,00–104,00; skewness 0,85 (condong ke kanan); CV 1,36%; 1,094 nilai di luar pagar Tukey 1,5×IQR.
- **Detak jantung (bpm):** rentang 45,00–150,00; skewness 1,11 (condong ke kanan); CV 26,44%; 495 nilai di luar pagar Tukey 1,5×IQR.
- **Tekanan sistolik (mmHg):** rentang 93,00–169,00; skewness 0,23 (relatif simetris menurut skewness); CV 13,20%; 0 nilai di luar pagar Tukey 1,5×IQR.
- **Tekanan diastolik (mmHg):** rentang 57,00–125,00; skewness 0,12 (relatif simetris menurut skewness); CV 8,76%; 85 nilai di luar pagar Tukey 1,5×IQR.
- **BMI (kg/m²):** rentang 15,60–27,90; skewness 0,24 (relatif simetris menurut skewness); CV 10,00%; 0 nilai di luar pagar Tukey 1,5×IQR.
- **HbA1c (unit belum jelas):** rentang 30,00–50,00; skewness 0,42 (relatif simetris menurut skewness); CV 11,64%; 0 nilai di luar pagar Tukey 1,5×IQR.
- **Glukosa puasa (unit belum jelas):** rentang 3,50–8,20; skewness -0,03 (relatif simetris menurut skewness); CV 16,42%; 17 nilai di luar pagar Tukey 1,5×IQR.

CV tertinggi adalah detak jantung; terendah adalah suhu. CV merupakan variasi relatif, sedangkan standar deviasi memakai skala asli dan tidak layak dibandingkan langsung antarfitur dengan satuan berbeda.

Flag Tukey merupakan indikator statistik, bukan bukti kesalahan atau alasan menghapus observasi. Jumlah flag suhu yang tinggi dapat muncul karena kuartil dan IQR suhu rapat; histogram dan boxplot perlu dibaca bersama. Seluruh nilai tetap dipertahankan.

### Median fitur per kelas

Median tiap kelas (Low / Mid / High Risk):

- **Usia (tahun):** 24,00 / 27,00 / 26,00 (tidak semua sama).
- **Suhu tubuh (°F):** 98,60 / 98,60 / 98,60 (semua sama).
- **Detak jantung (bpm):** 78,00 / 82,00 / 91,00 (tidak semua sama).
- **Tekanan sistolik (mmHg):** 127,00 / 129,00 / 127,00 (tidak semua sama).
- **Tekanan diastolik (mmHg):** 84,00 / 89,00 / 88,00 (tidak semua sama).
- **BMI (kg/m²):** 20,90 / 21,50 / 21,60 (tidak semua sama).
- **HbA1c (unit belum jelas):** 37,00 / 38,00 / 38,00 (tidak semua sama).
- **Glukosa puasa (unit belum jelas):** 5,20 / 5,80 / 5,70 (tidak semua sama).

Untuk suhu, median ketiga kelas sama sementara sebaran berbeda; boxplot menunjukkan variasi antarkelas yang tidak tertangkap oleh median saja.

### Korelasi antarfitur

- Detak jantung (bpm) — Tekanan diastolik (mmHg): Pearson r = 0,289.
- Tekanan sistolik (mmHg) — Tekanan diastolik (mmHg): Pearson r = 0,238.
- Detak jantung (bpm) — Tekanan sistolik (mmHg): Pearson r = 0,216.
- Tekanan diastolik (mmHg) — BMI (kg/m²): Pearson r = 0,184.
- Usia (tahun) — Tekanan diastolik (mmHg): Pearson r = 0,160.
- Usia (tahun) — Detak jantung (bpm): Pearson r = 0,160.

Korelasi merangkum asosiasi linear bivariat. Korelasi tidak membuktikan sebab-akibat dan dapat melewatkan pola non-linear.

## Interpretasi

- Usia dan detak jantung menunjukkan kemencengan ke kanan dan variasi relatif tertinggi di antara fitur menurut CV.
- Suhu memiliki median sama di ketiga kelas, tetapi sebarannya berbeda; variasi pada High Risk paling besar. Ini pola deskriptif, bukan bukti kausal.
- Median tekanan sistolik berdekatan antarkelas. Tekanan diastolik memiliki perbedaan median yang lebih terlihat, meskipun distribusi kelas tetap tumpang tindih.
- BMI dan fitur glukosa menunjukkan perbedaan median yang relatif kecil. Satuan HbA1c dan glukosa puasa belum terverifikasi; nilai tidak dikonversi dan ambang klinis tidak diterapkan.
- Flag Tukey pada suhu dan detak jantung perlu ditinjau bersama bentuk distribusi dan konteks sumber. Tidak ada outlier yang dihapus atau dinyatakan salah.

Perbedaan distribusi terhadap label target bersifat deskriptif pada `train_fit`, bukan klaim bahwa fitur menyebabkan kelas risiko. EDA ini tidak digunakan untuk menilai performa model.

## Usulan awal fitur untuk Mamdani

Kandidat awal untuk dibahas, belum final: **tekanan diastolik, suhu tubuh, tekanan sistolik, usia, dan detak jantung**. Usulan mempertimbangkan pola deskriptif `train_fit` dan relevansi klinis; suhu menunjukkan perbedaan sebaran meski mediannya sama. Kedua fitur glukosa ditunda sampai satuannya dapat dipastikan. Keputusan input final menunggu tahap feature selection dan persetujuan pengguna.

## Artefak

Tabel CSV: `eda_train_fit_descriptive_stats.csv`, `eda_train_fit_class_distribution.csv`, `eda_train_fit_class_feature_summary.csv`, `eda_train_fit_correlation.csv`, dan `eda_train_fit_tukey_outliers.csv` di `outputs/tables/`.

Grafik PNG 300 DPI: `eda_histograms.png`, `eda_boxplots_by_status.png`, `eda_feature_correlation.png` di `outputs/figures/`.


## Korelasi Spearman fitur dengan target ordinal

Analisis tambahan hanya memakai `dataset/processed/splits/train_fit.csv` (3,877 baris train_fit). Target dipetakan sementara sebagai Low Risk = 0, Mid Risk = 1, High Risk = 2 untuk menghitung peringkat Spearman. Label `Status` pada dataset tidak diubah. Korelasi ini mengukur arah dan kekuatan hubungan monoton, bukan sebab-akibat.

Seluruh delapan koefisien bernilai positif: nilai fitur yang lebih tinggi cenderung beriringan dengan label ordinal lebih tinggi pada data ini. Koefisien dengan magnitudo terbesar adalah **Tekanan diastolik (mmHg)** (rho = 0.2800); yang terkecil adalah **Tekanan sistolik (mmHg)** (rho = 0.0333). Nilai magnitudo diamati tanpa ambang klinis universal; bahkan nilai terbesar perlu ditafsirkan hati-hati sebagai asosiasi monoton, bukan hubungan kuat atau kepentingan klinis otomatis.

Tabel berikut merangking semua fitur berdasarkan |rho| Spearman dengan target ordinal:

| Peringkat | Fitur | rho Spearman | |rho| | Arah |
|---:|---|---:|---:|---|
| 1 | Tekanan diastolik (mmHg) | 0.2800 | 0.2800 | positif |
| 2 | Glukosa puasa (unit belum jelas) | 0.2603 | 0.2603 | positif |
| 3 | Detak jantung (bpm) | 0.1855 | 0.1855 | positif |
| 4 | Suhu tubuh (°F) | 0.1669 | 0.1669 | positif |
| 5 | Usia (tahun) | 0.1656 | 0.1656 | positif |
| 6 | HbA1c (unit belum jelas) | 0.1488 | 0.1488 | positif |
| 7 | BMI (kg/m²) | 0.1098 | 0.1098 | positif |
| 8 | Tekanan sistolik (mmHg) | 0.0333 | 0.0333 | positif |

Matriks korelasi Spearman lengkap 9 × 9 (delapan fitur dan `Status` ordinal):

| Variabel | Usia (tahun) | Suhu tubuh (°F) | Detak jantung (bpm) | Tekanan sistolik (mmHg) | Tekanan diastolik (mmHg) | BMI (kg/m²) | HbA1c (unit belum jelas) | Glukosa puasa (unit belum jelas) | Status (ordinal) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Usia (tahun) | 1.000 | 0.013 | 0.138 | -0.080 | 0.196 | 0.158 | 0.128 | 0.072 | 0.166 |
| Suhu tubuh (°F) | 0.013 | 1.000 | -0.097 | 0.022 | -0.003 | 0.079 | 0.072 | 0.070 | 0.167 |
| Detak jantung (bpm) | 0.138 | -0.097 | 1.000 | 0.206 | 0.289 | 0.134 | 0.055 | 0.066 | 0.185 |
| Tekanan sistolik (mmHg) | -0.080 | 0.022 | 0.206 | 1.000 | 0.147 | 0.017 | 0.081 | -0.090 | 0.033 |
| Tekanan diastolik (mmHg) | 0.196 | -0.003 | 0.289 | 0.147 | 1.000 | 0.215 | 0.118 | 0.118 | 0.280 |
| BMI (kg/m²) | 0.158 | 0.079 | 0.134 | 0.017 | 0.215 | 1.000 | 0.059 | -0.009 | 0.110 |
| HbA1c (unit belum jelas) | 0.128 | 0.072 | 0.055 | 0.081 | 0.118 | 0.059 | 1.000 | 0.024 | 0.149 |
| Glukosa puasa (unit belum jelas) | 0.072 | 0.070 | 0.066 | -0.090 | 0.118 | -0.009 | 0.024 | 1.000 | 0.260 |
| Status (ordinal) | 0.166 | 0.167 | 0.185 | 0.033 | 0.280 | 0.110 | 0.149 | 0.260 | 1.000 |

Heatmap matriks lengkap disimpan di `outputs/figures/eda_feature_target_spearman.png`; tabel korelasi fitur-target 8 × 1 dan peringkat disimpan di `outputs/tables/eda_train_fit_feature_target_spearman.csv`. Matriks ini melengkapi heatmap Pearson antarfitur yang sudah ada dan tidak menggantikan atau mengubahnya.

Pola Spearman bersifat monoton. Ini berbeda dari uji Kruskal–Wallis pada tahap feature selection, yang menguji perbedaan distribusi omnibus antar kelas; pola yang tidak monoton dapat menghasilkan perbedaan kekuatan atau peringkat. Tidak ada fitur yang dipilih final berdasarkan korelasi ini. Satuan/definisi glukosa tetap belum terverifikasi dan tidak dikonversi.
