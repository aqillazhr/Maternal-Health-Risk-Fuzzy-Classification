# Checkpoint 3 — Preprocessing dan Feature Selection

## Status dan ruang lingkup

Evaluasi menggunakan `dataset/processed/splits/train_fit.csv` saja (3,877 baris). Delapan fitur klinis dan target `Status` divalidasi; validation/test tidak dibaca. Tidak ada observasi atau fitur yang dihapus, data sumber tidak diubah, tidak ada scaler final yang diterapkan/di-fit ke dataset keluaran, dan tidak dijalankan FCM, Mamdani, PSO atau baseline.

Library: Pandas, NumPy, SciPy (`kruskal`) dan scikit-learn (`StandardScaler`, `RobustScaler`, `MinMaxScaler`). Analisis kelas memakai Kruskal–Wallis, koreksi Holm pada delapan uji omnibus, rank epsilon-squared `H/(N−1)`, statistik deskriptif per kelas, serta korelasi Pearson dan Spearman untuk redundansi.

## Validasi sebelum preprocessing

Data aktual: 3,877 × 9; delapan fitur numerik; missing value 0; nilai non-finite fitur 0. Distribusi target tetap Low 1,279, Mid 1,307, High 1,291. Tidak dilakukan imputasi, filtering, atau penghapusan.

## Evaluasi perbedaan distribusi kelas dan kandidat fitur

P-value omnibus dikoreksi dengan Holm untuk delapan fitur. Epsilon-squared rank memberi ukuran efek; nilainya perlu ditafsirkan bersama distribusi kelas, kualitas pengukuran, relevansi klinis, serta ketidakpastian independensi baris. P-value kecil sendiri bukan bukti kepentingan praktis. Uji omnibus tidak mengidentifikasi pasangan kelas yang berbeda.

| Fitur | H | p Holm | epsilon² rank | Median Low / Mid / High | Pasangan Pearson terkuat | Usulan status |
|---|---:|---:|---:|---:|---|---|
| Usia (tahun) | 210,0184 | 1.490e-45 | 0,0542 | 24,00 / 27,00 / 26,00 | Diastolic Blood Pressure(mm Hg) (0,160) | Kandidat sementara |
| Suhu tubuh (°F) | 108,3218 | 1.203e-23 | 0,0279 | 98,60 / 98,60 / 98,60 | Age (0,124) | Kandidat sementara dengan kehati-hatian |
| Detak jantung (bpm) | 141,8947 | 7.708e-31 | 0,0366 | 78,00 / 82,00 / 91,00 | Diastolic Blood Pressure(mm Hg) (0,289) | Kandidat sementara |
| Tekanan sistolik (mmHg) | 8,9180 | 1.157e-02 | 0,0023 | 127,00 / 129,00 / 127,00 | Diastolic Blood Pressure(mm Hg) (0,238) | Alternatif untuk dibahas; belum diprioritaskan lokal |
| Tekanan diastolik (mmHg) | 390,6348 | 1.047e-84 | 0,1008 | 84,00 / 89,00 / 88,00 | Heart rate(bpm) (0,289) | Kandidat sementara prioritas |
| BMI (kg/m²) | 51,2078 | 1.518e-11 | 0,0132 | 20,90 / 21,50 / 21,60 | Diastolic Blood Pressure(mm Hg) (0,184) | Kandidat sementara untuk tetap dievaluasi |
| HbA1c (unit belum terverifikasi) | 100,7356 | 4.006e-22 | 0,0260 | 37,00 / 38,00 / 38,00 | Age (0,121) | Ditunda sampai definisi/satuan diklarifikasi |
| Glukosa puasa (unit belum terverifikasi) | 403,5851 | 1.844e-87 | 0,1041 | 5,20 / 5,80 / 5,70 | Diastolic Blood Pressure(mm Hg) (0,089) | Ditunda sampai definisi/satuan diklarifikasi |

### Statistik semua fitur dalam setiap kelas

| Kelas | Fitur | n | Mean | Median | SD sampel | Q1 | Q3 | IQR | Min | Maks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Low Risk | Usia (tahun) | 1,279 | 24,2322 | 24,00 | 3,1227 | 22,00 | 27,00 | 5,00 | 19,00 | 30,00 |
| Mid Risk | Usia (tahun) | 1,307 | 27,3887 | 27,00 | 5,0958 | 22,00 | 32,00 | 10,00 | 19,00 | 36,00 |
| High Risk | Usia (tahun) | 1,291 | 27,4082 | 26,00 | 7,3736 | 22,00 | 33,00 | 11,00 | 15,00 | 46,00 |
| Low Risk | Suhu tubuh (°F) | 1,279 | 98,5997 | 98,60 | 0,0112 | 98,60 | 98,60 | 0,00 | 98,20 | 98,60 |
| Mid Risk | Suhu tubuh (°F) | 1,307 | 98,5621 | 98,60 | 0,9714 | 98,60 | 98,80 | 0,20 | 95,10 | 101,90 |
| High Risk | Suhu tubuh (°F) | 1,291 | 98,9370 | 98,60 | 2,0831 | 97,80 | 100,00 | 2,20 | 95,00 | 104,00 |
| Low Risk | Detak jantung (bpm) | 1,279 | 78,2682 | 78,00 | 5,9544 | 73,00 | 84,00 | 11,00 | 70,00 | 90,00 |
| Mid Risk | Detak jantung (bpm) | 1,307 | 86,4047 | 82,00 | 17,9279 | 74,00 | 89,50 | 15,50 | 61,00 | 139,00 |
| High Risk | Detak jantung (bpm) | 1,291 | 94,4299 | 91,00 | 32,8135 | 67,00 | 126,00 | 59,00 | 45,00 | 150,00 |
| Low Risk | Tekanan sistolik (mmHg) | 1,279 | 127,7193 | 127,00 | 6,3621 | 121,00 | 133,00 | 12,00 | 120,00 | 141,00 |
| Mid Risk | Tekanan sistolik (mmHg) | 1,307 | 129,6396 | 129,00 | 17,5220 | 115,00 | 143,00 | 28,00 | 100,00 | 159,00 |
| High Risk | Tekanan sistolik (mmHg) | 1,291 | 130,9760 | 127,00 | 22,8236 | 111,00 | 156,00 | 45,00 | 93,00 | 169,00 |
| Low Risk | Tekanan diastolik (mmHg) | 1,279 | 84,3565 | 84,00 | 3,0524 | 82,00 | 87,00 | 5,00 | 75,00 | 93,00 |
| Mid Risk | Tekanan diastolik (mmHg) | 1,307 | 88,8110 | 89,00 | 6,4407 | 84,00 | 94,00 | 10,00 | 71,00 | 99,00 |
| High Risk | Tekanan diastolik (mmHg) | 1,291 | 89,0635 | 88,00 | 10,5322 | 83,00 | 97,00 | 14,00 | 57,00 | 125,00 |
| Low Risk | BMI (kg/m²) | 1,279 | 21,1040 | 20,90 | 1,9310 | 19,30 | 22,70 | 3,40 | 18,50 | 27,00 |
| Mid Risk | BMI (kg/m²) | 1,307 | 21,5090 | 21,50 | 1,8973 | 19,70 | 23,10 | 3,40 | 18,50 | 26,80 |
| High Risk | BMI (kg/m²) | 1,291 | 21,7153 | 21,60 | 2,5068 | 19,70 | 23,60 | 3,90 | 15,60 | 27,90 |
| Low Risk | HbA1c (unit belum terverifikasi) | 1,279 | 36,6661 | 37,00 | 3,1242 | 34,00 | 40,00 | 6,00 | 30,00 | 42,00 |
| Mid Risk | HbA1c (unit belum terverifikasi) | 1,307 | 38,1936 | 38,00 | 4,3798 | 34,00 | 42,00 | 8,00 | 30,00 | 46,00 |
| High Risk | HbA1c (unit belum terverifikasi) | 1,291 | 38,7831 | 38,00 | 5,1894 | 35,00 | 42,00 | 7,00 | 30,00 | 50,00 |
| Low Risk | Glukosa puasa (unit belum terverifikasi) | 1,279 | 5,0998 | 5,20 | 0,7141 | 4,50 | 5,80 | 1,30 | 3,70 | 6,70 |
| Mid Risk | Glukosa puasa (unit belum terverifikasi) | 1,307 | 5,6890 | 5,80 | 0,8098 | 5,20 | 6,30 | 1,10 | 3,80 | 6,90 |
| High Risk | Glukosa puasa (unit belum terverifikasi) | 1,291 | 5,7111 | 5,70 | 1,0211 | 5,00 | 6,40 | 1,40 | 3,50 | 8,20 |

## Diagnostik outlier statistik (Tukey)

Untuk setiap fitur dihitung Q1 dan Q3 global pada train_fit dengan kuantil linear, IQR = Q3 − Q1, lower fence = Q1 − 1,5 × IQR, dan upper fence = Q3 + 1,5 × IQR. Flag berarti nilai berada di luar fence; ini penanda statistik, bukan bukti kesalahan pengukuran. Semua baris tetap dipertahankan.

| Fitur | Q1 | Q3 | IQR | Lower fence | Upper fence | Jumlah flag |
|---|---:|---:|---:|---:|---:|---:|
| Usia (tahun) | 22,0000 | 30,0000 | 8,0000 | 10,0000 | 42,0000 | 51 |
| Suhu tubuh (°F) | 98,6000 | 98,8000 | 0,2000 | 98,3000 | 99,1000 | 1,094 |
| Detak jantung (bpm) | 72,0000 | 91,0000 | 19,0000 | 43,5000 | 119,5000 | 495 |
| Tekanan sistolik (mmHg) | 120,0000 | 141,0000 | 21,0000 | 88,5000 | 172,5000 | 0 |
| Tekanan diastolik (mmHg) | 82,0000 | 92,0000 | 10,0000 | 67,0000 | 107,0000 | 85 |
| BMI (kg/m²) | 19,6000 | 23,1000 | 3,5000 | 14,3500 | 28,3500 | 0 |
| HbA1c (unit belum terverifikasi) | 34,0000 | 41,0000 | 7,0000 | 23,5000 | 51,5000 | 0 |
| Glukosa puasa (unit belum terverifikasi) | 4,8000 | 6,0000 | 1,2000 | 3,0000 | 7,8000 | 17 |

Suhu memiliki jumlah flag terbanyak (1.094) dan massa nilai pada 98,6 °F; pola ini tidak dianggap sebagai alasan otomatis untuk menghapus nilai atau fitur. Flag Tukey digunakan untuk menandai bentuk distribusi dan menjadi pertimbangan rentang scaling.

## Redundansi antarfitur

Pasangan Pearson dengan |r| terbesar: Heart rate(bpm)–Diastolic Blood Pressure(mm Hg), r=0.2888. Pasangan Spearman dengan |rho| terbesar: Heart rate(bpm)–Diastolic Blood Pressure(mm Hg), rho=0.2890. Nilai maksimum ini masih jauh dari korelasi yang sangat tinggi; tidak terlihat pasangan yang jelas redundan secara linear/monoton. Ini tidak meniadakan ketergantungan non-linear dan bukan alasan otomatis mempertahankan/menghapus fitur.

## Evaluasi scaling untuk FCM

Ketiga scaler di-fit hanya pada `X_train` di memori. Tidak ada target yang di-scaling, tidak ada validation/test yang ditransformasi, dan tidak disimpan dataset hasil scaling.

- **StandardScaler:** menyetarakan mean/SD tiap fitur; interpretasi satu SD menjadi konsisten. Center dan scale berbasis mean/SD yang sensitif terhadap ekor. Di hasil ini SD suhu sangat kecil karena massa 98,6, sementara suhu 95–104 menjadi kira-kira z -2,76 sampai 3,96; tekanan diastolik mencapai sekitar -3,97 sampai 4,91.
- **RobustScaler:** memusatkan median dan membagi IQR; lebih tahan terhadap ekor secara umum. IQR suhu mentah hanya 0,2, sehingga transformasi suhu menjadi ekstrem (sekitar -18 sampai 27). Akibatnya metode ini tidak otomatis robust untuk fitur dengan IQR sangat sempit/bertumpuk.
- **MinMaxScaler:** memetakan rentang train-fit ke [0,1] untuk setiap fitur; rentang antarfitur menjadi sebanding untuk jarak FCM. Nilai minimum/maksimum menentukan skala dan rentang nilai lain dapat terkonsentrasi pada bagian sempit (contoh suhu: Q1=0,40, median=0,40, Q3≈0,422; maksimum=1).

| Scaler | Suhu: center/min | scale | Q1 | Median | Q3 | Min transformasi | Maks transformasi |
|---|---:|---:|---:|---:|---:|---:|---:|
| StandardScaler | 98,6993 | 1,3380 | -0,0742 | -0,0742 | 0,0752 | -2,7649 | 3,9617 |
| RobustScaler | 98,6000 | 0,2000 | 0,0000 | 0,0000 | 1,0000 | -18,0000 | 27,0000 |
| MinMaxScaler | 95,0000 | 0,1111 | 0,4000 | 0,4000 | 0,4222 | 0,0000 | 1,0000 |

Metode yang tercantum pada paper (StandardScaler) adalah konteks pembanding, bukan alasan cukup untuk menyalinnya. Berdasarkan ringkasan lokal, MinMax layak sebagai kandidat pembanding awal karena rentang [0,1] yang seragam; Robust memerlukan perhatian khusus pada suhu; Standard juga perlu ditimbang terhadap sensitivitas terhadap ekor. **Belum ada scaler yang dipilih final.** Parameter scaler apa pun nanti hanya boleh di-fit pada train_fit; validation/test hanya ditransformasikan dengan parameter tersebut setelah persetujuan.

## Rekomendasi fitur Mamdani (sementara)

Usulan awal untuk dibahas: **Tekanan diastolik (mmHg), Detak jantung (bpm), Usia (tahun), Suhu tubuh (°F), BMI (kg/m²)**. Dasarnya ialah kombinasi pola kelas, ukuran efek, interpretabilitas, relevansi klinis, dan kehati-hatian pengukuran. BMI tetap masuk evaluasi meski efeknya kecil; waktu pengukurannya selama kehamilan belum diketahui.

Diastolic BP memiliki epsilon² terbesar di antara fitur dengan satuan lokal jelas (≈0,1008). Detak jantung menunjukkan median kelas bertingkat. Usia dan BMI memberi pola median yang dapat ditafsirkan tetapi efeknya kecil dan tumpang tindih. Suhu relevan secara klinis dan didukung ranking artikel, namun spike 98,6 °F dan 1.094 flag Tukey perlu dicermati. Sistolik tetap alternatif klinis penting: artikel menempatkannya di tiga besar XGBoost, tetapi pemisahan lokal train-fit pada uji ini berukuran efek sangat kecil. HbA1c dan fasting glucose belum disertakan pada usulan sampai satuan/definisi diklarifikasi; FBG walau memiliki efek rank lebih besar tidak mengatasi masalah unit.

Artikel Hossain et al. menyebut delapan fitur dipilih karena relevansi klinis dan melaporkan DBP 18,1%, suhu 17,7%, sistolik 17,0% pada XGBoost. Ranking itu berasal dari model dan data article, bukan evaluasi untuk Mamdani/FCM dan bukan keputusan otomatis. [Hossain et al. (2026)](https://link.springer.com/article/10.1186/s12911-026-03343-1).

Feature selection tetap belum final. Tidak dibuat keputusan baru dalam `docs/DECISIONS.md`; persetujuan pengguna diperlukan sebelum memilih fitur, menetapkan scaler, atau mentransformasi data untuk tahap modeling.

## Batasan dan catatan metodologis

1. `Status` adalah kategori risiko yang menurut artikel divalidasi ahli; analisis fitur-vs-Status menunjukkan asosiasi dengan label, bukan sebab-akibat atau prediksi terhadap luaran klinis independen.
2. Dataset tidak menyediakan patient/session ID yang dapat mengonfirmasi independensi pasien. Profil fitur identik dikelompokkan saat split, tetapi EDA tidak dapat menyingkirkan pengukuran pasien berulang; p-value uji independen perlu dibaca dengan batasan ini.
3. HbA1c dan fasting glucose dipertahankan pada nilai asli. Satuan/definisi belum terverifikasi; tidak ada konversi atau ambang klinis.
4. Seluruh outlier/flag dipertahankan. Hasil scaling hanya ringkasan diagnostik dalam memori, bukan preprocessing final.
5. Hasil paper dan data lokal berbeda dalam metode/sampel. Importance XGBoost dan ANOVA paper hanya konteks ilmiah eksternal, tidak menggantikan evaluasi lokal train-fit.

## Artefak

- `outputs/tables/checkpoint_3_feature_selection.csv` — delapan fitur, statistik uji, Holm, epsilon², ringkasan kelas, korelasi, dan status/reason sementara.
- `outputs/tables/checkpoint_3_scaler_comparison.csv` — ringkasan distribusi delapan fitur pada tiga transformasi diagnostik yang fit di train_fit saja.
- `notebooks/03_preprocessing_feature_selection.ipynb` — analisis yang dapat dijalankan ulang.
