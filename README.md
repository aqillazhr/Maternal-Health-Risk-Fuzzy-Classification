# Klasifikasi Risiko Kesehatan Maternal

Proyek ini mengembangkan dan mengevaluasi klasifikasi risiko maternal menggunakan Fuzzy C-Means (FCM), sistem inferensi fuzzy Mamdani, dan Particle Swarm Optimization (PSO). Notebook adalah format utama eksperimen; modul di src menyediakan fungsi yang digunakan ulang oleh notebook.

Sistem menghasilkan skor ordinal Mamdani 0–100 yang dipetakan ke Low Risk, Mid Risk, atau High Risk. Skor tersebut bukan probabilitas, diagnosis, maupun pengganti penilaian tenaga kesehatan.

## Daftar isi

- [Status dan hasil akhir](#status-dan-hasil-akhir)
- [Metode penelitian](#metode-penelitian)
- [Dataset dan sumber](#dataset-dan-sumber)
- [Menjalankan proyek setelah clone](#menjalankan-proyek-setelah-clone)
- [Menjalankan tahap secara terpisah](#menjalankan-tahap-secara-terpisah)
- [Menjalankan aplikasi GUI](#menjalankan-aplikasi-gui)
- [Struktur repository](#struktur-repository)
- [Privasi dan batasan interpretasi](#privasi-dan-batasan-interpretasi)
- [Dokumentasi dan artefak](#dokumentasi-dan-artefak)
- [Sitasi dan atribusi](#sitasi-dan-atribusi)

## Status dan hasil akhir

Tahapan analisis dan pemodelan hingga evaluasi akhir pada test telah selesai. Notebook utama yang menyatukan alur penelitian adalah:

- [Full pipeline notebook](notebooks/maternal_health_risk_full_pipeline.ipynb)
- [Aplikasi Streamlit](app.py)

Notebook ini memuat ulang proses dari CSV mentah hingga evaluasi akhir, menggunakan ruang kerja sementara agar artefak checkpoint yang ada di repository tidak tertimpa. Notebook per tahap juga tersedia untuk memeriksa metode dan hasil secara terpisah.

Ringkasan status tahapan:

| Tahap | Cakupan | Status |
|---|---|---|
| 1 | Audit dataset, cleaning, dan pembagian train_fit/validation/test | Selesai dan diverifikasi. |
| 2 | EDA deskriptif pada train_fit | Selesai. |
| 3 | Analisis statistik, redundansi, dan penetapan empat fitur Mamdani | Selesai; DBP, Heart Rate, Age, dan BMI digunakan. |
| 4–4d | FCM multivariat, sensitivitas inisialisasi, sanity check sintetis, dan clusterability | Selesai; tidak ada scaler multivariat yang ditetapkan sebagai pemenang universal. |
| 5–6 | Feature-wise FCM dan audit Gaussian | Selesai; parameter representatif dan diagnostik coverage tersedia. |
| 7 | Inference system Mamdani dengan sembilan generalized rules | Selesai. |
| 8 | Optimasi PSO lima seed | Selesai; seed 42 dipilih melalui validation. |
| 9 | Seleksi baseline pada validation dan evaluasi final test | Selesai; test digunakan untuk evaluasi akhir, bukan pemilihan konfigurasi. |

Evaluasi akhir membandingkan 13 konfigurasi pada 1.212 observasi test: S1, S2, lima seed S3, dan enam baseline yang dipilih menggunakan validation. Seed 42 untuk S3 dipilih berdasarkan validation, bukan test. Ringkasan metrik lengkap, metrik per kelas, confusion matrix, diagnostik, dan interval kepercayaan tersimpan pada laporan serta tabel Checkpoint 9.

| Konfigurasi | Accuracy test | Macro-F1 test | Ordinal MAE test | QWK test |
|---|---:|---:|---:|---:|
| Mamdani S1 — baseline empiris | 0,4018 | 0,3279 | 0,6551 | 0,3134 |
| Mamdani S2 — inisialisasi FCM | 0,5223 | 0,4947 | 0,6114 | 0,3741 |
| Mamdani S3 — seed 42 terpilih via validation | 0,7030 | 0,6945 | 0,3482 | 0,6636 |
| S3 — mean lima seed (SD Macro-F1 0,0180) | 0,6924 | 0,6818 | 0,3655 | 0,6449 |
| Random Forest — delapan fitur | 0,9868 | 0,9868 | 0,0182 | 0,9787 |

Metrik lengkap untuk seluruh konfigurasi terdapat di [checkpoint_9_final_evaluation.md](docs/checkpoints/checkpoint_9_final_evaluation.md) dan [checkpoint_9_final_metrics.csv](outputs/tables/checkpoint_9_final_metrics.csv). Performa sangat tinggi pada baseline delapan fitur adalah hasil prediksi terhadap label dalam dataset pada split ini; hasil tersebut tidak dengan sendirinya membuktikan validitas klinis atau generalisasi ke populasi lain.

## Metode penelitian

### Data dan pembagian

Dataset mentah diaudit berisi 6.103 baris dan 11 kolom: delapan fitur klinis, target Status, serta Patient ID dan Name. Cleaning mengikuti kriteria yang disetujui:

- Age > 100 tahun;
- Body Temperature < 95 °F atau > 105 °F;
- Diastolic Blood Pressure < 50 mmHg.

Sebanyak 45 baris unik dikeluarkan: satu memenuhi kriteria usia, 43 kriteria suhu, dan satu kriteria tekanan diastolik. CSV mentah tidak diubah. Patient ID dan Name tidak disertakan dalam data pemodelan. Dataset bersih berisi 6.058 baris dan sembilan kolom; distribusi targetnya High Risk 2.016, Mid Risk 2.043, dan Low Risk 1.999.

Pembagian berurutan menyisihkan test terlebih dahulu, kemudian validation dari sisa data. Seed 42 dan stratifikasi target digunakan; profil yang memiliki nilai persis sama pada delapan fitur ditempatkan dalam partisi yang sama.

| Partisi | Baris | Proporsi aktual |
|---|---:|---:|
| train_fit | 3.877 | 64,00% |
| validation (val) | 969 | 16,00% |
| test | 1.212 | 20,01% |

Pengelompokan profil fitur identik bukan pengelompokan pasien. CSV tidak menyediakan timestamp atau session ID yang memungkinkan pengukuran berulang dari pasien yang sama diverifikasi secara independen.

### Fitur dan target

Delapan fitur numerik adalah:

1. Age
2. Body Temperature(F) — nama kolom sumber memiliki spasi di akhir
3. Heart rate(bpm)
4. Systolic Blood Pressure(mm Hg)
5. Diastolic Blood Pressure(mm Hg)
6. BMI(kg/m 2)
7. Blood Glucose(HbA1c)
8. Blood Glucose(Fasting hour-mg/dl)

Target adalah Status dengan kategori low risk, mid risk, dan high risk. Untuk Mamdani digunakan empat fitur: Diastolic Blood Pressure, Heart Rate, Age, dan BMI. Seluruh delapan fitur digunakan pada FCM multivariat dan baseline delapan fitur.

### Analisis, clustering, dan inferensi

- **EDA dan seleksi fitur:** statistik deskriptif, visualisasi distribusi, korelasi, flag Tukey, Kruskal–Wallis, koreksi Holm, rank epsilon-squared, serta asosiasi Spearman terhadap target ordinal dihitung dengan train_fit. Asosiasi dengan Status tidak ditafsirkan sebagai hubungan sebab-akibat.
- **FCM multivariat dan clusterability:** eksperimen FCM membandingkan konfigurasi scaler dan inisialisasi. Analisis clusterability membandingkan empat scaler, k=2–6, dan lima seed pada delapan fitur. Tidak ada scaler multivariat yang ditetapkan sebagai pemenang universal. Sanity check terpisah menggunakan data sintetis tiga kelompok.
- **Feature-wise FCM:** FCM dijalankan independen pada masing-masing empat fitur Mamdani, dengan c=3, m=2, toleransi 1e-5, maksimum 1.000 iterasi, dan lima seed (11, 21, 42, 73, 101). Median pusat dan sigma antar-seed digunakan sebagai parameter representatif S2. Sigma dihitung dengan weighted standard deviation.
- **Fungsi keanggotaan dan Mamdani:** setiap fitur memiliki Gaussian Low, Medium, High. Sembilan generalized rules G-L1 sampai G-H3 digunakan dengan OR=max, AND=min, implication=min, aggregation=max, dan defuzzifikasi centroid. Output memakai universe 0–100; Low Risk trapezoid (0, 0, 20, 50), Mid Risk triangle (20, 50, 80), dan High Risk trapezoid (50, 80, 100, 100). Skor <35 dipetakan ke Low Risk, 35–<65 ke Mid Risk, dan ≥65 ke High Risk.
- **Skenario Mamdani:** S1 adalah inisialisasi empiris berbasis kuantil train_fit, bukan ambang klinis. S2 memakai parameter FCM representatif tanpa perubahan. S3 memakai parameter hasil FCM yang dioptimalkan PSO.
- **PSO:** 24 parameter pusat dan sigma dioptimalkan dengan fitness komposit pada train_fit, alpha=0,5, w=0,7298, c1=c2=1,49618, swarm 30 partikel, maksimum 100 iterasi, dan lima seed. Validation tidak memengaruhi fitness atau pembaruan swarm. Setelah optimasi selesai, seed 42 dipilih menggunakan Macro-F1 validation dengan Ordinal MAE sebagai tie-breaker.
- **Baseline:** Logistic Regression, Decision Tree, dan Random Forest dibandingkan pada cakupan empat serta delapan fitur. StandardScaler berada di dalam Pipeline Logistic Regression dan hanya di-fit pada train_fit; model tree tidak diskalakan. Pemilihan konfigurasi memakai validation secara terbatas dan reproducible.
- **Evaluasi akhir:** 13 konfigurasi yang telah dibekukan dievaluasi pada test. Metrik mencakup Accuracy, Macro-F1, precision dan recall per kelas, confusion matrix, Ordinal MAE, QWK, serta bootstrap confidence interval 95% dengan 2.000 replikasi. Test tidak digunakan untuk pemilihan model, fitur, seed, scaler, atau threshold.

## Dataset dan sumber

### Dataset

Hossain, M. M. (2025). *Maternal health risk data* (Version 1). Mendeley Data. [https://doi.org/10.17632/ckhgtgdg4f.1](https://doi.org/10.17632/ckhgtgdg4f.1)

Halaman dataset mencantumkan lisensi Creative Commons Attribution 4.0 International (CC BY 4.0). Unduh file dataset dari [Mendeley Data](https://data.mendeley.com/datasets/ckhgtgdg4f/1) secara terpisah; CSV tidak disimpan di repository.

### Artikel ilmiah pendamping

Hossain, M. M., Nayan, N. M., & Kashem, M. A. (2026). “A comprehensive maternal health risk prediction dataset from IoT-enabled medical cyber-physical systems in developing countries: supporting machine learning and deep learning applications for clinical decision support.” *BMC Medical Informatics and Decision Making*, 26, 79. [https://doi.org/10.1186/s12911-026-03343-1](https://doi.org/10.1186/s12911-026-03343-1)

Mendeley Data adalah sumber dataset; artikel 2026 adalah artikel ilmiah pendamping yang menjelaskan dataset dan konteks penelitian. Cantumkan atribusi dataset saat digunakan. Lisensi dataset tidak otomatis berlaku pada artikel atau kode proyek.

## Menjalankan proyek setelah clone

Instruksi berikut untuk macOS/Linux dan dijalankan dari root repository. Dataset perlu diunduh terpisah karena tidak ikut di-clone.

### 1. Clone repository

Ganti URL placeholder dengan URL repository proyek:

~~~bash
git clone <URL_REPOSITORY>
cd <NAMA_FOLDER_REPOSITORY>
~~~

### 2. Unduh dan tempatkan dataset mentah

Unduh dataset dari [Mendeley Data](https://data.mendeley.com/datasets/ckhgtgdg4f/1), ekstrak bila perlu, lalu buat folder dan salin CSV ke lokasi yang diharapkan notebook:

~~~bash
mkdir -p dataset/raw
cp /lokasi/unduhan/Mathernal_Risk.csv dataset/raw/Mathernal_Risk.csv
~~~

Gunakan nama file persis **Mathernal_Risk.csv** (ejaan Mathernal mengikuti berkas sumber). Sebelum lanjut, pastikan file ada:

~~~bash
ls -l dataset/raw/Mathernal_Risk.csv
~~~

Jika file hasil unduhan memiliki nama lain, salin/ubah nama salinannya menjadi nama di atas. Jangan menimpa atau mengedit berkas sumber asli tanpa menyimpan salinan.

### 3. Buat environment dan pasang dependensi

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install jupyterlab ipykernel
~~~

requirements.txt memuat dependensi analisis, pemodelan, dan aplikasi, termasuk NumPy, pandas, Matplotlib, Seaborn, SciPy, scikit-learn, PyYAML, scikit-fuzzy, dan Streamlit. JupyterLab dan ipykernel dipasang terpisah untuk menjalankan notebook.

### 4. Daftarkan dan pilih kernel proyek

~~~bash
python -m ipykernel install --user \
  --name maternal-risk \
  --display-name "Python (.venv - Maternal Risk)"
~~~

Jalankan JupyterLab dari root repository:

~~~bash
jupyter lab notebooks/maternal_health_risk_full_pipeline.ipynb
~~~

Di notebook, pilih kernel **Python (.venv - Maternal Risk)**. Pastikan kernel menggunakan environment .venv proyek.

### 5. Jalankan seluruh alur

Buka notebooks/maternal_health_risk_full_pipeline.ipynb, pilih **Kernel → Restart Kernel and Run All Cells** (atau **Run All**), lalu tunggu semua cell selesai. Notebook akan mencari root repository melalui keberadaan dataset/raw/Mathernal_Risk.csv, memproses data, menjalankan tahapan eksperimen, dan melakukan evaluasi final pada test di bagian akhir.

Full pipeline menjalankan evaluasi test. Karena itu, jalankan hanya jika konfigurasi dan keputusan penelitian memang sudah siap untuk evaluasi final. Notebook menggunakan direktori kerja sementara untuk hasil prosesnya agar artefak checkpoint di repository tidak tertimpa. Output tabel dan grafik ditampilkan/disimpan dalam ruang kerja sementara; file CSV sumber tetap dibaca saja.

### 6. (Opsional) Buat split untuk notebook tahap demi tahap

Jika ingin menjalankan notebook checkpoint secara terpisah, buat data bersih dan split terlebih dahulu:

~~~bash
python src/preprocessing.py
python src/splitting.py --seed 42
~~~

Skrip menghasilkan dataset/processed/maternal_risk_clean.csv dan partisi train_fit.csv, val.csv, serta test.csv di dataset/processed/splits/. Selanjutnya jalankan notebook sesuai urutan metodologi: 02_eda, 03_preprocessing_feature_selection, 04_fuzzy_c_means, 04b–04d, 05, 06, 07, 08, 09_evaluation_preparation, lalu 09_final_evaluation. Beberapa notebook checkpoint membaca artefak dari tahap sebelumnya; jalur ini bukan pengganti full pipeline notebook yang mandiri.

Folder dataset/raw/ dan dataset/processed/ masuk .gitignore. Folder dataset/processed/ akan dibuat oleh skrip preprocessing dan tidak perlu diunduh.

## Menjalankan aplikasi GUI

Setelah dependensi terpasang dan virtual environment aktif, jalankan aplikasi dari root repository:

~~~bash
streamlit run app.py
~~~

Aplikasi memakai parameter Gaussian S3 seed 42 yang tersimpan, rule base final, dan rentang input train_fit yang tersimpan pada artefak parameter PSO. Aplikasi tidak membaca CSV mentah, train_fit, validation, atau test; tidak menjalankan training/optimasi; tidak mengirim input ke layanan eksternal; dan tidak menyimpan input pengguna. Input di luar rentang train_fit ditandai, tetapi tetap diproses apa adanya.

## Struktur repository

~~~text
.
├── README.md
├── agent_brief.md
├── app.py
├── requirements.txt
├── configs/
│   └── rules.yaml
├── dataset/                         # lokal; CSV tidak dilacak Git
│   ├── raw/
│   └── processed/
├── docs/
│   ├── DECISIONS.md
│   └── checkpoints/                 # laporan tahap 1–9
├── notebooks/
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing_feature_selection.ipynb
│   ├── 04_fuzzy_c_means.ipynb
│   ├── 04b_fcm_sensitivity_analysis.ipynb
│   ├── 04c_fcm_sanity_check.ipynb
│   ├── 04d_clusterability_analysis.ipynb
│   ├── 05_featurewise_fcm_initialization.ipynb
│   ├── 06_gaussian_mf_coverage_audit.ipynb
│   ├── 07_mamdani_inference.ipynb
│   ├── 08_pso_optimization.ipynb
│   ├── 09_evaluation_preparation.ipynb
│   ├── 09_final_evaluation.ipynb
│   └── maternal_health_risk_full_pipeline.ipynb
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── sanity_check/
├── src/
│   ├── checkpoint9_final_evaluation.py
│   ├── checkpoint9_preparation.py
│   ├── eda.py
│   ├── mamdani.py
│   ├── preprocessing.py
│   ├── pso.py
│   └── splitting.py
└── tests/
~~~

## Privasi dan batasan interpretasi

- Jangan commit atau mengunggah CSV mentah, cleaned, split, atau data membership per observasi ke repository publik. Repository merujuk dataset lewat DOI.
- Jangan menampilkan Patient ID, Name, atau informasi identitas dalam log, notebook, grafik, laporan, maupun artefak.
- Hanya hasil agregat evaluasi yang disimpan; prediksi test per observasi tidak disimpan sebagai tabel.
- .gitignore mengecualikan dataset lokal, environment, dan beberapa artefak membership. Periksa git status sebelum commit; .gitignore tidak mengeluarkan file yang sudah terlanjur dilacak.
- Label Status merupakan kategori risiko pada dataset, bukan luaran klinis independen. Performa model tidak membuktikan sebab-akibat, validitas klinis, atau generalisasi ke populasi lain.
- Artikel membahas pengukuran sensor berkala sekaligus karakter cross-sectional dataset. Karena CSV tidak memiliki timestamp/session ID untuk mengidentifikasi subjek berulang, independensi pasien tidak dapat diverifikasi secara mandiri.
- Definisi/satuan HbA1c dan fasting glucose belum cukup jelas untuk konversi atau penggunaan ambang klinis. Waktu pengukuran BMI juga tidak tersedia.
- Hasil berasal dari satu pembagian data; seed S3 dipilih melalui validation. Bootstrap CI merangkum ketidakpastian sampel test, tetapi tidak mengatasi seluruh keterbatasan dataset.

## Dokumentasi dan artefak

- [Log keputusan metodologis](docs/DECISIONS.md)
- [Audit dataset mentah](docs/checkpoints/checkpoint_1_dataset_audit.md)
- [Verifikasi cleaning](docs/checkpoints/checkpoint_1_cleaning_verification.md)
- [Verifikasi split](docs/checkpoints/checkpoint_1_split_verification.md)
- [Laporan EDA](docs/checkpoints/checkpoint_2_eda.md)
- [Review komprehensif EDA](docs/checkpoints/checkpoint_2_eda_comprehensive_review.md)
- [Analisis preprocessing dan feature selection](docs/checkpoints/checkpoint_3_preprocessing_feature_selection.md)
- [Sensitivitas inisialisasi FCM](docs/checkpoints/checkpoint_4b_fcm_sensitivity_analysis.md)
- [Analisis clusterability](docs/checkpoints/checkpoint_4d_clusterability_analysis.md)
- [Feature-wise FCM](docs/checkpoints/checkpoint_5_featurewise_fcm_initialization.md)
- [Audit coverage Gaussian](docs/checkpoints/checkpoint_6_gaussian_mf_coverage_audit.md)
- [Implementasi Mamdani](docs/checkpoints/checkpoint_7_mamdani_inference.md)
- [Optimasi PSO](docs/checkpoints/checkpoint_8_pso_optimization.md)
- [Persiapan evaluasi](docs/checkpoints/checkpoint_9_evaluation_preparation.md)
- [Evaluasi final](docs/checkpoints/checkpoint_9_final_evaluation.md)

Tabel hasil disimpan di outputs/tables/ dan grafik di outputs/figures/. Notebook sanity check menggunakan data sintetis saja. CSV dataset lokal dan file tugas resmi tidak disertakan di repository.

## Luaran akademik

Implementasi hingga evaluasi final dan demonstrasi GUI Streamlit tersedia. Aplikasi GUI adalah prototipe akademik, bukan alat klinis. Laporan penelitian akhir dalam format PDF perlu disiapkan terpisah bila diminta sebagai luaran mata kuliah.

## Sitasi dan atribusi

Dataset: Hossain, M. M. (2025). *Maternal health risk data* (Version 1). Mendeley Data. https://doi.org/10.17632/ckhgtgdg4f.1

Artikel pendamping: Hossain, M. M., Nayan, N. M., & Kashem, M. A. (2026). “A comprehensive maternal health risk prediction dataset from IoT-enabled medical cyber-physical systems in developing countries: supporting machine learning and deep learning applications for clinical decision support.” *BMC Medical Informatics and Decision Making*, 26, 79. https://doi.org/10.1186/s12911-026-03343-1

Lisensi CC BY 4.0 pada halaman Mendeley berlaku untuk dataset sesuai keterangan sumbernya; lisensi itu tidak otomatis mencakup artikel atau kode proyek. Kode dan dokumen buatan proyek belum memiliki lisensi repository tersendiri.
