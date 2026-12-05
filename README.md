# Klasifikasi Maternal Health Risk dengan Fuzzy

Proyek individu mata kuliah Komputasi Lunak ini mengembangkan sistem pendukung keputusan untuk mengklasifikasikan tingkat risiko maternal menggunakan **Fuzzy C-Means (FCM)**, **Fuzzy Mamdani**, dan **Particle Swarm Optimization (PSO)**.

Notebook merupakan format utama eksperimen. Modul Python di folder src digunakan untuk fungsi yang dapat dipakai ulang.

> **Batas penggunaan:** sistem dirancang menghasilkan skor risiko ordinal 0–100 yang dipetakan ke kategori risiko. Skor bukan probabilitas, diagnosis, atau pengganti penilaian klinis.

## Tujuan dan rancangan metode

- **FCM** memeriksa struktur kelompok pada fitur klinis dan direncanakan menyediakan parameter awal berbasis data bagi fungsi keanggotaan Gaussian.
- **Mamdani** menjadi sistem inferensi utama dengan input fitur klinis terpilih, rule base yang dapat dijelaskan, dan keluaran skor ordinal.
- **PSO** direncanakan untuk mengoptimalkan parameter fungsi keanggotaan Mamdani.
- FCM memakai delapan fitur numerik pada eksperimen yang telah ditetapkan. Input final Mamdani belum diputuskan.
- Scaling untuk FCM di-fit hanya pada train_fit. Mamdani dirancang menggunakan satuan asli agar fungsi keanggotaan dan aturan dapat ditafsirkan.

## Dataset dan sumber

### Dataset

Hossain, M. M. (2025). *Maternal health risk data* (Version 1). Mendeley Data. [https://doi.org/10.17632/ckhgtgdg4f.1](https://doi.org/10.17632/ckhgtgdg4f.1)

Halaman dataset Mendeley mencantumkan lisensi **Creative Commons Attribution 4.0 International (CC BY 4.0)**.

### Artikel ilmiah pendamping

Hossain, M. M., Nayan, N. M., & Kashem, M. A. (2026). “A comprehensive maternal health risk prediction dataset from IoT-enabled medical cyber-physical systems in developing countries: supporting machine learning and deep learning applications for clinical decision support.” *BMC Medical Informatics and Decision Making*, 26, 79. [https://doi.org/10.1186/s12911-026-03343-1](https://doi.org/10.1186/s12911-026-03343-1)

Dataset Mendeley adalah sumber datanya; artikel tahun 2026 merupakan artikel ilmiah pendamping yang mendeskripsikan dataset dan konteks penelitian. Cantumkan atribusi dan DOI dataset saat menggunakan data. Lisensi dataset tidak otomatis berlaku untuk materi artikel atau kode proyek.

### Data lokal

CSV tidak disimpan dalam repository. Tempatkan data secara lokal dalam struktur berikut:

~~~text
dataset/
├── raw/
│   └── Mathernal_Risk.csv
└── processed/
    ├── maternal_risk_clean.csv
    └── splits/
        ├── train_fit.csv
        ├── val.csv
        └── test.csv
~~~

Nama Mathernal_Risk.csv mengikuti ejaan file sumber yang tersedia di proyek.

Dataset mentah yang diaudit berisi **6.103 baris dan 11 kolom**: delapan fitur klinis, target Status, serta kolom identitas Patient ID dan Name. Setelah cleaning yang disetujui, hasil berisi **6.058 baris dan 9 kolom**. Kolom identitas tidak disertakan dalam data pemodelan.

Delapan fitur yang digunakan:

1. Age
2. Body Temperature(F) — terdapat spasi di akhir nama kolom aktual
3. Heart rate(bpm)
4. Systolic Blood Pressure(mm Hg)
5. Diastolic Blood Pressure(mm Hg)
6. BMI(kg/m 2)
7. Blood Glucose(HbA1c)
8. Blood Glucose(Fasting hour-mg/dl)

Target adalah Status dengan kategori low risk, mid risk, dan high risk. Nilai dua fitur glukosa dipertahankan seperti sumber. Satuan atau definisinya belum cukup terverifikasi untuk konversi atau penerapan ambang klinis.

### Cleaning dan pembagian data

Cleaning mengikuti kriteria yang disepakati:

- Age > 100 tahun;
- suhu tubuh di luar 95–105 °F;
- diastolic blood pressure < 50 mmHg.

Sebanyak 45 baris unik dikeluarkan: satu berdasarkan usia, 43 berdasarkan suhu, dan satu berdasarkan diastolik. CSV mentah tidak diubah. Profil fitur identik tidak menjadi alasan penghapusan.

Pembagian data yang telah diverifikasi:

| Partisi | Jumlah baris | Persentase aktual |
|---|---:|---:|
| train_fit | 3.877 | 64,00% |
| val | 969 | 16,00% |
| test | 1.212 | 20,01% |

Split memakai seed 42, stratifikasi target, dan memastikan profil delapan fitur yang identik berada pada partisi yang sama. Pengelompokan profil identik **bukan** pengelompokan pasien. CSV tidak menyediakan timestamp atau session ID untuk memeriksa independensi pasien secara mandiri; kemungkinan pengukuran pasien berulang tetap menjadi keterbatasan.

## Privasi dan penggunaan data

Data maternal adalah data klinis tingkat individu. Karena itu:

- Jangan commit atau mengunggah CSV mentah, cleaned, split, atau membership per observasi ke repository publik.
- Jangan menampilkan identitas pasien di notebook, log, grafik, laporan, atau artefak.
- Repository merujuk dataset lewat DOI, bukan menyimpan salinan CSV.
- File .gitignore mengecualikan dataset/raw/, dataset/processed/, environment lokal, dan membership per observasi.
- .gitignore tidak mengeluarkan file yang sudah telanjur dilacak atau staged. Periksa status Git sebelum commit.

## Status checkpoint

| Tahap | Artefak utama | Status ringkas |
|---|---|---|
| 1 — Audit, cleaning, splitting | src/preprocessing.py, src/splitting.py, docs/checkpoints/checkpoint_1_*.md | Selesai dan diverifikasi. |
| 2 — EDA | notebooks/02_eda.ipynb, laporan dan artefak EDA | Selesai menggunakan train_fit. |
| 3 — Preprocessing dan feature selection | notebooks/03_preprocessing_feature_selection.ipynb, laporan Checkpoint 3 | Analisis tersedia; pilihan fitur Mamdani belum final. |
| 4 — FCM | notebooks/04_fuzzy_c_means.ipynb, artefak checkpoint_4_* | Perbandingan baseline tersedia. Degenerasi pada beberapa scaler dan dominasi suhu pada RobustScaler (25,75) menjadi perhatian. Scaler final belum dipilih. |
| 4b — Sensitivitas FCM | notebooks/04b_fcm_sensitivity_analysis.ipynb, artefak checkpoint_4b_* | Notebook dan artefak eksperimen tersedia. Dokumen Markdown pendamping masih berisi rancangan awal dan perlu diselaraskan dengan hasil aktual. |
| 4c — Sanity check FCM | notebooks/04c_fcm_sanity_check.ipynb, outputs/sanity_check/ | Uji sintetis tiga cluster dijalankan; kedua metode memperoleh ARI 1 pada lima seed. |
| 4d — Clusterability | notebooks/04d_clusterability_analysis.ipynb, laporan dan artefak checkpoint_4d_* | Selesai. Empat scaler dan k=2–6 dibandingkan dengan K-Means pada train_fit. Tidak ada scaler pemenang. RobustScaler (25,75) menunjukkan kontribusi suhu sekitar 90,8% terhadap varians scaled dan distribusi cluster k=3 tidak seimbang. |
| Mamdani dan PSO | Direncanakan dalam brief proyek | Belum menjadi hasil final pada workspace saat ini. |
| Evaluasi akhir pada test | Direncanakan setelah keputusan model dikunci | Test dipertahankan untuk evaluasi akhir. |
| GUI bonus | Streamlit sesuai brief | Belum dikerjakan. |

Status di atas merangkum artefak yang tersedia. Dokumen checkpoint merupakan sumber rinci untuk metode, angka, keputusan, dan batasan masing-masing tahap.

## Struktur repository

~~~text
.
├── agent_brief.md
├── requirements.txt
├── src/
│   ├── eda.py
│   ├── preprocessing.py
│   └── splitting.py
├── notebooks/
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing_feature_selection.ipynb
│   ├── 04_fuzzy_c_means.ipynb
│   ├── 04b_fcm_sensitivity_analysis.ipynb
│   ├── 04c_fcm_sanity_check.ipynb
│   └── 04d_clusterability_analysis.ipynb
├── docs/
│   ├── DECISIONS.md
│   └── checkpoints/
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── sanity_check/
└── dataset/
    ├── raw/          # lokal, diabaikan Git
    └── processed/    # lokal, diabaikan Git
~~~

Tabel pada outputs/tables dan gambar pada outputs/figures berisi hasil analisis yang disimpan. Membership per observasi dikecualikan dari Git.

## Persiapan environment

Contoh untuk macOS/Linux dari root repository:

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install jupyter ipykernel
.venv/bin/python -m ipykernel install --user \
  --name maternal-risk \
  --display-name "Python (.venv - Maternal Risk)"
.venv/bin/jupyter lab notebooks
~~~

requirements.txt mematok dependensi analisis seperti NumPy, pandas, Matplotlib, Seaborn, scikit-learn, SciPy, dan scikit-fuzzy. Jupyter dan ipykernel dipasang terpisah untuk menjalankan notebook.

Pilih kernel **Python (.venv - Maternal Risk)** di notebook.

## Menjalankan preprocessing

Setelah CSV sumber tersedia secara lokal:

~~~bash
.venv/bin/python src/preprocessing.py
.venv/bin/python src/splitting.py --seed 42
~~~

Hasil ditulis ke dataset/processed/, yang memang dikecualikan dari Git. Pastikan data lokal tersedia sebelum menjalankan notebook yang bergantung padanya.

Jalankan notebook analisis satu per satu sesuai urutan checkpoint. Jangan gunakan test.csv untuk memilih fitur, scaler, atau konfigurasi model; test hanya digunakan untuk evaluasi akhir setelah keputusan model dikunci.

## Luaran tugas dan tahap yang belum selesai

Dokumen tugas resmi meminta laporan penelitian, implementasi Python, dan pembahasan metode. Ringkasan luaran yang masih perlu dijaga saat proyek diteruskan:

- Laporan akhir PDF disusun oleh mahasiswa dengan teori fuzzy Mamdani, FCM, dan PSO; sekurang-kurangnya tiga referensi ilmiah yang relevan; metodologi, rumus, hasil, interpretasi, kelebihan, keterbatasan, dan kesimpulan.
- Sistem akhir perlu menjelaskan input, fungsi keanggotaan, rule base, operator inferensi, defuzzifikasi, dan pemetaan skor ke kategori.
- Evaluasi akhir memakai test hanya setelah keputusan fitur, scaler, dan konfigurasi dikunci menggunakan train-fit dan validation.
- Notebook/kode dan tautan repository atau Colab menjadi bagian luaran implementasi.
- GUI Streamlit merupakan bonus pada brief, bukan tahap yang sudah selesai.

Status ini bukan klaim bahwa seluruh luaran akhir sudah terpenuhi. Mamdani, optimasi PSO, evaluasi akhir pada test, laporan PDF, dan GUI belum selesai di workspace saat ini.

## Peta dokumentasi checkpoint

- [Audit dataset mentah](docs/checkpoints/checkpoint_1_dataset_audit.md)
- [Verifikasi cleaning](docs/checkpoints/checkpoint_1_cleaning_verification.md)
- [Verifikasi splitting](docs/checkpoints/checkpoint_1_split_verification.md)
- [Laporan EDA](docs/checkpoints/checkpoint_2_eda.md)
- [Review komprehensif EDA](docs/checkpoints/checkpoint_2_eda_comprehensive_review.md)
- [Preprocessing dan feature selection](docs/checkpoints/checkpoint_3_preprocessing_feature_selection.md)
- [Rancangan sensitivitas FCM](docs/checkpoints/checkpoint_4b_fcm_sensitivity_analysis.md)
- [Analisis clusterability](docs/checkpoints/checkpoint_4d_clusterability_analysis.md)

## Dokumentasi dan artefak

- docs/DECISIONS.md mencatat keputusan metodologis dan batasannya.
- docs/checkpoints/ berisi audit dan laporan per tahap.
- outputs/tables/ menyimpan tabel hasil.
- outputs/figures/ menyimpan visualisasi.
- outputs/sanity_check/ menyimpan hasil pengujian implementasi FCM dengan data sintetis.
- agent_brief.md merinci metodologi teknis, privasi, pencegahan leakage, tahapan, dan luaran tugas.

Dokumen tugas resmi disimpan secara lokal dan tidak disertakan dalam repository. File agent_brief.md menjadi acuan teknis proyek yang tersedia di repository, sedangkan README ini berfungsi sebagai panduan orientasi proyek.

## Lisensi dan atribusi

Kode dan dokumen buatan proyek belum memiliki berkas lisensi repository tersendiri. Jangan menganggap lisensi dataset otomatis berlaku untuk kode proyek. Untuk penggunaan dataset, ikuti lisensi CC BY 4.0 pada [halaman Mendeley Data](https://data.mendeley.com/datasets/ckhgtgdg4f/1), cantumkan atribusi, dan jangan memasukkan data klinis per baris ke repository publik.
