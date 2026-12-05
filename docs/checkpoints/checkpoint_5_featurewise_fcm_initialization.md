# Checkpoint 5 — Feature-wise Fuzzy C-Means untuk Inisialisasi Gaussian

**Status:** hasil aktual dibuat melalui eksekusi notebook; belum membangun Mamdani, rule base, PSO, atau evaluasi klasifikasi.

## Cakupan dan kontrol metodologis

- Input: hanya `dataset/processed/splits/train_fit.csv`; jumlah baris yang dipakai: **3,877**.
- Fitur: `Diastolic Blood Pressure(mm Hg)`, `Heart rate(bpm)`, `Age`, `BMI(kg/m 2)`. Hanya empat kolom ini yang dibaca dari CSV.
- `Status` tidak dimuat atau digunakan; validation dan test tidak dibaca.
- Fitting independen per fitur dalam satuan asli; `c=3`, `m=2`, `error=1e-5`, `maxiter=1000`; seeds: 11, 21, 42, 73, 101.
- Implementasi NumPy di-cross-check dengan `skfuzzy.cmeans` menggunakan U0 yang sama. Tidak ada scaler, clipping sigma, atau sigma floor.
- Sigma mengikuti weighted standard deviation: `sqrt(sum(u^m (x-c)^2) / sum(u^m))`.

## Ringkasan run dan distribusi membership

| feature | run_count | initializations_per_seed | converged_runs | iterations_mean | iterations_sd | objective_mean | objective_sd | max_membership_mean | max_membership_p10_mean | max_membership_p90_mean | empty_hard_cluster_runs | sigma_degenerate_parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Age | 5 | 10 | 5 | 51.6 | 2.96648 | 14100.6 | 0 | 0.873943 | 0.661863 | 0.992512 | 0 | 0 |
| BMI(kg/m 2) | 5 | 10 | 5 | 48.8 | 9.03881 | 1773.6 | 0 | 0.865738 | 0.598426 | 0.995626 | 0 | 0 |
| Diastolic Blood Pressure(mm Hg) | 5 | 10 | 5 | 41.2 | 3.49285 | 34186.9 | 0 | 0.855891 | 0.566733 | 0.997278 | 0 | 0 |
| Heart rate(bpm) | 5 | 10 | 5 | 38.2 | 1.64317 | 199064 | 0 | 0.862751 | 0.61535 | 0.998935 | 0 | 0 |

### Detail seed dan inisialisasi terpilih

| feature | seed | initializations_per_seed | selected_initialization | iterations | objective_final_Jm | converged_before_cap | max_membership_mean | max_membership_sd | max_membership_median | max_membership_p10 | max_membership_p90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diastolic Blood Pressure(mm Hg) | 11 | 10 | 5 | 47 | 34186.9 | 1 | 0.855891 | 0.158256 | 0.925106 | 0.566733 | 0.997278 |
| Diastolic Blood Pressure(mm Hg) | 21 | 10 | 7 | 38 | 34186.9 | 1 | 0.855891 | 0.158256 | 0.925105 | 0.566733 | 0.997278 |
| Diastolic Blood Pressure(mm Hg) | 42 | 10 | 9 | 41 | 34186.9 | 1 | 0.855891 | 0.158256 | 0.925106 | 0.566733 | 0.997278 |
| Diastolic Blood Pressure(mm Hg) | 73 | 10 | 9 | 41 | 34186.9 | 1 | 0.855891 | 0.158256 | 0.925106 | 0.566733 | 0.997278 |
| Diastolic Blood Pressure(mm Hg) | 101 | 10 | 5 | 39 | 34186.9 | 1 | 0.855891 | 0.158256 | 0.925105 | 0.566733 | 0.997278 |
| Heart rate(bpm) | 11 | 10 | 2 | 41 | 199064 | 1 | 0.862751 | 0.149142 | 0.932624 | 0.61535 | 0.998935 |
| Heart rate(bpm) | 21 | 10 | 8 | 37 | 199064 | 1 | 0.862751 | 0.149142 | 0.932624 | 0.61535 | 0.998935 |
| Heart rate(bpm) | 42 | 10 | 4 | 37 | 199064 | 1 | 0.862751 | 0.149142 | 0.932624 | 0.615351 | 0.998935 |
| Heart rate(bpm) | 73 | 10 | 1 | 38 | 199064 | 1 | 0.862751 | 0.149142 | 0.932624 | 0.61535 | 0.998935 |
| Heart rate(bpm) | 101 | 10 | 9 | 38 | 199064 | 1 | 0.862751 | 0.149142 | 0.932624 | 0.61535 | 0.998935 |
| Age | 11 | 10 | 7 | 53 | 14100.6 | 1 | 0.873943 | 0.141504 | 0.934053 | 0.661863 | 0.992512 |
| Age | 21 | 10 | 3 | 55 | 14100.6 | 1 | 0.873943 | 0.141504 | 0.934053 | 0.661863 | 0.992512 |
| Age | 42 | 10 | 2 | 51 | 14100.6 | 1 | 0.873943 | 0.141504 | 0.934053 | 0.661863 | 0.992512 |
| Age | 73 | 10 | 3 | 47 | 14100.6 | 1 | 0.873943 | 0.141504 | 0.934053 | 0.661862 | 0.992512 |
| Age | 101 | 10 | 3 | 52 | 14100.6 | 1 | 0.873943 | 0.141504 | 0.934053 | 0.661863 | 0.992512 |
| BMI(kg/m 2) | 11 | 10 | 1 | 33 | 1773.6 | 1 | 0.865738 | 0.14657 | 0.933013 | 0.598426 | 0.995626 |
| BMI(kg/m 2) | 21 | 10 | 5 | 50 | 1773.6 | 1 | 0.865738 | 0.14657 | 0.933013 | 0.598425 | 0.995626 |
| BMI(kg/m 2) | 42 | 10 | 4 | 54 | 1773.6 | 1 | 0.865738 | 0.14657 | 0.933013 | 0.598426 | 0.995626 |
| BMI(kg/m 2) | 73 | 10 | 10 | 55 | 1773.6 | 1 | 0.865738 | 0.14657 | 0.933013 | 0.598425 | 0.995626 |
| BMI(kg/m 2) | 101 | 10 | 9 | 52 | 1773.6 | 1 | 0.865738 | 0.14657 | 0.933013 | 0.598426 | 0.995626 |

Untuk setiap pasangan fitur-seed, 10 inisialisasi dibandingkan dan dipilih berdasarkan objective Jm terendah pada train-fit. Validation/test tidak digunakan.

Kolom ringkasan membership merangkum maksimum membership per sampel: rata-rata, persentil 10, dan persentil 90 dirata-ratakan atas lima seed. Distribusi hard cluster serta massa fuzzy setiap rank tersedia pada CSV run summary.

## Pusat dan sigma per fitur

| feature | center_rank_1_mean | center_rank_2_mean | center_rank_3_mean | center_rank_1_sd_sample | center_rank_2_sd_sample | center_rank_3_sd_sample | center_rank_1_minimum | center_rank_2_minimum | center_rank_3_minimum | center_rank_1_maximum | center_rank_2_maximum | center_rank_3_maximum | sigma_rank_1_mean | sigma_rank_2_mean | sigma_rank_3_mean | sigma_rank_1_sd_sample | sigma_rank_2_sd_sample | sigma_rank_3_sd_sample | sigma_rank_1_minimum | sigma_rank_2_minimum | sigma_rank_3_minimum | sigma_rank_1_maximum | sigma_rank_2_maximum | sigma_rank_3_maximum | run_count | initializations_per_seed | converged_runs | iterations_mean | iterations_sd | objective_mean | objective_sd | max_membership_mean | max_membership_p10_mean | max_membership_p90_mean | empty_hard_cluster_runs | sigma_degenerate_parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Age | 21.5287 | 27.7832 | 34.7958 | 3.8e-07 | 1.64e-06 | 1.45e-06 | 21.5287 | 27.7832 | 34.7958 | 21.5287 | 27.7832 | 34.7958 | 1.68368 | 2.09498 | 2.98029 | 1.4e-07 | 6e-08 | 1.9e-07 | 1.68368 | 2.09498 | 2.98029 | 1.68368 | 2.09498 | 2.9803 | 5 | 10 | 5 | 51.6 | 2.96648 | 14100.6 | 0 | 0.873943 | 0.661863 | 0.992512 | 0 | 0 |
| BMI(kg/m 2) | 19.1785 | 21.6828 | 24.1936 | 2.8e-07 | 8.5e-07 | 4.9e-07 | 19.1785 | 21.6828 | 24.1936 | 19.1785 | 21.6828 | 24.1936 | 0.686023 | 0.754811 | 0.846766 | 1.2e-07 | 1e-08 | 1e-07 | 0.686023 | 0.754811 | 0.846765 | 0.686023 | 0.754811 | 0.846766 | 5 | 10 | 5 | 48.8 | 9.03881 | 1773.6 | 0 | 0.865738 | 0.598426 | 0.995626 | 0 | 0 |
| Diastolic Blood Pressure(mm Hg) | 80.351 | 87.2818 | 97.4351 | 9.6e-07 | 1.35e-06 | 8.8e-07 | 80.351 | 87.2818 | 97.4351 | 80.351 | 87.2818 | 97.4351 | 3.44066 | 2.8723 | 3.86631 | 1.7e-07 | 1.4e-07 | 2e-08 | 3.44066 | 2.8723 | 3.86631 | 3.44066 | 2.8723 | 3.86631 | 5 | 10 | 5 | 41.2 | 3.49285 | 34186.9 | 0 | 0.855891 | 0.566733 | 0.997278 | 0 | 0 |
| Heart rate(bpm) | 69.4814 | 86.4122 | 133.186 | 1.87e-06 | 2.15e-06 | 9.6e-07 | 69.4814 | 86.4122 | 133.186 | 69.4814 | 86.4122 | 133.186 | 7.62605 | 7.1496 | 10.6251 | 2.9e-07 | 4.8e-07 | 5.4e-07 | 7.62605 | 7.1496 | 10.6251 | 7.62605 | 7.1496 | 10.6251 | 5 | 10 | 5 | 38.2 | 1.64317 | 199064 | 0 | 0.862751 | 0.61535 | 0.998935 | 0 | 0 |

Nilai pusat dan sigma di atas merupakan ringkasan statistik parameter antar-seed. Tabel lengkap per seed dan per cluster rank terdapat pada `outputs/tables/checkpoint_5_featurewise_fcm_centers_sigmas.csv`.

## Diagnostik kestabilan dan degenerasi

### ARI partisi antar-seed

| feature | pair_count | mean | sd | minimum | maximum |
| --- | --- | --- | --- | --- | --- |
| Age | 10 | 1 | 0 | 1 | 1 |
| BMI(kg/m 2) | 10 | 1 | 0 | 1 | 1 |
| Diastolic Blood Pressure(mm Hg) | 10 | 1 | 0 | 1 | 1 |
| Heart rate(bpm) | 10 | 1 | 0 | 1 | 1 |

### Run yang tidak konvergen sebelum batas iterasi

Tidak ada run yang mencapai batas iterasi tanpa konvergen.

### Sigma pada presisi numerik

Tidak ada sigma yang berada pada presisi floating-point yang ditetapkan untuk diagnostik.

Sigma dan jarak pusat di bawah resolusi floating-point ditandai sebagai masalah numerik. Rasio jarak pusat terhadap IQR dilaporkan sebagai ukuran kontinu; tidak digunakan ambang substantif arbitrer untuk menyatakan pusat cukup terpisah.
Tidak ada cluster hard kosong.

## Cross-check NumPy terhadap scikit-fuzzy

Toleransi yang ditetapkan: max selisih membership absolut ≤ 1e-05; max selisih pusat relatif terhadap rentang fitur ≤ 1e-06; selisih objective relatif ≤ 1e-08.

| feature | crosscheck_runs | passing_runs | max_membership_difference | max_relative_center_difference | max_relative_objective_difference |
| --- | --- | --- | --- | --- | --- |
| Age | 5 | 5 | 0 | 2.001e-08 | 0 |
| BMI(kg/m 2) | 5 | 5 | 0 | 1.9223e-08 | 0 |
| Diastolic Blood Pressure(mm Hg) | 5 | 5 | 1e-12 | 8.584e-09 | 0 |
| Heart rate(bpm) | 5 | 5 | 0 | 1.148e-08 | 0 |

Hasil keseluruhan: **20/20 run** memenuhi seluruh toleransi.

## Interpretasi dan keterbatasan

- Urutan rank pusat rendah–sedang–tinggi hanya berdasarkan nilai fitur ascending; rank tersebut bukan label risiko dan bukan penggunaan `Status`.
- Stabilitas seed dinilai dari variasi pusat/sigma dan ARI hard partition antar-seed. ARI tinggi hanya berarti partisi antar-run serupa, bukan bukti cluster klinis benar.
- Gaussian median yang ditampilkan pada grafik hanya visualisasi ringkasan lintas-seed; bukan pemilihan satu seed atau parameter final.
- Jika pusat berdekatan atau sigma kecil, hasil dilaporkan tanpa mengubah parameter. Sebelum dipakai pada Mamdani, keputusan tentang floor/pemisahan minimum perlu didasarkan pada resolusi pengukuran dan justifikasi domain, bukan clipping numerik ad hoc.
- Pengukuran pasien berulang tidak dapat diverifikasi secara independen dari CSV. Label risiko dataset merupakan kategori yang divalidasi ahli, bukan luaran klinis aktual.
- BMI memiliki waktu pengukuran yang belum diketahui; hasilnya dipertahankan dalam satuan sumber tanpa memakai ambang klinis.
- FCM 1D ini hanya menyediakan kandidat parameter awal. Tidak ada inferensi Mamdani, rule base, PSO, evaluasi label, atau kesimpulan validitas klinis pada checkpoint ini.

## Artefak

- Pusat, sigma, dan ringkasan massa cluster per seed: `outputs/tables/checkpoint_5_featurewise_fcm_centers_sigmas.csv`.
- Ringkasan run dan membership: `outputs/tables/checkpoint_5_featurewise_fcm_run_summary.csv`.
- Stabilitas parameter: `outputs/tables/checkpoint_5_featurewise_fcm_stability.csv`.
- ARI antar-seed: `outputs/tables/checkpoint_5_featurewise_fcm_pairwise_ari.csv`.
- Cross-check NumPy/scikit-fuzzy: `outputs/tables/checkpoint_5_featurewise_fcm_numpy_skfuzzy_crosscheck.csv`.
- Objective history: `outputs/tables/checkpoint_5_featurewise_fcm_objective_history.csv`.
- Grafik distribusi dan Gaussian: `outputs/figures/checkpoint_5_featurewise_fcm_gaussian_initialization.png` (300 DPI).
