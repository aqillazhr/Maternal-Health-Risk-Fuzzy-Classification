# Checkpoint 8 — PSO untuk Optimasi Gaussian Membership Function

**Status:** hasil lima seed diaudit dan laporan dipulihkan dari artefak tersimpan. **PSO tidak dijalankan ulang.** Notebook ini tidak membaca dataset; artefak `test.csv` tidak dibuka.

## Ringkasan eksperimen

Optimasi S3 mencakup 24 parameter (center dan sigma untuk tiga Gaussian pada empat fitur). Penggunaan Mamdani tetap memakai empat fitur, generalized rules G-L1–G-H3, operator, output membership, defuzzifikasi centroid, dan threshold kelas yang sama seperti Checkpoint 7. Target ordinal untuk objective adalah 20/50/80; kelas prediksi tetap dipetakan dengan threshold 35 dan 65.

Fitness PSO pada train_fit adalah `J = 0,5 × MSE(score, target 20/50/80)/100² + 0,5 × (1 − Macro-F1)`. PSO memakai `w=0,7298`, `c1=c2=1,49618`, swarm 30, 100 iterasi, lima seed, 20 kandidat lokal dan 10 global. Kandidat lokal memakai noise Gaussian SD 5% rentang fitur dengan rejection sampling. Bounds sigma adalah 5–50% rentang train_fit; center dibatasi rentang train_fit dan minimum separation adalah DBP 1 mmHg, Heart Rate 1 bpm, Age 1 tahun, BMI 0,05 kg/m². Nilai BMI tersebut adalah granularitas terkecil teramati, bukan resolusi alat terverifikasi.

## Audit preflight

S2 Checkpoint 6 dipertahankan persis sebagai baseline. Center S2 berada dalam rentang train dan memenuhi urutan/minimum separation. Sigma **Diastolic BP / Medium = 2.872298 mmHg** melanggar batas bawah **3.400000 mmHg**. Sesuai keputusan pengguna, S2 tidak dimasukkan ke swarm dan tidak diperbaiki. Semua partikel S3 memenuhi bounds dan constraints.

Parameter S2 asli dan bounds per term:

| feature | term | s2_center_original | center_lower_bound | center_upper_bound | center_in_bounds | minimum_center_separation | s2_sigma_original | sigma_lower_bound_5pct | sigma_upper_bound_50pct | sigma_in_bounds | center_resolution_note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diastolic Blood Pressure(mm Hg) | Low | 80.351025 | 57.000000 | 125.000000 | True | 1.000000 | 3.440658 | 3.400000 | 34.000000 | True | 1 mmHg |
| Diastolic Blood Pressure(mm Hg) | Medium | 87.281801 | 57.000000 | 125.000000 | True | 1.000000 | 2.872298 | 3.400000 | 34.000000 | False | 1 mmHg |
| Diastolic Blood Pressure(mm Hg) | High | 97.435106 | 57.000000 | 125.000000 | True | 1.000000 | 3.866309 | 3.400000 | 34.000000 | True | 1 mmHg |
| Heart rate(bpm) | Low | 69.481373 | 45.000000 | 150.000000 | True | 1.000000 | 7.626050 | 5.250000 | 52.500000 | True | 1 bpm |
| Heart rate(bpm) | Medium | 86.412187 | 45.000000 | 150.000000 | True | 1.000000 | 7.149602 | 5.250000 | 52.500000 | True | 1 bpm |
| Heart rate(bpm) | High | 133.185528 | 45.000000 | 150.000000 | True | 1.000000 | 10.625086 | 5.250000 | 52.500000 | True | 1 bpm |
| Age | Low | 21.528721 | 15.000000 | 46.000000 | True | 1.000000 | 1.683678 | 1.550000 | 15.500000 | True | 1 tahun |
| Age | Medium | 27.783180 | 15.000000 | 46.000000 | True | 1.000000 | 2.094983 | 1.550000 | 15.500000 | True | 1 tahun |
| Age | High | 34.795842 | 15.000000 | 46.000000 | True | 1.000000 | 2.980295 | 1.550000 | 15.500000 | True | 1 tahun |
| BMI(kg/m 2) | Low | 19.178467 | 15.600000 | 27.900000 | True | 0.050000 | 0.686023 | 0.615000 | 6.150000 | True | 0,05 kg/m² (granularitas teramati) |
| BMI(kg/m 2) | Medium | 21.682843 | 15.600000 | 27.900000 | True | 0.050000 | 0.754811 | 0.615000 | 6.150000 | True | 0,05 kg/m² (granularitas teramati) |
| BMI(kg/m 2) | High | 24.193600 | 15.600000 | 27.900000 | True | 0.050000 | 0.846766 | 0.615000 | 6.150000 | True | 0,05 kg/m² (granularitas teramati) |

Hasil inisialisasi swarm per seed:

| seed | swarm_size | local_particles_feasible | global_particles_feasible | total_particles_feasible | local_rejection_proposals | global_rejection_proposals | all_particles_feasible | exact_s2_particle_included |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 30 | 20 | 10 | 30 | 10571 | 13 | True | False |
| 21 | 30 | 20 | 10 | 30 | 6882 | 18 | True | False |
| 42 | 30 | 20 | 10 | 30 | 8046 | 14 | True | False |
| 73 | 30 | 20 | 10 | 30 | 8066 | 17 | True | False |
| 101 | 30 | 20 | 10 | 30 | 7434 | 14 | True | False |

Parameter S2 dan batas per term tersimpan di `outputs/tables/checkpoint_8_pso_preflight_parameters.csv`; audit kelengkapan seluruh swarm di `outputs/tables/checkpoint_8_pso_preflight_swarm.csv`.

## Convergence history

Tabel merangkum global-best J pada awal run, nilai minimum dan iterasinya, serta nilai pada iterasi 100. Seluruh history memiliki 101 baris per seed, finite, dan global-best tidak meningkat.

| seed | J_iterasi_0 | J_terbaik | iterasi_terbaik | J_iterasi_100 |
| --- | --- | --- | --- | --- |
| 11 | 0.246983 | 0.169986 | 100 | 0.169986 |
| 21 | 0.230608 | 0.152757 | 90 | 0.152757 |
| 42 | 0.242806 | 0.146970 | 92 | 0.146970 |
| 73 | 0.229301 | 0.150895 | 94 | 0.150895 |
| 101 | 0.230441 | 0.151605 | 95 | 0.151605 |

Grafik convergence: `outputs/figures/checkpoint_8_pso_convergence.png`. Grafik tersebut memperlihatkan objective train, bukan validation.

## Metrik train pada kandidat train-best per seed

| seed | best_train_fitness_j | mse_scaled | macro_f1 | accuracy | ordinal_mae | precision_low | recall_low | precision_mid | recall_mid | precision_high | recall_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 0.169986 | 0.036696 | 0.696724 | 0.706732 | 0.352334 | 0.686220 | 0.969507 | 0.670367 | 0.600612 | 0.795328 | 0.553834 |
| 21 | 0.152757 | 0.028866 | 0.723352 | 0.730978 | 0.307712 | 0.719583 | 0.971071 | 0.679376 | 0.599847 | 0.810431 | 0.625871 |
| 42 | 0.146970 | 0.028803 | 0.734863 | 0.741811 | 0.292236 | 0.737470 | 0.966380 | 0.694840 | 0.597552 | 0.797586 | 0.665376 |
| 73 | 0.150895 | 0.029091 | 0.727302 | 0.734073 | 0.302554 | 0.723379 | 0.950743 | 0.690693 | 0.579189 | 0.793636 | 0.676220 |
| 101 | 0.151605 | 0.029523 | 0.726314 | 0.737168 | 0.302296 | 0.717514 | 0.992963 | 0.730408 | 0.534813 | 0.773043 | 0.688613 |

Rincian history lengkap tersedia di `outputs/tables/checkpoint_8_pso_convergence_history.csv`; ringkasan di `outputs/tables/checkpoint_8_pso_train_summary.csv`.

## Evaluasi validation pasca-optimasi

Sesuai keputusan pengguna, validation tidak berpengaruh pada fitness, pembaruan swarm, atau pemilihan iterasi. Setelah lima seed selesai, seed dipilih dengan Macro-F1 tertinggi; ordinal MAE menjadi tie-breaker. Hasil aktual:

| configuration | seed | accuracy | macro_f1 | ordinal_mae | precision_low | recall_low | precision_mid | recall_mid | precision_high | recall_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S2_FCM_median |  | 0.547988 | 0.521724 | 0.564499 | 0.535055 | 0.906250 | 0.496454 | 0.428135 | 0.696552 | 0.313665 |
| S3_PSO_seed_101 | 101.000000 | 0.698658 | 0.684550 | 0.339525 | 0.701327 | 0.990625 | 0.647541 | 0.483180 | 0.739927 | 0.627329 |
| S3_PSO_seed_11 | 11.000000 | 0.671827 | 0.660036 | 0.385965 | 0.676339 | 0.946875 | 0.605178 | 0.571865 | 0.759434 | 0.500000 |
| S3_PSO_seed_21 | 21.000000 | 0.694530 | 0.685832 | 0.339525 | 0.707657 | 0.953125 | 0.603896 | 0.568807 | 0.791304 | 0.565217 |
| S3_PSO_seed_42 | 42.000000 | 0.708978 | 0.701518 | 0.326109 | 0.724880 | 0.946875 | 0.631229 | 0.581040 | 0.776000 | 0.602484 |
| S3_PSO_seed_73 | 73.000000 | 0.687307 | 0.679856 | 0.345717 | 0.704057 | 0.921875 | 0.596552 | 0.529052 | 0.761538 | 0.614907 |

Seed terpilih: **42**. S3 seed 42 memiliki accuracy **0.708978**, Macro-F1 **0.701518**, dan ordinal MAE **0.326109**. S2 baseline memperoleh accuracy **0.547988**, Macro-F1 **0.521724**, dan ordinal MAE **0.564499**. Perubahan S3 seed 42 terhadap S2: Δ accuracy **+0.160991**, Δ Macro-F1 **+0.179794**, Δ ordinal MAE **-0.238390**. Ini perbandingan pada validation setelah seleksi seed; bukan klaim peningkatan klinis dan dapat optimistis karena proses seleksi.

Diagnostik validation menunjukkan **0 uncovered** untuk seluruh enam konfigurasi. Setiap konfigurasi menandai **4** observasi out-of-domain terhadap rentang training. Low activation (<0,1) tetap merupakan diagnostik, bukan uncovered.

| configuration | seed | observations | uncovered_count | low_activation_count_lt_0_1 | out_of_domain_count | mean_score | score_sd |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S2_FCM_median |  | 969 | 0 | 414 | 4 | 38.471412 | 18.881671 |
| S3_PSO_seed_11 | 11.000000 | 969 | 0 | 139 | 4 | 45.084788 | 18.084190 |
| S3_PSO_seed_21 | 21.000000 | 969 | 0 | 312 | 4 | 46.708180 | 18.178125 |
| S3_PSO_seed_42 | 42.000000 | 969 | 0 | 155 | 4 | 47.656562 | 18.676555 |
| S3_PSO_seed_73 | 73.000000 | 969 | 0 | 126 | 4 | 47.924967 | 18.953253 |
| S3_PSO_seed_101 | 101.000000 | 969 | 0 | 191 | 4 | 47.739924 | 19.529743 |

## Parameter S3 seed terpilih

Berikut 12 pasangan center-sigma (24 parameter) dari artefak seed 42. Nilai tidak direkonstruksi dari grafik.

| feature | term | center | sigma | center_lower_bound | center_upper_bound | sigma_lower_bound | sigma_upper_bound | minimum_center_separation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Age | High | 41.212105 | 5.266510 | 15.000000 | 46.000000 | 1.550000 | 15.500000 | 1.000000 |
| Age | Low | 23.880966 | 7.034877 | 15.000000 | 46.000000 | 1.550000 | 15.500000 | 1.000000 |
| Age | Medium | 25.055378 | 3.992758 | 15.000000 | 46.000000 | 1.550000 | 15.500000 | 1.000000 |
| BMI(kg/m 2) | High | 24.447634 | 1.087185 | 15.600000 | 27.900000 | 0.615000 | 6.150000 | 0.050000 |
| BMI(kg/m 2) | Low | 19.533266 | 1.038450 | 15.600000 | 27.900000 | 0.615000 | 6.150000 | 0.050000 |
| BMI(kg/m 2) | Medium | 21.457112 | 2.763261 | 15.600000 | 27.900000 | 0.615000 | 6.150000 | 0.050000 |
| Diastolic Blood Pressure(mm Hg) | High | 99.582939 | 20.584474 | 57.000000 | 125.000000 | 3.400000 | 34.000000 | 1.000000 |
| Diastolic Blood Pressure(mm Hg) | Low | 83.912631 | 5.869477 | 57.000000 | 125.000000 | 3.400000 | 34.000000 | 1.000000 |
| Diastolic Blood Pressure(mm Hg) | Medium | 84.984338 | 4.079211 | 57.000000 | 125.000000 | 3.400000 | 34.000000 | 1.000000 |
| Heart rate(bpm) | High | 128.944087 | 23.557044 | 45.000000 | 150.000000 | 5.250000 | 52.500000 | 1.000000 |
| Heart rate(bpm) | Low | 79.557637 | 5.354848 | 45.000000 | 150.000000 | 5.250000 | 52.500000 | 1.000000 |
| Heart rate(bpm) | Medium | 91.424502 | 7.823166 | 45.000000 | 150.000000 | 5.250000 | 52.500000 | 1.000000 |

Seluruh parameter per seed ada di `outputs/tables/checkpoint_8_pso_parameters_by_seed.csv`. Parameter terpilih juga disimpan terpisah di `outputs/tables/checkpoint_8_pso_selected_parameters.csv`; audit memastikan nilainya identik dengan baris seed 42.

## Visualisasi yang diaudit

- Convergence PSO: `outputs/figures/checkpoint_8_pso_convergence.png`.
- Macro-F1 validation: `outputs/figures/checkpoint_8_validation_macro_f1.png`.
- Perbandingan MF S2 dan S3: `outputs/figures/checkpoint_8_gaussian_s2_vs_s3.png` (tata letak diperbaiki dari cache parameter; nilai tidak berubah).

Ketiga PNG tersimpan pada resolusi 300 DPI. Convergence menurun sepanjang iterasi; grafik Macro-F1 menempatkan seed 42 tertinggi. Grafik Gaussian S2/S3 menampilkan bentuk dan posisi per fitur dalam satuan asli; perubahan layout hanya memperjelas judul/legend.

## Kesesuaian dan keterbatasan

Agent brief meminta validation dipakai tiap iterasi untuk pemantauan/pemilihan iterasi. Protokol yang diputuskan pengguna berbeda: validation hanya dipakai setelah lima run untuk memilih seed. Penyimpangan ini disengaja dan dicatat. Training metric adalah bagian dari objective optimasi; validation dipakai untuk seleksi seed, sehingga performa terpilih dapat optimistis. Test tidak dibaca dan tetap disisihkan untuk evaluasi akhir Checkpoint 9. Skor Mamdani bukan probabilitas atau diagnosis. Hasil ini tidak mengubah Gaussian S2, rule base, dataset, split, atau threshold.

## Artefak sumber

Laporan ini disusun dari CSV/JSON hasil eksperimen yang sudah tersedia. Notebook pemulihan tidak menjalankan PSO maupun menghitung ulang inferensi. Implementasi reusable PSO ada di `src/pso.py`. Tabel sumber utama: preflight, convergence history, train summary, validation metrics/diagnostics, parameter per seed, selected parameters, seed summary, dan settings di `outputs/tables/`.
