# Checkpoint 9 — Evaluasi Final pada Test

## Protokol

Evaluasi ini memakai 1,212 baris test satu kali. Sebelum isi test dibaca, preflight memvalidasi konfigurasi baseline, S1/S2/S3, kesamaan parameter S3 seed 42 dengan artefak terpilih validation, dan rule base. Baseline yang terpilih di-fit ulang hanya pada train_fit; StandardScaler Logistic Regression berada di dalam Pipeline sehingga fit hanya pada train_fit. Validation tidak digunakan kembali. Tidak ada tuning, pemilihan model/seed, perubahan parameter, atau perubahan threshold berdasarkan test.

Urutan label metrik: Low Risk=0, Mid Risk=1, High Risk=2. Skor Mamdani tetap dipetakan dengan threshold 35/65. QWK menggunakan bobot kuadratik. Bootstrap menggunakan 2.000 replikasi stratified berdasarkan kelas aktual, seed 42, percentile 2,5–97,5%; indeks resampling yang sama digunakan untuk semua model agar perbandingan paired. CI tidak digunakan untuk memilih model.

S1 adalah baseline empiris kuantil train_fit, bukan ambang klinis. S2 menggunakan parameter FCM Checkpoint 6 tanpa perubahan. S3 mencakup kelima hasil PSO tersimpan; seed 42 ditampilkan khusus karena dipilih melalui validation. Tidak ada FCM/PSO yang diulang.

## Ringkasan seluruh 13 konfigurasi

| model | n_test | accuracy | macro_f1 | ordinal_mae | qwk | uncovered_predictions |
| --- | --- | --- | --- | --- | --- | --- |
| Mamdani_S1_empirical | 1212.0000 | 0.4018 | 0.3279 | 0.6551 | 0.3134 | 0.0000 |
| Mamdani_S2_FCM_Checkpoint6 | 1212.0000 | 0.5223 | 0.4947 | 0.6114 | 0.3741 | 0.0000 |
| Mamdani_S3_seed_11 | 1212.0000 | 0.6658 | 0.6518 | 0.4092 | 0.5860 | 0.0000 |
| Mamdani_S3_seed_21 | 1212.0000 | 0.6914 | 0.6803 | 0.3597 | 0.6529 | 0.0000 |
| Mamdani_S3_seed_42 | 1212.0000 | 0.7030 | 0.6945 | 0.3482 | 0.6636 | 0.0000 |
| Mamdani_S3_seed_73 | 1212.0000 | 0.6947 | 0.6863 | 0.3622 | 0.6516 | 0.0000 |
| Mamdani_S3_seed_101 | 1212.0000 | 0.7071 | 0.6962 | 0.3482 | 0.6705 | 0.0000 |
| LogisticRegression_4_features | 1212.0000 | 0.5322 | 0.5212 | 0.5949 | 0.3825 | 0.0000 |
| DecisionTree_4_features | 1212.0000 | 0.7665 | 0.7654 | 0.2698 | 0.7353 | 0.0000 |
| RandomForest_4_features | 1212.0000 | 0.8003 | 0.7977 | 0.2327 | 0.7715 | 0.0000 |
| LogisticRegression_8_features | 1212.0000 | 0.5792 | 0.5709 | 0.5231 | 0.4606 | 0.0000 |
| DecisionTree_8_features | 1212.0000 | 0.9769 | 0.9769 | 0.0281 | 0.9713 | 0.0000 |
| RandomForest_8_features | 1212.0000 | 0.9868 | 0.9868 | 0.0182 | 0.9787 | 0.0000 |

## Precision dan recall per kelas

| model | class | precision | recall |
| --- | --- | --- | --- |
| Mamdani_S1_empirical | low risk | 0.2500 | 0.0050 |
| Mamdani_S1_empirical | mid risk | 0.3115 | 0.4988 |
| Mamdani_S1_empirical | high risk | 0.5118 | 0.6973 |
| Mamdani_S2_FCM_Checkpoint6 | low risk | 0.5000 | 0.8900 |
| Mamdani_S2_FCM_Checkpoint6 | mid risk | 0.4873 | 0.3765 |
| Mamdani_S2_FCM_Checkpoint6 | high risk | 0.6685 | 0.3052 |
| Mamdani_S3_seed_11 | low risk | 0.6546 | 0.9525 |
| Mamdani_S3_seed_11 | mid risk | 0.6253 | 0.5795 |
| Mamdani_S3_seed_11 | high risk | 0.7530 | 0.4690 |
| Mamdani_S3_seed_21 | low risk | 0.7028 | 0.9575 |
| Mamdani_S3_seed_21 | mid risk | 0.6203 | 0.6112 |
| Mamdani_S3_seed_21 | high risk | 0.7765 | 0.5087 |
| Mamdani_S3_seed_42 | low risk | 0.7140 | 0.9425 |
| Mamdani_S3_seed_42 | mid risk | 0.6412 | 0.6161 |
| Mamdani_S3_seed_42 | high risk | 0.7663 | 0.5533 |
| Mamdani_S3_seed_73 | low risk | 0.6900 | 0.9350 |
| Mamdani_S3_seed_73 | mid risk | 0.6500 | 0.5721 |
| Mamdani_S3_seed_73 | high risk | 0.7548 | 0.5806 |
| Mamdani_S3_seed_101 | low risk | 0.6933 | 0.9775 |
| Mamdani_S3_seed_101 | mid risk | 0.6839 | 0.5501 |
| Mamdani_S3_seed_101 | high risk | 0.7555 | 0.5980 |
| LogisticRegression_4_features | low risk | 0.5283 | 0.7700 |
| LogisticRegression_4_features | mid risk | 0.4943 | 0.4230 |
| LogisticRegression_4_features | high risk | 0.5878 | 0.4069 |
| DecisionTree_4_features | low risk | 0.8059 | 0.8825 |
| DecisionTree_4_features | mid risk | 0.6897 | 0.7555 |
| DecisionTree_4_features | high risk | 0.8190 | 0.6625 |
| RandomForest_4_features | low risk | 0.8378 | 0.9425 |
| RandomForest_4_features | mid risk | 0.7401 | 0.7800 |
| RandomForest_4_features | high risk | 0.8278 | 0.6799 |
| LogisticRegression_8_features | low risk | 0.5867 | 0.7950 |
| LogisticRegression_8_features | mid risk | 0.5302 | 0.4939 |
| LogisticRegression_8_features | high risk | 0.6298 | 0.4516 |
| DecisionTree_8_features | low risk | 0.9803 | 0.9975 |
| DecisionTree_8_features | mid risk | 0.9685 | 0.9780 |
| DecisionTree_8_features | high risk | 0.9821 | 0.9553 |
| RandomForest_8_features | low risk | 0.9827 | 0.9925 |
| RandomForest_8_features | mid risk | 0.9784 | 0.9976 |
| RandomForest_8_features | high risk | 1.0000 | 0.9702 |

## Confusion matrix

Setiap baris adalah kelas aktual; kolom prediksi mencakup `pred_uncovered` agar keluaran tidak terdefinisi tetap dihitung dan tidak dibuang.

| model | actual_class | pred_low | pred_mid | pred_high | pred_uncovered |
| --- | --- | --- | --- | --- | --- |
| Mamdani_S1_empirical | low risk | 2 | 332 | 66 | 0 |
| Mamdani_S1_empirical | mid risk | 3 | 204 | 202 | 0 |
| Mamdani_S1_empirical | high risk | 3 | 119 | 281 | 0 |
| Mamdani_S2_FCM_Checkpoint6 | low risk | 356 | 44 | 0 | 0 |
| Mamdani_S2_FCM_Checkpoint6 | mid risk | 194 | 154 | 61 | 0 |
| Mamdani_S2_FCM_Checkpoint6 | high risk | 162 | 118 | 123 | 0 |
| Mamdani_S3_seed_11 | low risk | 381 | 19 | 0 | 0 |
| Mamdani_S3_seed_11 | mid risk | 110 | 237 | 62 | 0 |
| Mamdani_S3_seed_11 | high risk | 91 | 123 | 189 | 0 |
| Mamdani_S3_seed_21 | low risk | 383 | 17 | 0 | 0 |
| Mamdani_S3_seed_21 | mid risk | 100 | 250 | 59 | 0 |
| Mamdani_S3_seed_21 | high risk | 62 | 136 | 205 | 0 |
| Mamdani_S3_seed_42 | low risk | 377 | 23 | 0 | 0 |
| Mamdani_S3_seed_42 | mid risk | 89 | 252 | 68 | 0 |
| Mamdani_S3_seed_42 | high risk | 62 | 118 | 223 | 0 |
| Mamdani_S3_seed_73 | low risk | 374 | 26 | 0 | 0 |
| Mamdani_S3_seed_73 | mid risk | 99 | 234 | 76 | 0 |
| Mamdani_S3_seed_73 | high risk | 69 | 100 | 234 | 0 |
| Mamdani_S3_seed_101 | low risk | 391 | 9 | 0 | 0 |
| Mamdani_S3_seed_101 | mid risk | 106 | 225 | 78 | 0 |
| Mamdani_S3_seed_101 | high risk | 67 | 95 | 241 | 0 |
| LogisticRegression_4_features | low risk | 308 | 78 | 14 | 0 |
| LogisticRegression_4_features | mid risk | 135 | 173 | 101 | 0 |
| LogisticRegression_4_features | high risk | 140 | 99 | 164 | 0 |
| DecisionTree_4_features | low risk | 353 | 47 | 0 | 0 |
| DecisionTree_4_features | mid risk | 41 | 309 | 59 | 0 |
| DecisionTree_4_features | high risk | 44 | 92 | 267 | 0 |
| RandomForest_4_features | low risk | 377 | 21 | 2 | 0 |
| RandomForest_4_features | mid risk | 35 | 319 | 55 | 0 |
| RandomForest_4_features | high risk | 38 | 91 | 274 | 0 |
| LogisticRegression_8_features | low risk | 318 | 73 | 9 | 0 |
| LogisticRegression_8_features | mid risk | 109 | 202 | 98 | 0 |
| LogisticRegression_8_features | high risk | 115 | 106 | 182 | 0 |
| DecisionTree_8_features | low risk | 399 | 1 | 0 | 0 |
| DecisionTree_8_features | mid risk | 2 | 400 | 7 | 0 |
| DecisionTree_8_features | high risk | 6 | 12 | 385 | 0 |
| RandomForest_8_features | low risk | 397 | 3 | 0 | 0 |
| RandomForest_8_features | mid risk | 1 | 408 | 0 | 0 |
| RandomForest_8_features | high risk | 6 | 6 | 391 | 0 |

## Bootstrap CI 95% untuk metrik keseluruhan

Interval lengkap termasuk precision/recall per kelas berada di `outputs/tables/checkpoint_9_bootstrap_confidence_intervals.csv`. Kolom `valid_replicates` menunjukkan jumlah replikasi yang menghasilkan metrik finite; total yang diharapkan adalah 2.000.

| model | metric | lower_percentile_2_5 | upper_percentile_97_5 | valid_replicates | total_replicates |
| --- | --- | --- | --- | --- | --- |
| Mamdani_S1_empirical | accuracy | 0.3795 | 0.4241 | 2000.0000 | 2000.0000 |
| Mamdani_S1_empirical | macro_f1 | 0.3091 | 0.3453 | 2000.0000 | 2000.0000 |
| Mamdani_S1_empirical | ordinal_mae | 0.6295 | 0.6807 | 2000.0000 | 2000.0000 |
| Mamdani_S1_empirical | qwk | 0.2786 | 0.3482 | 2000.0000 | 2000.0000 |
| Mamdani_S2_FCM_Checkpoint6 | accuracy | 0.4975 | 0.5462 | 2000.0000 | 2000.0000 |
| Mamdani_S2_FCM_Checkpoint6 | macro_f1 | 0.4662 | 0.5228 | 2000.0000 | 2000.0000 |
| Mamdani_S2_FCM_Checkpoint6 | ordinal_mae | 0.5792 | 0.6444 | 2000.0000 | 2000.0000 |
| Mamdani_S2_FCM_Checkpoint6 | qwk | 0.3314 | 0.4144 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_11 | accuracy | 0.6419 | 0.6906 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_11 | macro_f1 | 0.6252 | 0.6781 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_11 | ordinal_mae | 0.3762 | 0.4414 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_11 | qwk | 0.5464 | 0.6279 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_21 | accuracy | 0.6675 | 0.7162 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_21 | macro_f1 | 0.6541 | 0.7067 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_21 | ordinal_mae | 0.3300 | 0.3903 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_21 | qwk | 0.6163 | 0.6887 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_42 | accuracy | 0.6790 | 0.7277 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_42 | macro_f1 | 0.6682 | 0.7210 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_42 | ordinal_mae | 0.3177 | 0.3779 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_42 | qwk | 0.6275 | 0.6997 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_73 | accuracy | 0.6700 | 0.7186 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_73 | macro_f1 | 0.6604 | 0.7108 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_73 | ordinal_mae | 0.3325 | 0.3936 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_73 | qwk | 0.6149 | 0.6887 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_101 | accuracy | 0.6840 | 0.7310 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_101 | macro_f1 | 0.6704 | 0.7218 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_101 | ordinal_mae | 0.3177 | 0.3787 | 2000.0000 | 2000.0000 |
| Mamdani_S3_seed_101 | qwk | 0.6348 | 0.7058 | 2000.0000 | 2000.0000 |
| LogisticRegression_4_features | accuracy | 0.5074 | 0.5594 | 2000.0000 | 2000.0000 |
| LogisticRegression_4_features | macro_f1 | 0.4953 | 0.5495 | 2000.0000 | 2000.0000 |
| LogisticRegression_4_features | ordinal_mae | 0.5578 | 0.6295 | 2000.0000 | 2000.0000 |
| LogisticRegression_4_features | qwk | 0.3382 | 0.4306 | 2000.0000 | 2000.0000 |
| DecisionTree_4_features | accuracy | 0.7426 | 0.7896 | 2000.0000 | 2000.0000 |
| DecisionTree_4_features | macro_f1 | 0.7410 | 0.7891 | 2000.0000 | 2000.0000 |
| DecisionTree_4_features | ordinal_mae | 0.2409 | 0.2987 | 2000.0000 | 2000.0000 |
| DecisionTree_4_features | qwk | 0.7013 | 0.7703 | 2000.0000 | 2000.0000 |
| RandomForest_4_features | accuracy | 0.7789 | 0.8226 | 2000.0000 | 2000.0000 |
| RandomForest_4_features | macro_f1 | 0.7755 | 0.8206 | 2000.0000 | 2000.0000 |
| RandomForest_4_features | ordinal_mae | 0.2063 | 0.2599 | 2000.0000 | 2000.0000 |
| RandomForest_4_features | qwk | 0.7386 | 0.8037 | 2000.0000 | 2000.0000 |
| LogisticRegression_8_features | accuracy | 0.5528 | 0.6064 | 2000.0000 | 2000.0000 |
| LogisticRegression_8_features | macro_f1 | 0.5429 | 0.5996 | 2000.0000 | 2000.0000 |
| LogisticRegression_8_features | ordinal_mae | 0.4868 | 0.5586 | 2000.0000 | 2000.0000 |
| LogisticRegression_8_features | qwk | 0.4175 | 0.5067 | 2000.0000 | 2000.0000 |
| DecisionTree_8_features | accuracy | 0.9678 | 0.9843 | 2000.0000 | 2000.0000 |
| DecisionTree_8_features | macro_f1 | 0.9678 | 0.9844 | 2000.0000 | 2000.0000 |
| DecisionTree_8_features | ordinal_mae | 0.0182 | 0.0388 | 2000.0000 | 2000.0000 |
| DecisionTree_8_features | qwk | 0.9575 | 0.9832 | 2000.0000 | 2000.0000 |
| RandomForest_8_features | accuracy | 0.9802 | 0.9926 | 2000.0000 | 2000.0000 |
| RandomForest_8_features | macro_f1 | 0.9801 | 0.9926 | 2000.0000 | 2000.0000 |
| RandomForest_8_features | ordinal_mae | 0.0099 | 0.0281 | 2000.0000 | 2000.0000 |
| RandomForest_8_features | qwk | 0.9650 | 0.9900 | 2000.0000 | 2000.0000 |

## Diagnostik Mamdani

Low activation (<0,1) adalah diagnostik dan bukan uncovered. Uncovered/centroid invalid dihitung secara eksplisit; luas agregat kecil dipertahankan tanpa mengubah hasil.

| model | test_rows | out_of_domain_count | maximum_rule_firing_mean | maximum_rule_firing_median | maximum_rule_firing_min | maximum_rule_firing_max | low_activation_count_lt_0_1 | aggregate_area_mean | aggregate_area_min | aggregate_area_max | small_area_warning_count | centroid_invalid_count | uncovered_count | uncovered_reasons |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mamdani_S1_empirical | 1212.0000 | 1.0000 | 0.2529 | 0.1984 | 0.0000 | 0.9950 | 446.0000 | 15.3920 | 0.0000 | 54.1513 | 1.0000 | 0.0000 | 0.0000 | {} |
| Mamdani_S2_FCM_Checkpoint6 | 1212.0000 | 1.0000 | 0.2534 | 0.1650 | 0.0000 | 0.9952 | 527.0000 | 11.4673 | 0.0000 | 36.0758 | 2.0000 | 0.0000 | 0.0000 | {} |
| Mamdani_S3_seed_11 | 1212.0000 | 1.0000 | 0.5040 | 0.5221 | 0.0027 | 0.9849 | 158.0000 | 25.3016 | 0.1377 | 45.7797 | 0.0000 | 0.0000 | 0.0000 | {} |
| Mamdani_S3_seed_21 | 1212.0000 | 1.0000 | 0.2991 | 0.2398 | 0.0008 | 0.9780 | 382.0000 | 15.7077 | 0.0385 | 47.1054 | 0.0000 | 0.0000 | 0.0000 | {} |
| Mamdani_S3_seed_42 | 1212.0000 | 1.0000 | 0.4200 | 0.4316 | 0.0017 | 0.9739 | 198.0000 | 21.8673 | 0.0870 | 48.3580 | 0.0000 | 0.0000 | 0.0000 | {} |
| Mamdani_S3_seed_73 | 1212.0000 | 1.0000 | 0.4500 | 0.4296 | 0.0046 | 0.9777 | 153.0000 | 23.0813 | 0.2284 | 45.8474 | 0.0000 | 0.0000 | 0.0000 | {} |
| Mamdani_S3_seed_101 | 1212.0000 | 1.0000 | 0.3768 | 0.3870 | 0.0007 | 0.9799 | 244.0000 | 18.8215 | 0.0336 | 43.4368 | 0.0000 | 0.0000 | 0.0000 | {} |

## Hasil lima seed S3

Seed 42 dilaporkan tersendiri sebagai pilihan validation. Mean dan SD merangkum variasi antar-seed; keduanya berbeda dari bootstrap CI.

| model | accuracy | macro_f1 | ordinal_mae | qwk |
| --- | --- | --- | --- | --- |
| Mamdani_S3_seed_11 | 0.6658 | 0.6518 | 0.4092 | 0.5860 |
| Mamdani_S3_seed_21 | 0.6914 | 0.6803 | 0.3597 | 0.6529 |
| Mamdani_S3_seed_42 | 0.7030 | 0.6945 | 0.3482 | 0.6636 |
| Mamdani_S3_seed_73 | 0.6947 | 0.6863 | 0.3622 | 0.6516 |
| Mamdani_S3_seed_101 | 0.7071 | 0.6962 | 0.3482 | 0.6705 |
| Mamdani_S3_mean_5_seeds | 0.6924 | 0.6818 | 0.3655 | 0.6449 |
| Mamdani_S3_sd_5_seeds | 0.0161 | 0.0180 | 0.0253 | 0.0339 |

## Perbandingan yang telah ditetapkan

Delta didefinisikan sebagai kiri dikurangi kanan. Ordinal MAE yang lebih kecil lebih baik; delta negatif berarti nilai kiri lebih rendah.

| comparison | left_model | right_model | accuracy_delta_left_minus_right | macro_f1_delta_left_minus_right | ordinal_mae_delta_left_minus_right | qwk_delta_left_minus_right |
| --- | --- | --- | --- | --- | --- | --- |
| S1_vs_S2 | Mamdani_S1_empirical | Mamdani_S2_FCM_Checkpoint6 | -0.1205 | -0.1669 | 0.0437 | -0.0608 |
| S3_seed42_vs_S2 | Mamdani_S3_seed_42 | Mamdani_S2_FCM_Checkpoint6 | 0.1807 | 0.1998 | -0.2632 | 0.2895 |
| LogisticRegression_8f_vs_4f | LogisticRegression_8_features | LogisticRegression_4_features | 0.0470 | 0.0497 | -0.0718 | 0.0781 |
| DecisionTree_8f_vs_4f | DecisionTree_8_features | DecisionTree_4_features | 0.2104 | 0.2115 | -0.2417 | 0.2360 |
| RandomForest_8f_vs_4f | RandomForest_8_features | RandomForest_4_features | 0.1865 | 0.1891 | -0.2145 | 0.2072 |

## Interpretasi dan batas klaim

Bandingkan S1/S2/S3 sebagai perubahan konfigurasi membership dengan rule base dan inferensi tetap. Perbandingan S2 terhadap seed S3 menunjukkan perbedaan prediksi pada split ini, bukan bukti sebab-akibat klinis. Baseline empat fitur dibandingkan dengan baseline delapan fitur menggunakan konfigurasi yang dipilih sebelum test.

### Temuan aktual

- S1 memperoleh Macro-F1 **0,3279** dan ordinal MAE **0,6551**; S2 memperoleh **0,4947** dan **0,6114**. S3 seed 42 memperoleh **0,6945** Macro-F1 dan **0,3482** ordinal MAE. Mean lima seed S3 adalah Macro-F1 **0,6818** (SD **0,0180**) dan ordinal MAE **0,3655** (SD **0,0253**).
- S1 memiliki recall Low Risk **0,0050**, sedangkan S2 memiliki recall High Risk **0,3052**. Recall High Risk S3 seed 42 adalah **0,5534**. Karena itu nilai agregat Macro-F1 perlu dibaca bersama performa per kelas.
- Untuk S3 seed 42, 89 kelas Mid aktual diprediksi Low dan 118 kelas High aktual diprediksi Mid. Random Forest delapan fitur memperoleh Macro-F1 **0,9868**, ordinal MAE **0,0182**, dan recall High **0,9702**; kesalahan Mid→Low sebanyak 1 dan High→Mid sebanyak 6.
- Random Forest empat fitur memperoleh Macro-F1 **0,7977**. Decision Tree dan Random Forest delapan fitur memperoleh Macro-F1 **0,9769** dan **0,9868**. Delta Macro-F1 Random Forest delapan fitur terhadap empat fitur adalah **+0,1891**. Kinerja tinggi delapan fitur bertahan pada test split ini, tetapi tidak membuktikan validitas klinis atau menjelaskan bagaimana label sumber dibentuk.
- Di antara kelima seed, nilai Macro-F1 test terbesar teramati pada seed 101 (**0,6962**). Ini hanya ringkasan hasil: seed 42 tetap model yang dipilih melalui validation dan tidak diganti berdasarkan test.

Jika baseline delapan fitur tetap sangat tinggi, itu menunjukkan label pada dataset sangat dapat diprediksi oleh fitur tersebut pada test split ini. Hal tersebut sendiri tidak membuktikan kebocoran train-test dan tidak membuktikan validitas klinis; interpretasi perlu mempertimbangkan definisi label sumber dan kemungkinan hubungan konstruksi label dengan fitur. Skor bukan probabilitas atau diagnosis.

Tidak ada baris prediksi pasien yang disimpan oleh evaluasi ini. Artefak hanya berisi agregat, confusion matrix, konfigurasi, diagnostik, dan visualisasi.
