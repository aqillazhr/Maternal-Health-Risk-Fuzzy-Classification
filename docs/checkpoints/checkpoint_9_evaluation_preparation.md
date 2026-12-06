# Checkpoint 9 — Persiapan Evaluasi Final

## Cakupan dan batas data

Persiapan ini membaca `train_fit.csv` (3,877 baris) dan `val.csv` (969 baris). Fitting baseline dan seluruh scaler hanya menggunakan train_fit. Validation digunakan untuk memilih konfigurasi baseline serta mencatat performa Mamdani. Partisi test tidak dibuka atau dievaluasi dalam tahap ini.

Label target dipetakan hanya untuk metrik: Low Risk=0, Mid Risk=1, High Risk=2. Label pada data sumber tidak diubah. Metrik yang dicatat adalah accuracy, Macro-F1, precision/recall per kelas, ordinal MAE, QWK, dan confusion matrix.

## S1 — baseline empiris

S1 bukan parameter klinis, ambang klinis, atau diagnosis. Center dihitung sebagai kuantil train_fit Q(1/6), Q(1/2), Q(5/6), dengan interpolasi linear. Sigma dihitung sebagai sample standard deviation (`ddof=1`) dalam tiga kelompok yang dibatasi Q(1/3) dan Q(2/3): nilai <= Q(1/3), Q(1/3)<nilai<=Q(2/3), dan nilai >Q(2/3). Tidak ada clipping atau sigma floor.

| Fitur | Term | Center | Sigma | Jumlah dalam kelompok |
| --- | --- | ---: | ---: | ---: |
| Diastolic Blood Pressure(mm Hg) | Low | 81.000000 | 4.463603 | 1461 |
| Diastolic Blood Pressure(mm Hg) | Medium | 87.000000 | 1.397991 | 1201 |
| Diastolic Blood Pressure(mm Hg) | High | 95.000000 | 4.540076 | 1215 |
| Heart rate(bpm) | Low | 70.000000 | 8.098349 | 1332 |
| Heart rate(bpm) | Medium | 81.000000 | 3.547472 | 1334 |
| Heart rate(bpm) | High | 108.000000 | 20.570424 | 1211 |
| Age | Low | 21.000000 | 1.417957 | 1295 |
| Age | Medium | 25.000000 | 1.770879 | 1321 |
| Age | High | 32.000000 | 3.744432 | 1261 |
| BMI(kg/m 2) | Low | 19.000000 | 0.687060 | 1324 |
| BMI(kg/m 2) | Medium | 21.300000 | 0.692131 | 1281 |
| BMI(kg/m 2) | High | 23.800000 | 1.003411 | 1272 |

Pendekatan ini reproducible dan berbasis distribusi lokal, tetapi tidak membawa justifikasi klinis; bentuknya juga sensitif terhadap distribusi dan pengikatan nilai kuantil.

## Baseline: kandidat dan pemilihan validation

Logistic Regression memakai StandardScaler di dalam Pipeline. Decision Tree dan Random Forest tidak diskalakan. Seluruh konfigurasi di bawah dilatih pada train_fit dan dibandingkan pada validation. Pemilihan dilakukan dengan Macro-F1 tertinggi, ordinal MAE terendah sebagai tie-break, lalu aturan kompleksitas yang telah ditetapkan.

### Seluruh kandidat

| scope | model | candidate_id | hyperparameters_json | accuracy | macro_f1 | ordinal_mae | qwk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mamdani_4_features | LogisticRegression | mamdani_4_features__LogisticRegression__00 | {"C": 0.1, "class_weight": null, "l1_ratio": 0.0, "max_iter": 5000, "solver": "lbfgs"} | 0.524252 | 0.517096 | 0.592363 | 0.378279 |
| mamdani_4_features | LogisticRegression | mamdani_4_features__LogisticRegression__01 | {"C": 1.0, "class_weight": null, "l1_ratio": 0.0, "max_iter": 5000, "solver": "lbfgs"} | 0.524252 | 0.517096 | 0.592363 | 0.378279 |
| mamdani_4_features | LogisticRegression | mamdani_4_features__LogisticRegression__02 | {"C": 10.0, "class_weight": null, "l1_ratio": 0.0, "max_iter": 5000, "solver": "lbfgs"} | 0.524252 | 0.517096 | 0.592363 | 0.378279 |
| mamdani_4_features | DecisionTree | mamdani_4_features__DecisionTree__03 | {"criterion": "gini", "max_depth": 3, "min_samples_leaf": 1, "random_state": 42} | 0.679051 | 0.652544 | 0.369453 | 0.688004 |
| mamdani_4_features | DecisionTree | mamdani_4_features__DecisionTree__04 | {"criterion": "gini", "max_depth": 3, "min_samples_leaf": 5, "random_state": 42} | 0.679051 | 0.652544 | 0.369453 | 0.688004 |
| mamdani_4_features | DecisionTree | mamdani_4_features__DecisionTree__05 | {"criterion": "gini", "max_depth": 3, "min_samples_leaf": 10, "random_state": 42} | 0.679051 | 0.652544 | 0.369453 | 0.688004 |
| mamdani_4_features | DecisionTree | mamdani_4_features__DecisionTree__06 | {"criterion": "gini", "max_depth": 5, "min_samples_leaf": 1, "random_state": 42} | 0.750258 | 0.741300 | 0.289990 | 0.715112 |
| mamdani_4_features | DecisionTree | mamdani_4_features__DecisionTree__07 | {"criterion": "gini", "max_depth": 5, "min_samples_leaf": 5, "random_state": 42} | 0.750258 | 0.741300 | 0.289990 | 0.715112 |
| mamdani_4_features | DecisionTree | mamdani_4_features__DecisionTree__08 | {"criterion": "gini", "max_depth": 5, "min_samples_leaf": 10, "random_state": 42} | 0.750258 | 0.741300 | 0.289990 | 0.715112 |
| mamdani_4_features | DecisionTree | mamdani_4_features__DecisionTree__09 | {"criterion": "gini", "max_depth": null, "min_samples_leaf": 1, "random_state": 42} | 0.759546 | 0.759370 | 0.276574 | 0.731360 |
| mamdani_4_features | DecisionTree | mamdani_4_features__DecisionTree__10 | {"criterion": "gini", "max_depth": null, "min_samples_leaf": 5, "random_state": 42} | 0.763674 | 0.763553 | 0.264190 | 0.754800 |
| mamdani_4_features | DecisionTree | mamdani_4_features__DecisionTree__11 | {"criterion": "gini", "max_depth": null, "min_samples_leaf": 10, "random_state": 42} | 0.761610 | 0.760508 | 0.265222 | 0.756966 |
| mamdani_4_features | RandomForest | mamdani_4_features__RandomForest__12 | {"max_depth": 5, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.775026 | 0.770026 | 0.262126 | 0.753191 |
| mamdani_4_features | RandomForest | mamdani_4_features__RandomForest__13 | {"max_depth": 5, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.772962 | 0.767788 | 0.264190 | 0.751302 |
| mamdani_4_features | RandomForest | mamdani_4_features__RandomForest__14 | {"max_depth": 10, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.770898 | 0.766900 | 0.254902 | 0.771139 |
| mamdani_4_features | RandomForest | mamdani_4_features__RandomForest__15 | {"max_depth": 10, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.765738 | 0.761246 | 0.261094 | 0.766763 |
| mamdani_4_features | RandomForest | mamdani_4_features__RandomForest__16 | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.786378 | 0.783418 | 0.240454 | 0.775835 |
| mamdani_4_features | RandomForest | mamdani_4_features__RandomForest__17 | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.775026 | 0.771120 | 0.250774 | 0.773487 |
| all_8_features | LogisticRegression | all_8_features__LogisticRegression__00 | {"C": 0.1, "class_weight": null, "l1_ratio": 0.0, "max_iter": 5000, "solver": "lbfgs"} | 0.605779 | 0.602042 | 0.481940 | 0.499833 |
| all_8_features | LogisticRegression | all_8_features__LogisticRegression__01 | {"C": 1.0, "class_weight": null, "l1_ratio": 0.0, "max_iter": 5000, "solver": "lbfgs"} | 0.604747 | 0.601144 | 0.482972 | 0.498652 |
| all_8_features | LogisticRegression | all_8_features__LogisticRegression__02 | {"C": 10.0, "class_weight": null, "l1_ratio": 0.0, "max_iter": 5000, "solver": "lbfgs"} | 0.604747 | 0.601144 | 0.482972 | 0.498652 |
| all_8_features | DecisionTree | all_8_features__DecisionTree__03 | {"criterion": "gini", "max_depth": 3, "min_samples_leaf": 1, "random_state": 42} | 0.685243 | 0.668160 | 0.351909 | 0.669170 |
| all_8_features | DecisionTree | all_8_features__DecisionTree__04 | {"criterion": "gini", "max_depth": 3, "min_samples_leaf": 5, "random_state": 42} | 0.685243 | 0.668160 | 0.351909 | 0.669170 |
| all_8_features | DecisionTree | all_8_features__DecisionTree__05 | {"criterion": "gini", "max_depth": 3, "min_samples_leaf": 10, "random_state": 42} | 0.685243 | 0.668160 | 0.351909 | 0.669170 |
| all_8_features | DecisionTree | all_8_features__DecisionTree__06 | {"criterion": "gini", "max_depth": 5, "min_samples_leaf": 1, "random_state": 42} | 0.884417 | 0.883335 | 0.128999 | 0.880110 |
| all_8_features | DecisionTree | all_8_features__DecisionTree__07 | {"criterion": "gini", "max_depth": 5, "min_samples_leaf": 5, "random_state": 42} | 0.884417 | 0.883335 | 0.128999 | 0.880110 |
| all_8_features | DecisionTree | all_8_features__DecisionTree__08 | {"criterion": "gini", "max_depth": 5, "min_samples_leaf": 10, "random_state": 42} | 0.884417 | 0.883335 | 0.128999 | 0.880110 |
| all_8_features | DecisionTree | all_8_features__DecisionTree__09 | {"criterion": "gini", "max_depth": null, "min_samples_leaf": 1, "random_state": 42} | 0.974200 | 0.974251 | 0.027864 | 0.975801 |
| all_8_features | DecisionTree | all_8_features__DecisionTree__10 | {"criterion": "gini", "max_depth": null, "min_samples_leaf": 5, "random_state": 42} | 0.975232 | 0.975270 | 0.026832 | 0.976417 |
| all_8_features | DecisionTree | all_8_features__DecisionTree__11 | {"criterion": "gini", "max_depth": null, "min_samples_leaf": 10, "random_state": 42} | 0.960784 | 0.960860 | 0.041280 | 0.965192 |
| all_8_features | RandomForest | all_8_features__RandomForest__12 | {"max_depth": 5, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.940144 | 0.940042 | 0.072239 | 0.927146 |
| all_8_features | RandomForest | all_8_features__RandomForest__13 | {"max_depth": 5, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.939112 | 0.938981 | 0.073271 | 0.926428 |
| all_8_features | RandomForest | all_8_features__RandomForest__14 | {"max_depth": 10, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.989680 | 0.989684 | 0.012384 | 0.987500 |
| all_8_features | RandomForest | all_8_features__RandomForest__15 | {"max_depth": 10, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.984520 | 0.984526 | 0.017544 | 0.983530 |
| all_8_features | RandomForest | all_8_features__RandomForest__16 | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.989680 | 0.989684 | 0.012384 | 0.987500 |
| all_8_features | RandomForest | all_8_features__RandomForest__17 | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.985552 | 0.985558 | 0.016512 | 0.984327 |

### Konfigurasi baseline terpilih

| Cakupan | Model | Konfigurasi terpilih | Macro-F1 val | Ordinal MAE val |
| --- | --- | --- | --- | --- |
| mamdani_4_features | LogisticRegression | {"C": 0.1, "class_weight": null, "l1_ratio": 0.0, "max_iter": 5000, "solver": "lbfgs"} | 0.517096 | 0.592363 |
| mamdani_4_features | DecisionTree | {"criterion": "gini", "max_depth": null, "min_samples_leaf": 5, "random_state": 42} | 0.763553 | 0.264190 |
| mamdani_4_features | RandomForest | {"max_depth": null, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.783418 | 0.240454 |
| all_8_features | LogisticRegression | {"C": 0.1, "class_weight": null, "l1_ratio": 0.0, "max_iter": 5000, "solver": "lbfgs"} | 0.602042 | 0.481940 |
| all_8_features | DecisionTree | {"criterion": "gini", "max_depth": null, "min_samples_leaf": 5, "random_state": 42} | 0.975270 | 0.026832 |
| all_8_features | RandomForest | {"max_depth": 10, "max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 300, "n_jobs": -1, "random_state": 42} | 0.989684 | 0.012384 |

Confusion matrix untuk konfigurasi terpilih disimpan di `outputs/tables/checkpoint_9_baseline_validation_confusion.csv`. Artefak konfigurasi terpilih menyimpan daftar fitur dan hyperparameter agar konfigurasi dapat dikunci tanpa menyimpan rekaman prediksi per observasi.

## Mamdani S1, S2, dan S3

Ketiga skenario memakai implementasi `src/mamdani.py`, rule base `configs/rules.yaml`, sembilan aturan yang sama, operator yang sama, output MF yang sama, centroid 201 titik, dan mapping score yang sama. S2 dibaca dari parameter median Checkpoint 6 tanpa modifikasi. S3 dibaca dari seluruh lima hasil PSO tersimpan; seed 42 ditandai sebagai seed terpilih validation. Tidak ada FCM atau PSO yang dijalankan ulang.

### Hasil validation

| configuration | accuracy | macro_f1 | ordinal_mae | qwk | precision_low | recall_low | precision_mid | recall_mid | precision_high | recall_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1_empirical | 0.402477 | 0.331727 | 0.650155 | 0.313519 | 0.375000 | 0.009375 | 0.314917 | 0.522936 | 0.516746 | 0.670807 |
| S2_FCM_Checkpoint6 | 0.547988 | 0.521724 | 0.564499 | 0.425088 | 0.535055 | 0.906250 | 0.496454 | 0.428135 | 0.696552 | 0.313665 |
| S3_PSO_seed_11 | 0.671827 | 0.660036 | 0.385965 | 0.627007 | 0.676339 | 0.946875 | 0.605178 | 0.571865 | 0.759434 | 0.500000 |
| S3_PSO_seed_21 | 0.694530 | 0.685832 | 0.339525 | 0.697046 | 0.707657 | 0.953125 | 0.603896 | 0.568807 | 0.791304 | 0.565217 |
| S3_PSO_seed_42 | 0.708978 | 0.701518 | 0.326109 | 0.707025 | 0.724880 | 0.946875 | 0.631229 | 0.581040 | 0.776000 | 0.602484 |
| S3_PSO_seed_73 | 0.687307 | 0.679856 | 0.345717 | 0.698106 | 0.704057 | 0.921875 | 0.596552 | 0.529052 | 0.761538 | 0.614907 |
| S3_PSO_seed_101 | 0.698658 | 0.684550 | 0.339525 | 0.705353 | 0.701327 | 0.990625 | 0.647541 | 0.483180 | 0.739927 | 0.627329 |

### Diagnostik inferensi

| configuration | n_validation | uncovered_count | low_activation_count_lt_0_1 | out_of_domain_count | small_area_warning_count | mean_max_rule_firing | minimum_output_area | mean_output_area | mean_centroid_score | sd_centroid_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1_empirical | 969 | 0 | 344 | 4 | 5 | 0.2573313007560551 | 1.4473529724635158e-29 | 15.665534560255058 | 61.69673129791545 | 12.361538003247043 |
| S2_FCM_Checkpoint6 | 969 | 0 | 414 | 4 | 2 | 0.25285401568484656 | 1.12629098190165e-27 | 11.615819063944361 | 38.471411855337564 | 18.88167111358489 |
| S3_PSO_seed_11 | 969 | 0 | 139 | 4 | 0 | 0.5035918244801242 | 2.1326958703858837e-07 | 25.38061102904865 | 45.084787855912815 | 18.084189820701468 |
| S3_PSO_seed_21 | 969 | 0 | 312 | 4 | 0 | 0.30404587545337947 | 0.0013501352594439432 | 15.789170804523776 | 46.70817967307231 | 18.178124546675885 |
| S3_PSO_seed_42 | 969 | 0 | 155 | 4 | 0 | 0.4370725656320721 | 0.08698452961290894 | 22.48766870466704 | 47.65656207060871 | 18.676554987180467 |
| S3_PSO_seed_73 | 969 | 0 | 126 | 4 | 0 | 0.46006865364099353 | 0.06065728397499777 | 23.449938816833814 | 47.92496663283731 | 18.9532526097063 |
| S3_PSO_seed_101 | 969 | 0 | 191 | 4 | 0 | 0.38425659438521614 | 1.1747395299164928e-08 | 19.182879702704103 | 47.73992355996056 | 19.52974330605218 |

Firing rendah adalah diagnostik activation, bukan otomatis uncovered. Uncovered dihitung hanya menurut status yang dikembalikan mesin Mamdani (firing/area/centroid tidak valid). Out-of-domain dibandingkan terhadap rentang train_fit.

## Hal yang dibekukan sebelum test

- S1: kuantil empiris train_fit seperti definisi di atas; tidak dioptimasi PSO.
- S2: parameter asli Checkpoint 6.
- S3: kelima solusi tersimpan; seed 42 ditandai pilihan validation.
- Baseline: konfigurasi validation terpilih untuk cakupan empat dan delapan fitur.
- Rule base dan mesin inferensi Mamdani identik di S1/S2/S3.
- Tidak ada evaluasi test dalam checkpoint persiapan ini. Hasil validation hanya dipakai untuk seleksi yang ditetapkan; test tetap menjadi evaluasi final sekali setelah persetujuan.

## Deviasi metodologis dan batasan

Brief awal mendefinisikan S1 sebagai jangkar klinis/domain. Keputusan Checkpoint 9 yang disetujui menggantinya dengan baseline empiris berbasis kuantil. Deviasi ini dicatat secara eksplisit; parameter S1 tidak boleh ditafsirkan sebagai ambang klinis. Validation dipakai untuk memilih konfigurasi baseline sebagaimana brief, sehingga metrik validation bukan estimasi generalisasi final. Hasil final test belum dihitung.
