# Checkpoint 4d — Analisis Clusterability

## Tujuan dan batasan data

Analisis menggunakan 3,877 observasi dan delapan fitur numerik dari train_fit.csv. Status tidak digunakan untuk clustering maupun evaluasi clusterability. Tidak ada dataset yang diubah.

## Metode

Empat scaler di-fit pada train-fit. K-Means menggunakan k-means++, n_init=20, max_iter=1000, seed [11, 21, 42, 73, 101], k=[2, 3, 4, 5, 6]; total 100 run. Silhouette memakai sampling berstrata hingga 1,500 observasi. Sampel memiliki minimal dua anggota per cluster jika alokasi memungkinkan. Pembobotan aktual/alokasi membantu representasi proporsi cluster, tetapi jarak Silhouette tetap dihitung pada subset. Anggota subset dapat berbeda antarrun karena partisi masing-masing run berbeda. Calinski–Harabasz, Davies–Bouldin, dan inertia memakai seluruh observasi. PCA hanya visualisasi.

## Metrik seluruh kombinasi scaler dan k

| Scaler | k | Silhouette mean ± SD | Run Silhouette valid | Total run | Semua run mencakup k cluster | Calinski–Harabasz mean ± SD | Davies–Bouldin mean ± SD | Inertia mean ± SD |
|---|---|---|---|---|---|---|---|---|
| MinMaxScaler | 2 | 0.1837 ± 0.0057 | 5 | 5 | True | 665.1621 ± 0.0115 | 2.2666 ± 0.0011 | 933.3626 ± 0.0019 |
| MinMaxScaler | 3 | 0.1340 ± 0.0025 | 5 | 5 | True | 604.4600 ± 0.0112 | 2.0830 ± 0.0019 | 833.4823 ± 0.0039 |
| MinMaxScaler | 4 | 0.1389 ± 0.0059 | 5 | 5 | True | 565.2821 ± 2.0358 | 1.8601 ± 0.0084 | 760.5587 ± 0.8350 |
| MinMaxScaler | 5 | 0.1388 ± 0.0032 | 5 | 5 | True | 539.6364 ± 0.0153 | 1.7252 ± 0.0023 | 702.1484 ± 0.0069 |
| MinMaxScaler | 6 | 0.1462 ± 0.0050 | 5 | 5 | True | 506.9133 ± 0.0915 | 1.7542 ± 0.0195 | 660.8693 ± 0.0473 |
| RobustScaler_10_90 | 2 | 0.1814 ± 0.0014 | 5 | 5 | True | 626.1312 ± 0.0032 | 2.3350 ± 0.0001 | 4237.6861 ± 0.0023 |
| RobustScaler_10_90 | 3 | 0.1838 ± 0.0027 | 5 | 5 | True | 615.3225 ± 0.0027 | 2.0150 ± 0.0006 | 3735.7051 ± 0.0039 |
| RobustScaler_10_90 | 4 | 0.1632 ± 0.0041 | 5 | 5 | True | 557.3914 ± 0.0045 | 1.9535 ± 0.0009 | 3438.0446 ± 0.0031 |
| RobustScaler_10_90 | 5 | 0.1360 ± 0.0026 | 5 | 5 | True | 517.0246 ± 0.0083 | 1.9592 ± 0.0018 | 3208.6368 ± 0.0194 |
| RobustScaler_10_90 | 6 | 0.1340 ± 0.0042 | 5 | 5 | True | 489.4084 ± 0.0118 | 1.8355 ± 0.0006 | 3015.9163 ± 0.0281 |
| RobustScaler_25_75 | 2 | 0.6797 ± 0.0075 | 5 | 5 | True | 4034.5038 ± 0.0000 | 0.5505 ± 0.0000 | 93621.4324 ± 0.0000 |
| RobustScaler_25_75 | 3 | 0.6641 ± 0.0000 | 5 | 5 | True | 7141.8180 ± 0.0000 | 0.5103 ± 0.0000 | 40771.1652 ± 0.0000 |
| RobustScaler_25_75 | 4 | 0.6442 ± 0.0056 | 5 | 5 | True | 6788.8679 ± 0.0000 | 0.6524 ± 0.0000 | 30533.3739 ± 0.0000 |
| RobustScaler_25_75 | 5 | 0.5907 ± 0.0034 | 5 | 5 | True | 6277.2700 ± 0.0061 | 0.7817 ± 0.0000 | 25531.4217 ± 0.0246 |
| RobustScaler_25_75 | 6 | 0.5826 ± 0.0046 | 5 | 5 | True | 5870.1646 ± 0.0143 | 0.8335 ± 0.0002 | 22266.6080 ± 0.0360 |
| StandardScaler | 2 | 0.1728 ± 0.0020 | 5 | 5 | True | 618.4196 ± 0.0020 | 2.3685 ± 0.0001 | 26747.3517 ± 0.0086 |
| StandardScaler | 3 | 0.1685 ± 0.0016 | 5 | 5 | True | 535.5397 ± 0.0026 | 2.1719 ± 0.0010 | 24298.1039 ± 0.0253 |
| StandardScaler | 4 | 0.1601 ± 0.0284 | 5 | 5 | True | 480.5529 ± 3.1325 | 2.0215 ± 0.0488 | 22602.6672 ± 40.0706 |
| StandardScaler | 5 | 0.1213 ± 0.0033 | 5 | 5 | True | 460.5556 ± 0.0266 | 1.9705 ± 0.0011 | 21016.6909 ± 0.4080 |
| StandardScaler | 6 | 0.1297 ± 0.0022 | 5 | 5 | True | 439.8858 ± 0.0028 | 1.8472 ± 0.0004 | 19778.3340 ± 0.0503 |

## Distribusi ukuran cluster untuk seluruh kombinasi scaler dan k

| Scaler | k | Cluster terkecil, count mean ± SD | Cluster terbesar, count mean ± SD | Cluster terkecil, persen mean ± SD | Cluster terbesar, persen mean ± SD | Run dengan cluster kosong |
|---|---|---|---|---|---|---|
| MinMaxScaler | 2 | 1352.8 ± 5.2 | 2524.2 ± 5.2 | 34.89% ± 0.13% | 65.11% ± 0.13% | 0 |
| MinMaxScaler | 3 | 686.4 ± 0.5 | 1808.8 ± 4.5 | 17.70% ± 0.01% | 46.65% ± 0.12% | 0 |
| MinMaxScaler | 4 | 543.4 ± 48.9 | 1583.2 ± 30.9 | 14.02% ± 1.26% | 40.84% ± 0.80% | 0 |
| MinMaxScaler | 5 | 488.6 ± 9.8 | 1245.4 ± 4.2 | 12.60% ± 0.25% | 32.12% ± 0.11% | 0 |
| MinMaxScaler | 6 | 256.2 ± 4.8 | 1106.8 ± 119.1 | 6.61% ± 0.12% | 28.55% ± 3.07% | 0 |
| RobustScaler_10_90 | 2 | 1549.8 ± 3.1 | 2327.2 ± 3.1 | 39.97% ± 0.08% | 60.03% ± 0.08% | 0 |
| RobustScaler_10_90 | 3 | 360.8 ± 0.4 | 2183.2 ± 5.4 | 9.31% ± 0.01% | 56.31% ± 0.14% | 0 |
| RobustScaler_10_90 | 4 | 277.6 ± 2.2 | 1841.6 ± 3.5 | 7.16% ± 0.06% | 47.50% ± 0.09% | 0 |
| RobustScaler_10_90 | 5 | 271.4 ± 0.5 | 1319.4 ± 1.9 | 7.00% ± 0.01% | 34.03% ± 0.05% | 0 |
| RobustScaler_10_90 | 6 | 276.0 ± 0.0 | 1151.4 ± 8.6 | 7.12% ± 0.00% | 29.70% ± 0.22% | 0 |
| RobustScaler_25_75 | 2 | 382.0 ± 0.0 | 3495.0 ± 0.0 | 9.85% ± 0.00% | 90.15% ± 0.00% | 0 |
| RobustScaler_25_75 | 3 | 352.0 ± 0.0 | 3097.0 ± 0.0 | 9.08% ± 0.00% | 79.88% ± 0.00% | 0 |
| RobustScaler_25_75 | 4 | 196.0 ± 0.0 | 2991.0 ± 0.0 | 5.06% ± 0.00% | 77.15% ± 0.00% | 0 |
| RobustScaler_25_75 | 5 | 196.0 ± 0.0 | 2904.8 ± 0.4 | 5.06% ± 0.00% | 74.92% ± 0.01% | 0 |
| RobustScaler_25_75 | 6 | 116.0 ± 0.0 | 2861.2 ± 1.1 | 2.99% ± 0.00% | 73.80% ± 0.03% | 0 |
| StandardScaler | 2 | 1575.4 ± 1.3 | 2301.6 ± 1.3 | 40.63% ± 0.03% | 59.37% ± 0.03% | 0 |
| StandardScaler | 3 | 870.0 ± 0.0 | 2015.6 ± 3.6 | 22.44% ± 0.00% | 51.99% ± 0.09% | 0 |
| StandardScaler | 4 | 368.6 ± 198.1 | 1811.8 ± 308.0 | 9.51% ± 5.11% | 46.73% ± 7.94% | 0 |
| StandardScaler | 5 | 270.2 ± 0.8 | 1224.8 ± 6.3 | 6.97% ± 0.02% | 31.59% ± 0.16% | 0 |
| StandardScaler | 6 | 247.6 ± 0.5 | 1142.8 ± 1.3 | 6.39% ± 0.01% | 29.48% ± 0.03% | 0 |

## Jumlah dan persentase cluster untuk k=3 pada setiap seed

| Scaler | Seed | ID cluster arbitrer | Jumlah | Persentase |
|---|---|---|---|---|
| MinMaxScaler | 11 | 0 | 1382 | 35.646 |
| MinMaxScaler | 11 | 1 | 687 | 17.720 |
| MinMaxScaler | 11 | 2 | 1808 | 46.634 |
| MinMaxScaler | 21 | 0 | 1382 | 35.646 |
| MinMaxScaler | 21 | 1 | 687 | 17.720 |
| MinMaxScaler | 21 | 2 | 1808 | 46.634 |
| MinMaxScaler | 42 | 0 | 1378 | 35.543 |
| MinMaxScaler | 42 | 1 | 686 | 17.694 |
| MinMaxScaler | 42 | 2 | 1813 | 46.763 |
| MinMaxScaler | 73 | 0 | 1378 | 35.543 |
| MinMaxScaler | 73 | 1 | 686 | 17.694 |
| MinMaxScaler | 73 | 2 | 1813 | 46.763 |
| MinMaxScaler | 101 | 0 | 686 | 17.694 |
| MinMaxScaler | 101 | 1 | 1802 | 46.479 |
| MinMaxScaler | 101 | 2 | 1389 | 35.827 |
| RobustScaler_10_90 | 11 | 0 | 360 | 9.286 |
| RobustScaler_10_90 | 11 | 1 | 2184 | 56.332 |
| RobustScaler_10_90 | 11 | 2 | 1333 | 34.382 |
| RobustScaler_10_90 | 21 | 0 | 361 | 9.311 |
| RobustScaler_10_90 | 21 | 1 | 1334 | 34.408 |
| RobustScaler_10_90 | 21 | 2 | 2182 | 56.281 |
| RobustScaler_10_90 | 42 | 0 | 361 | 9.311 |
| RobustScaler_10_90 | 42 | 1 | 1337 | 34.485 |
| RobustScaler_10_90 | 42 | 2 | 2179 | 56.203 |
| RobustScaler_10_90 | 73 | 0 | 1337 | 34.485 |
| RobustScaler_10_90 | 73 | 1 | 2179 | 56.203 |
| RobustScaler_10_90 | 73 | 2 | 361 | 9.311 |
| RobustScaler_10_90 | 101 | 0 | 1324 | 34.150 |
| RobustScaler_10_90 | 101 | 1 | 2192 | 56.539 |
| RobustScaler_10_90 | 101 | 2 | 361 | 9.311 |
| RobustScaler_25_75 | 11 | 0 | 3097 | 79.881 |
| RobustScaler_25_75 | 11 | 1 | 352 | 9.079 |
| RobustScaler_25_75 | 11 | 2 | 428 | 11.039 |
| RobustScaler_25_75 | 21 | 0 | 3097 | 79.881 |
| RobustScaler_25_75 | 21 | 1 | 352 | 9.079 |
| RobustScaler_25_75 | 21 | 2 | 428 | 11.039 |
| RobustScaler_25_75 | 42 | 0 | 3097 | 79.881 |
| RobustScaler_25_75 | 42 | 1 | 352 | 9.079 |
| RobustScaler_25_75 | 42 | 2 | 428 | 11.039 |
| RobustScaler_25_75 | 73 | 0 | 3097 | 79.881 |
| RobustScaler_25_75 | 73 | 1 | 352 | 9.079 |
| RobustScaler_25_75 | 73 | 2 | 428 | 11.039 |
| RobustScaler_25_75 | 101 | 0 | 3097 | 79.881 |
| RobustScaler_25_75 | 101 | 1 | 352 | 9.079 |
| RobustScaler_25_75 | 101 | 2 | 428 | 11.039 |
| StandardScaler | 11 | 0 | 993 | 25.613 |
| StandardScaler | 11 | 1 | 2014 | 51.947 |
| StandardScaler | 11 | 2 | 870 | 22.440 |
| StandardScaler | 21 | 0 | 870 | 22.440 |
| StandardScaler | 21 | 1 | 2014 | 51.947 |
| StandardScaler | 21 | 2 | 993 | 25.613 |
| StandardScaler | 42 | 0 | 993 | 25.613 |
| StandardScaler | 42 | 1 | 870 | 22.440 |
| StandardScaler | 42 | 2 | 2014 | 51.947 |
| StandardScaler | 73 | 0 | 985 | 25.406 |
| StandardScaler | 73 | 1 | 2022 | 52.154 |
| StandardScaler | 73 | 2 | 870 | 22.440 |
| StandardScaler | 101 | 0 | 870 | 22.440 |
| StandardScaler | 101 | 1 | 993 | 25.613 |
| StandardScaler | 101 | 2 | 2014 | 51.947 |

ID cluster arbitrer dapat bertukar antar-seed. Tabel ini menunjukkan count tiap ID pada masing-masing run, bukan pemadanan identitas cluster.

## Stabilitas ARI antar-seed

| Scaler | k | Pasangan seed | ARI mean | ARI SD | ARI min | ARI max |
|---|---|---|---|---|---|---|
| MinMaxScaler | 2 | 10 | 0.986 | 0.010 | 0.975 | 1.000 |
| MinMaxScaler | 3 | 10 | 0.986 | 0.010 | 0.974 | 1.000 |
| MinMaxScaler | 4 | 10 | 0.896 | 0.114 | 0.758 | 0.993 |
| MinMaxScaler | 5 | 10 | 0.982 | 0.008 | 0.974 | 0.994 |
| MinMaxScaler | 6 | 10 | 0.705 | 0.230 | 0.508 | 0.996 |
| RobustScaler_10_90 | 2 | 10 | 0.996 | 0.003 | 0.993 | 1.000 |
| RobustScaler_10_90 | 3 | 10 | 0.994 | 0.004 | 0.988 | 1.000 |
| RobustScaler_10_90 | 4 | 10 | 0.992 | 0.004 | 0.987 | 1.000 |
| RobustScaler_10_90 | 5 | 10 | 0.980 | 0.010 | 0.961 | 0.991 |
| RobustScaler_10_90 | 6 | 10 | 0.989 | 0.006 | 0.980 | 0.998 |
| RobustScaler_25_75 | 2 | 10 | 1.000 | 0.000 | 1.000 | 1.000 |
| RobustScaler_25_75 | 3 | 10 | 1.000 | 0.000 | 1.000 | 1.000 |
| RobustScaler_25_75 | 4 | 10 | 1.000 | 0.000 | 1.000 | 1.000 |
| RobustScaler_25_75 | 5 | 10 | 1.000 | 0.001 | 0.999 | 1.000 |
| RobustScaler_25_75 | 6 | 10 | 0.999 | 0.001 | 0.998 | 1.000 |
| StandardScaler | 2 | 10 | 0.998 | 0.001 | 0.996 | 1.000 |
| StandardScaler | 3 | 10 | 0.997 | 0.003 | 0.993 | 1.000 |
| StandardScaler | 4 | 10 | 0.782 | 0.263 | 0.470 | 0.999 |
| StandardScaler | 5 | 10 | 0.982 | 0.011 | 0.968 | 1.000 |
| StandardScaler | 6 | 10 | 0.995 | 0.004 | 0.990 | 1.000 |

## Kontribusi fitur terhadap squared Euclidean distance

Proporsi varians setelah scaling merepresentasikan kontribusi marginal fitur terhadap ekspektasi squared difference pasangan sampel. Ini bukan kontribusi kausal atau ukuran kontribusi terhadap assignment cluster tertentu.

| Scaler | Fitur | Varians | Kontribusi (%) | Q10 | Median | Q90 | IQR scaled | Rentang scaled |
|---|---|---|---|---|---|---|---|---|
| StandardScaler | Age | 1.000 | 12.500 | -1.119 | -0.238 | 1.346 | 1.408 | 5.457 |
| StandardScaler | Body Temperature(F)  | 1.000 | 12.500 | -1.046 | -0.074 | 0.972 | 0.149 | 6.727 |
| StandardScaler | Heart rate(bpm) | 1.000 | 12.500 | -0.805 | -0.236 | 1.778 | 0.832 | 4.598 |
| StandardScaler | Systolic Blood Pressure(mm Hg) | 1.000 | 12.500 | -1.373 | -0.085 | 1.554 | 1.229 | 4.449 |
| StandardScaler | Diastolic Blood Pressure(mm Hg) | 1.000 | 12.500 | -0.970 | -0.056 | 1.381 | 1.306 | 8.883 |
| StandardScaler | BMI(kg/m 2) | 1.000 | 12.500 | -1.233 | -0.067 | 1.379 | 1.632 | 5.737 |
| StandardScaler | Blood Glucose(HbA1c) | 1.000 | 12.500 | -1.335 | 0.026 | 1.387 | 1.588 | 4.537 |
| StandardScaler | Blood Glucose(Fasting hour-mg/dl) | 1.000 | 12.500 | -1.442 | 0.219 | 1.326 | 1.329 | 5.204 |
| MinMaxScaler | Age | 0.034 | 11.904 | 0.161 | 0.323 | 0.613 | 0.258 | 1.000 |
| MinMaxScaler | Body Temperature(F)  | 0.022 | 7.835 | 0.256 | 0.400 | 0.556 | 0.022 | 1.000 |
| MinMaxScaler | Heart rate(bpm) | 0.047 | 16.770 | 0.219 | 0.343 | 0.781 | 0.181 | 1.000 |
| MinMaxScaler | Systolic Blood Pressure(mm Hg) | 0.051 | 17.914 | 0.171 | 0.461 | 0.829 | 0.276 | 1.000 |
| MinMaxScaler | Diastolic Blood Pressure(mm Hg) | 0.013 | 4.493 | 0.338 | 0.441 | 0.603 | 0.147 | 1.000 |
| MinMaxScaler | BMI(kg/m 2) | 0.030 | 10.771 | 0.260 | 0.463 | 0.715 | 0.285 | 1.000 |
| MinMaxScaler | Blood Glucose(HbA1c) | 0.049 | 17.221 | 0.100 | 0.400 | 0.700 | 0.350 | 1.000 |
| MinMaxScaler | Blood Glucose(Fasting hour-mg/dl) | 0.037 | 13.091 | 0.149 | 0.468 | 0.681 | 0.255 | 1.000 |
| RobustScaler_25_75 | Age | 0.504 | 1.023 | -0.625 | 0.000 | 1.125 | 1.000 | 3.875 |
| RobustScaler_25_75 | Body Temperature(F)  | 44.755 | 90.800 | -6.500 | 0.000 | 7.000 | 1.000 | 45.000 |
| RobustScaler_25_75 | Heart rate(bpm) | 1.445 | 2.931 | -0.684 | 0.000 | 2.421 | 1.000 | 5.526 |
| RobustScaler_25_75 | Systolic Blood Pressure(mm Hg) | 0.662 | 1.343 | -1.048 | 0.000 | 1.333 | 1.000 | 3.619 |
| RobustScaler_25_75 | Diastolic Blood Pressure(mm Hg) | 0.586 | 1.189 | -0.700 | 0.000 | 1.100 | 1.000 | 6.800 |
| RobustScaler_25_75 | BMI(kg/m 2) | 0.375 | 0.761 | -0.714 | 0.000 | 0.886 | 1.000 | 3.514 |
| RobustScaler_25_75 | Blood Glucose(HbA1c) | 0.397 | 0.805 | -0.857 | 0.000 | 0.857 | 1.000 | 2.857 |
| RobustScaler_25_75 | Blood Glucose(Fasting hour-mg/dl) | 0.566 | 1.149 | -1.250 | 0.000 | 0.833 | 1.000 | 3.917 |
| RobustScaler_10_90 | Age | 0.165 | 12.967 | -0.357 | 0.000 | 0.643 | 0.571 | 2.214 |
| RobustScaler_10_90 | Body Temperature(F)  | 0.246 | 19.342 | -0.481 | 0.000 | 0.519 | 0.074 | 3.333 |
| RobustScaler_10_90 | Heart rate(bpm) | 0.150 | 11.800 | -0.220 | 0.000 | 0.780 | 0.322 | 1.780 |
| RobustScaler_10_90 | Systolic Blood Pressure(mm Hg) | 0.117 | 9.195 | -0.440 | 0.000 | 0.560 | 0.420 | 1.520 |
| RobustScaler_10_90 | Diastolic Blood Pressure(mm Hg) | 0.181 | 14.246 | -0.389 | 0.000 | 0.611 | 0.556 | 3.778 |
| RobustScaler_10_90 | BMI(kg/m 2) | 0.147 | 11.545 | -0.446 | 0.000 | 0.554 | 0.625 | 2.196 |
| RobustScaler_10_90 | Blood Glucose(HbA1c) | 0.135 | 10.628 | -0.500 | 0.000 | 0.500 | 0.583 | 1.667 |
| RobustScaler_10_90 | Blood Glucose(Fasting hour-mg/dl) | 0.131 | 10.279 | -0.600 | 0.000 | 0.400 | 0.480 | 1.880 |

## Interpretasi deskriptif berdasarkan hasil aktual

- **StandardScaler, k=3:** Silhouette 0.1685 (SD 0.0016; 5/5 run valid); Calinski–Harabasz 535.540 (SD 0.003); Davies–Bouldin 2.1719 (SD 0.0010); ARI stabilitas mean 0.9973, SD 0.0035, rentang 0.9933–1.0000. Rata-rata cluster terkecil 870.0 anggota (22.44%). Tiga kontribusi varians fitur tertinggi: Blood Glucose(Fasting hour-mg/dl): 12.50%; Body Temperature(F) : 12.50%; Diastolic Blood Pressure(mm Hg): 12.50%. Mean Silhouette tertinggi di antara skor valid terdapat pada k=2, mean=0.1728, run valid=5/5.

- **MinMaxScaler, k=3:** Silhouette 0.1340 (SD 0.0025; 5/5 run valid); Calinski–Harabasz 604.460 (SD 0.011); Davies–Bouldin 2.0830 (SD 0.0019); ARI stabilitas mean 0.9860, SD 0.0096, rentang 0.9741–1.0000. Rata-rata cluster terkecil 686.4 anggota (17.70%). Tiga kontribusi varians fitur tertinggi: Systolic Blood Pressure(mm Hg): 17.91%; Blood Glucose(HbA1c): 17.22%; Heart rate(bpm): 16.77%. Mean Silhouette tertinggi di antara skor valid terdapat pada k=2, mean=0.1837, run valid=5/5.

- **RobustScaler_25_75, k=3:** Silhouette 0.6641 (SD 0.0000; 5/5 run valid); Calinski–Harabasz 7141.818 (SD 0.000); Davies–Bouldin 0.5103 (SD 0.0000); ARI stabilitas mean 1.0000, SD 0.0000, rentang 1.0000–1.0000. Rata-rata cluster terkecil 352.0 anggota (9.08%). Tiga kontribusi varians fitur tertinggi: Body Temperature(F) : 90.80%; Heart rate(bpm): 2.93%; Systolic Blood Pressure(mm Hg): 1.34%. Mean Silhouette tertinggi di antara skor valid terdapat pada k=2, mean=0.6797, run valid=5/5.

- **RobustScaler_10_90, k=3:** Silhouette 0.1838 (SD 0.0027; 5/5 run valid); Calinski–Harabasz 615.322 (SD 0.003); Davies–Bouldin 2.0150 (SD 0.0006); ARI stabilitas mean 0.9940, SD 0.0043, rentang 0.9877–1.0000. Rata-rata cluster terkecil 360.8 anggota (9.31%). Tiga kontribusi varians fitur tertinggi: Body Temperature(F) : 19.34%; Diastolic Blood Pressure(mm Hg): 14.25%; Age: 12.97%. Mean Silhouette tertinggi di antara skor valid terdapat pada k=3, mean=0.1838, run valid=5/5.

## Interpretasi dan keterbatasan

Silhouette dan Calinski–Harabasz yang lebih tinggi serta Davies–Bouldin yang lebih rendah dapat mendukung pemisahan internal, tetapi perlu dibaca bersama ukuran cluster, stabilitas, dan kontribusi fitur. Inertia umumnya berkurang saat k bertambah dan bukan dasar keputusan tunggal. K-Means membentuk partisi untuk setiap k yang diminta; metrik internal tidak membuktikan bahwa kelompok alami ada.

Perbedaan hasil antar-scaler dapat mencerminkan perubahan geometri jarak. Angka metrik dari ruang scaler berbeda tidak dibandingkan seolah-olah berada dalam satu ruang yang sama. PCA hanya proyeksi dua dimensi dan bukan dasar tunggal kesimpulan clusterability.

Analisis ini tidak memetakan cluster ke Status, tidak memilih scaler, tidak menjalankan Tahap 2 FCM, tidak membuat Gaussian membership function, dan tidak menjalankan PSO.

## Varians yang dijelaskan PCA

| Scaler | PC1 | PC2 | Dua komponen |
|---|---|---|---|
| StandardScaler | 0.212 | 0.156 | 0.368 |
| MinMaxScaler | 0.228 | 0.179 | 0.407 |
| RobustScaler_25_75 | 0.908 | 0.033 | 0.941 |
| RobustScaler_10_90 | 0.225 | 0.184 | 0.409 |
