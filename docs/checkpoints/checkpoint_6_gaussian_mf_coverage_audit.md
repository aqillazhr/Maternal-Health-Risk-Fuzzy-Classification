# Checkpoint 6 — Gaussian Membership Function Coverage and Validation

**Status:** audit selesai dari hasil aktual; tidak ada refit FCM, perubahan parameter, PSO, rule base, atau inferensi Mamdani.

## Ruang lingkup dan sumber parameter

- Data observasi: `dataset/processed/splits/train_fit.csv`, **3,877 baris**; hanya empat kolom terpilih dibaca.
- Fitur: `Diastolic Blood Pressure(mm Hg)`, `Heart rate(bpm)`, `Age`, `BMI(kg/m 2)`. `Status` tidak dimuat; validation dan test tidak dibaca.
- Parameter sumber: `outputs/tables/checkpoint_5_featurewise_fcm_centers_sigmas.csv` dari lima seed Checkpoint 5. Median pusat dan sigma adalah agregat antar-seed, bukan satu run tertentu.
- Fungsi yang diaudit: `μ(x)=exp(-((x-c)^2)/(2σ^2))`; nilai fitur dan parameter berada dalam satuan asli.
- Label Low/Medium/High hanya mengikuti urutan pusat nilai fitur. Label tersebut bukan kelas risiko.

## Parameter representatif dan stabilitas seed

| feature | linguistic_label_by_value_order | center_median | center_mean | center_sd | center_min | center_max | sigma_median | sigma_mean | sigma_sd | sigma_min | sigma_max | n_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Age | Low | 21.5287 | 21.5287 | 3.808e-07 | 21.5287 | 21.5287 | 1.68368 | 1.68368 | 1.408e-07 | 1.68368 | 1.68368 | 5 |
| Age | Medium | 27.7832 | 27.7832 | 1.6442e-06 | 27.7832 | 27.7832 | 2.09498 | 2.09498 | 6.06e-08 | 2.09498 | 2.09498 | 5 |
| Age | High | 34.7958 | 34.7958 | 1.4454e-06 | 34.7958 | 34.7958 | 2.98029 | 2.98029 | 1.852e-07 | 2.98029 | 2.9803 | 5 |
| BMI(kg/m 2) | Low | 19.1785 | 19.1785 | 2.826e-07 | 19.1785 | 19.1785 | 0.686023 | 0.686023 | 1.199e-07 | 0.686023 | 0.686023 | 5 |
| BMI(kg/m 2) | Medium | 21.6828 | 21.6828 | 8.549e-07 | 21.6828 | 21.6828 | 0.754811 | 0.754811 | 1.16e-08 | 0.754811 | 0.754811 | 5 |
| BMI(kg/m 2) | High | 24.1936 | 24.1936 | 4.913e-07 | 24.1936 | 24.1936 | 0.846766 | 0.846766 | 9.73e-08 | 0.846765 | 0.846766 | 5 |
| Diastolic Blood Pressure(mm Hg) | Low | 80.351 | 80.351 | 9.573e-07 | 80.351 | 80.351 | 3.44066 | 3.44066 | 1.727e-07 | 3.44066 | 3.44066 | 5 |
| Diastolic Blood Pressure(mm Hg) | Medium | 87.2818 | 87.2818 | 1.3521e-06 | 87.2818 | 87.2818 | 2.8723 | 2.8723 | 1.406e-07 | 2.8723 | 2.8723 | 5 |
| Diastolic Blood Pressure(mm Hg) | High | 97.4351 | 97.4351 | 8.787e-07 | 97.4351 | 97.4351 | 3.86631 | 3.86631 | 1.76e-08 | 3.86631 | 3.86631 | 5 |
| Heart rate(bpm) | Low | 69.4814 | 69.4814 | 1.8713e-06 | 69.4814 | 69.4814 | 7.62605 | 7.62605 | 2.927e-07 | 7.62605 | 7.62605 | 5 |
| Heart rate(bpm) | Medium | 86.4122 | 86.4122 | 2.1507e-06 | 86.4122 | 86.4122 | 7.1496 | 7.1496 | 4.827e-07 | 7.1496 | 7.1496 | 5 |
| Heart rate(bpm) | High | 133.186 | 133.186 | 9.635e-07 | 133.186 | 133.186 | 10.6251 | 10.6251 | 5.387e-07 | 10.6251 | 10.6251 | 5 |

Median dipakai sebagai kandidat representatif. Mean, SD sampel, minimum, dan maksimum menunjukkan variasi parameter lima seed. Median tidak harus sama dengan parameter dari salah satu run tertentu.

## Coverage empiris pada train_fit

| feature | n | feature_min | feature_max | max_membership_mean | max_membership_sd | max_membership_median | max_membership_min | max_membership_p10 | max_membership_p25 | max_membership_p75 | max_membership_p90 | max_membership_max | sum_memberships_mean | sum_memberships_sd | sum_memberships_median | sum_memberships_p10 | sum_memberships_p90 | count_max_membership_below_0.1 | percent_max_membership_below_0.1 | count_max_membership_below_0.2 | percent_max_membership_below_0.2 | count_max_membership_below_0.3 | percent_max_membership_below_0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diastolic Blood Pressure(mm Hg) | 3877 | 57 | 125 | 0.777923 | 0.253317 | 0.891504 | 0 | 0.432631 | 0.673888 | 0.982369 | 0.994809 | 0.995199 | 0.939526 | 0.273383 | 1.03506 | 0.634991 | 1.17594 | 175 | 4.5138 | 192 | 4.95228 | 229 | 5.90663 |
| Heart rate(bpm) | 3877 | 45 | 150 | 0.722746 | 0.288137 | 0.813929 | 0.00578326 | 0.209597 | 0.584264 | 0.975641 | 0.99769 | 0.999848 | 0.856575 | 0.336329 | 1.04027 | 0.209715 | 1.09415 | 259 | 6.68042 | 373 | 9.62084 | 489 | 12.6128 |
| Age | 3877 | 15 | 46 | 0.724737 | 0.256407 | 0.696114 | 0.00054316 | 0.340548 | 0.644021 | 0.951889 | 0.964974 | 0.997656 | 0.794796 | 0.238479 | 0.845269 | 0.537666 | 0.995758 | 122 | 3.14676 | 174 | 4.48801 | 195 | 5.02966 |
| BMI(kg/m 2) | 3877 | 15.6 | 27.9 | 0.700562 | 0.257645 | 0.773813 | 1.23e-06 | 0.330002 | 0.502358 | 0.920919 | 0.988027 | 0.999971 | 0.752404 | 0.22117 | 0.797947 | 0.474328 | 0.994588 | 102 | 2.6309 | 146 | 3.7658 | 311 | 8.02167 |

Jumlah di bawah 0,1, 0,2, dan 0,3 merupakan hitungan deskriptif untuk maksimum membership dari tiga Gaussian pada setiap observasi. Threshold ini bukan kriteria kelulusan universal. `sum_memberships` tidak diharapkan bernilai satu karena Gaussian tidak dinormalisasi.

### Rentang kontinu dengan coverage rendah

| feature | threshold | low_coverage_interval_count | low_coverage_intervals_input_units | total_low_coverage_span_input_units | fraction_of_observed_range_low_coverage |
| --- | --- | --- | --- | --- | --- |
| Diastolic Blood Pressure(mm Hg) | 0.1 | 2 | [57, 72.9675]; [105.732, 125] | 35.2354 | 0.518168 |
| Diastolic Blood Pressure(mm Hg) | 0.2 | 2 | [57, 74.1781]; [104.372, 125] | 37.8063 | 0.555975 |
| Diastolic Blood Pressure(mm Hg) | 0.3 | 2 | [57, 75.012]; [103.435, 125] | 39.5773 | 0.582019 |
| Heart rate(bpm) | 0.1 | 2 | [45, 53.1161]; [101.755, 110.384] | 16.7456 | 0.159482 |
| Heart rate(bpm) | 0.2 | 2 | [45, 55.7993]; [99.2394, 114.123] | 25.6827 | 0.244597 |
| Heart rate(bpm) | 0.3 | 3 | [45, 57.6476]; [97.5066, 116.698]; [149.673, 150] | 32.1659 | 0.306342 |
| Age | 0.1 | 2 | [15, 17.9156]; [41.1915, 46] | 7.72415 | 0.249166 |
| Age | 0.2 | 2 | [15, 18.508]; [40.1429, 46] | 9.36514 | 0.302101 |
| Age | 0.3 | 3 | [15, 18.9161]; [24.1414, 24.5323]; [39.4205, 46] | 10.8864 | 0.351175 |
| BMI(kg/m 2) | 0.1 | 2 | [15.6, 17.7063]; [26.0107, 27.9] | 3.99555 | 0.324842 |
| BMI(kg/m 2) | 0.2 | 2 | [15.6, 17.9477]; [25.7128, 27.9] | 4.53486 | 0.368687 |
| BMI(kg/m 2) | 0.3 | 4 | [15.6, 18.1139]; [20.243, 20.5116]; [22.8541, 22.8796]; [25.5076, 27.9] | 5.20041 | 0.422797 |

Rentang dihitung analitik dari syarat semua μ < threshold, dibatasi pada minimum dan maksimum fitur `train_fit`. Tidak ada penghalusan atau clipping parameter.

## Overlap dan titik tengah antarpusat

### Nilai membership di titik tengah pusat berdekatan

| feature | left_rank | left_label | right_rank | right_label | left_center | right_center | center_gap | midpoint | membership_left_at_midpoint | membership_right_at_midpoint | membership_third_gaussian_at_midpoint | maximum_membership_at_midpoint | sum_memberships_at_midpoint | gap_over_sigma_sum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diastolic Blood Pressure(mm Hg) | 1 | Low | 2 | Medium | 80.351 | 87.2818 | 6.93078 | 83.8164 | 0.602171 | 0.482968 | 0.00202202 | 0.602171 | 1.08716 | 1.09787 |
| Diastolic Blood Pressure(mm Hg) | 2 | Medium | 3 | High | 87.2818 | 97.4351 | 10.1533 | 92.3585 | 0.209728 | 0.422296 | 0.00226637 | 0.422296 | 0.63429 | 1.50674 |
| Heart rate(bpm) | 1 | Low | 2 | Medium | 69.4814 | 86.4122 | 16.9308 | 77.9468 | 0.540035 | 0.496102 | 1.35e-06 | 0.540035 | 1.03614 | 1.14586 |
| Heart rate(bpm) | 2 | Medium | 3 | High | 86.4122 | 133.186 | 46.7733 | 109.799 | 0.00474878 | 0.0887104 | 8.5e-07 | 0.0887104 | 0.0934601 | 2.63146 |
| Age | 1 | Low | 2 | Medium | 21.5287 | 27.7832 | 6.25446 | 24.656 | 0.178185 | 0.328207 | 0.00306453 | 0.328207 | 0.509457 | 1.65521 |
| Age | 2 | Medium | 3 | High | 27.7832 | 34.7958 | 7.01266 | 31.2895 | 0.246448 | 0.500533 | 5e-08 | 0.500533 | 0.746981 | 1.38173 |
| BMI(kg/m 2) | 1 | Low | 2 | Medium | 19.1785 | 21.6828 | 2.50438 | 20.4307 | 0.189033 | 0.252576 | 5.149e-05 | 0.252576 | 0.44166 | 1.73814 |
| BMI(kg/m 2) | 2 | Medium | 3 | High | 21.6828 | 24.1936 | 2.51076 | 22.9382 | 0.250809 | 0.333208 | 3e-07 | 0.333208 | 0.584017 | 1.56768 |

### Overlap maksimum pasangan Gaussian berdekatan

| feature | left_rank | left_label | right_rank | right_label | center_gap | gap_over_sigma_sum | max_min_membership_on_observed_range | input_value_at_max_min_overlap | left_membership_at_max_min_overlap | right_membership_at_max_min_overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diastolic Blood Pressure(mm Hg) | 1 | Low | 2 | Medium | 6.93078 | 1.09787 | 0.547256 | 84.1279 | 0.547442 | 0.547256 |
| Diastolic Blood Pressure(mm Hg) | 2 | Medium | 3 | High | 10.1533 | 1.50674 | 0.321341 | 91.6093 | 0.321435 | 0.321341 |
| Heart rate(bpm) | 1 | Low | 2 | Medium | 16.9308 | 1.14586 | 0.518654 | 78.2199 | 0.518654 | 0.518678 |
| Heart rate(bpm) | 2 | Medium | 3 | High | 46.7733 | 2.63146 | 0.0313568 | 105.226 | 0.0313599 | 0.0313568 |
| Age | 1 | Low | 2 | Medium | 6.25446 | 1.65521 | 0.254134 | 24.3155 | 0.254158 | 0.254134 |
| Age | 2 | Medium | 3 | High | 7.01266 | 1.38173 | 0.384955 | 30.6779 | 0.384955 | 0.384981 |
| BMI(kg/m 2) | 1 | Low | 2 | Medium | 2.50438 | 1.73814 | 0.220756 | 20.3709 | 0.220756 | 0.22081 |
| BMI(kg/m 2) | 2 | Medium | 3 | High | 2.51076 | 1.56768 | 0.292618 | 22.8661 | 0.292667 | 0.292618 |

Overlap dilaporkan sebagai nilai maksimum `min(μ_left, μ_right)` pada rentang observasi; `gap_over_sigma_sum` adalah rasio jarak pusat terhadap jumlah kedua sigma. Keduanya adalah diagnostik deskriptif, tanpa cutoff universal.

## Perhatian khusus: Heart Rate

Untuk pasangan Medium–High, jarak pusat aktual 46.7733 bpm (pusat 86.4122 dan 133.186); titik tengah 109.799 bpm memberi μ_Medium=0.00474878, μ_High=0.0887104, dan maksimum tiga membership=0.0887104. Rasio gap/(σ_Medium+σ_High)=2.63146; overlap maksimum `min(μ_Medium, μ_High)` pada rentang train-fit adalah 0.0313568.
Angka tersebut menunjukkan secara langsung apakah celah antar-Gaussian berdampak pada coverage; interpretasinya dibatasi pada rentang data yang diamati dan tidak menjadi alasan untuk mengubah sigma otomatis.

## Interpretasi dan batasan

- Posisi, lebar, overlap, serta interval dengan maksimum membership rendah dibaca per fitur dan hanya pada rentang train-fit.
- Gaussian tetap dievaluasi di seluruh rentang minimum–maksimum fitur; input di luar rentang tersebut tidak diaudit pada checkpoint ini.
- Coverage rendah atau overlap yang kecil dilaporkan apa adanya. Alternatif untuk peninjauan selanjutnya mencakup revisi representasi MF yang memiliki plateau/shoulder, jumlah atau definisi MF berbeda, atau justifikasi domain untuk sigma; alternatif itu belum diterapkan dan perlu persetujuan metodologis.
- Tidak ada sigma floor atau penyesuaian pusat. Bila suatu nilai input memiliki maksimum membership rendah, hal tersebut tidak otomatis berarti observasi salah atau harus dihapus.
- Histogram dan membership memakai sumbu berbeda: density pada sumbu kiri dan μ(x) 0–1 pada sumbu kanan. Arsiran menunjukkan semua μ di bawah 0,1 untuk membantu inspeksi visual.
- Audit ini belum memeriksa cakupan aturan atau output risiko. Tidak ada `Status`, Mamdani inference, PSO, validation/test, atau klaim validitas klinis.

## Artefak

- Parameter representatif: `outputs/tables/checkpoint_6_gaussian_parameters_representative.csv`.
- Ringkasan coverage: `outputs/tables/checkpoint_6_gaussian_coverage_summary.csv`.
- Diagnostik overlap: `outputs/tables/checkpoint_6_gaussian_overlap_diagnostics.csv`.
- Membership titik tengah: `outputs/tables/checkpoint_6_gaussian_midpoint_membership.csv`.
- Rentang coverage rendah: `outputs/tables/checkpoint_6_gaussian_low_coverage_intervals.csv`.
- Empat grafik PNG 300 DPI: satu grafik untuk masing-masing fitur di `outputs/figures/`.
