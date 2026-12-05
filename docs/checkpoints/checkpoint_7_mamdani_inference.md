# Checkpoint 7 — Mamdani Inference System

**Status:** implementasi dasar dan audit numerical feasibility selesai pada train-fit dengan konfigurasi S2 median Checkpoint 6.

## Metode

- Empat fitur numerik dari `train_fit.csv`, 3,877 baris; `Status`, validation, dan test tidak dibaca.
- Gaussian input dalam satuan asli; sembilan generalized rules G-L1–G-H3 dimuat dari `configs/rules.yaml` dan sama untuk S1/S2/S3.
- OR=max, AND=min, implication=min, aggregation=max, centroid. Output 0–100; Low trapezoid (0,0,20,50), Mid triangle (20,50,80), High trapezoid (50,80,100,100); mapping `<35`, `35–<65`, `≥65`.
- Inferensi NumPy batch 128. Cross-check scikit-fuzzy pada 100 sampel acak (seed 42): mean absolute difference 0.000731, P95 0.001051, maksimum 0.001138; toleransi 0,1 poin.

## Hasil numerik

| Ukuran | 201 titik | 501 titik |
|---|---:|---:|
| Centroid valid | 3877 | 3877 |
| Uncovered | 0 | 0 |
| Low activation (<0,1) | 1666 | 1666 |
| Small-area warning (<1e-12) | 1 | 1 |
| Out-of-domain | 0 | 0 |
| Maximum firing mean / median | 0.258305 / 0.184384 | 0.258305 / 0.184384 |
| Luas agregat min–max | 1.502e-15–36.075790 | 1.502e-15–36.076553 |
| Skor mean / SD | 38.692843 / 19.717087 | 38.696777 / 19.706643 |
| Skor median / rentang | 26.364308 / 18.771272–81.115822 | 26.369273 / 18.772299–81.114793 |

Centroid 201 vs 501 titik: selisih absolut mean 0.011725, median 0.002233, P95 0.075408, maksimum 0.075528; perbedaan kelas ordinal 0.

### Kelas output (201 titik)

| Kelas | Jumlah | Persentase |
|---|---:|---:|
| Low Risk | 2209 | 56.98% |
| Mid Risk | 1004 | 25.90% |
| High Risk | 664 | 17.13% |

Distribusi ini adalah keluaran sistem, bukan evaluasi akurasi terhadap target. Skor bukan probabilitas atau diagnosis.

## Firing rendah dan Heart Rate

Sebanyak 1666 baris memiliki maximum firing <0,1. Ini flag diagnostik dan tidak berarti uncovered. Semua baris memiliki firing finite, luas agregat positif/finite, dan centroid valid. Luas minimum 1.502e-15 tetap positif. Small-area warning memakai ambang diagnostik 1e-12 tanpa mengubah skor.

Interval gap Heart Rate Checkpoint 6 [97,5066; 116,698] bpm berisi 268 observasi. Median maximum firing di interval 0.060244, dibanding 0.195830 di luar interval. Sebanyak 191 baris gap memiliki firing <0,1. Gap berkontribusi pada aktivasi rendah lewat AND minimum, tetapi tidak menimbulkan uncovered pada train-fit.

## Batasan dan artefak

Hanya train-fit dan S2 median diperiksa; tidak ada FCM ulang, PSO, evaluasi akurasi, validation, atau test. S1/S3 belum dikonfigurasi. Input out-of-domain tetap diinferensikan dan diberi flag.

Artefak: `src/mamdani.py`, `configs/rules.yaml`, `tests/test_mamdani.py`, `notebooks/07_mamdani_inference.ipynb`, `outputs/tables/checkpoint_7_mamdani_summary.csv`, `checkpoint_7_mamdani_train_fit_inference.csv`, `checkpoint_7_mamdani_rules.csv`, `outputs/figures/checkpoint_7_mamdani_score_distribution.png`, `checkpoint_7_mamdani_example_aggregate.png`.
