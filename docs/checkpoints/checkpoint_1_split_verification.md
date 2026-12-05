# Checkpoint 1 — Verifikasi Data Splitting

**Input:** `dataset/processed/maternal_risk_clean.csv`\
**Direktori output:** `dataset/processed/splits`\
**Seed:** `42`\
**Metode:** stratified holdout pada tingkat grup profil fitur identik; tidak dilakukan EDA atau preprocessing.

Group key sementara dibentuk dari delapan fitur klinis menggunakan nilai CSV persis. `Status` dikecualikan dari key dan digunakan hanya untuk memeriksa konsistensi label/stratifikasi. Group key tidak disimpan ke file keluaran. Pengelompokan ini berdasarkan profil fitur identik, bukan identitas pasien.

## Ukuran partisi

| Partisi | Baris | Persentase aktual | Target nominal |
|---|---:|---:|---:|
| `train_fit` | 3.877 | 64.00% | 64% |
| `val` | 969 | 16.00% | 16% |
| `test` | 1.212 | 20.01% | 20% |

Total baris partisi: **6.058** dari **6.058** baris input.

## Distribusi kelas dan perbandingan proporsi

Kolom ‘proporsi kelas’ adalah persentase kelas di dalam partisi. Kolom ‘proporsi keseluruhan’ adalah persentase kelas pada dataset bersih sebelum split.

| Partisi | Kelas | Jumlah | Proporsi kelas | Proporsi keseluruhan |
|---|---|---:|---:|---:|
| `train_fit` | High Risk | 1.291 | 33.30% | 33.28% |
| `train_fit` | Mid Risk | 1.307 | 33.71% | 33.72% |
| `train_fit` | Low Risk | 1.279 | 32.99% | 33.00% |
| `val` | High Risk | 322 | 33.23% | 33.28% |
| `val` | Mid Risk | 327 | 33.75% | 33.72% |
| `val` | Low Risk | 320 | 33.02% | 33.00% |
| `test` | High Risk | 403 | 33.25% | 33.28% |
| `test` | Mid Risk | 409 | 33.75% | 33.72% |
| `test` | Low Risk | 400 | 33.00% | 33.00% |

## Verifikasi integritas dan privasi

- Profil delapan fitur identik hanya memiliki satu kelas target sebelum split: **terverifikasi**; jumlah profil unik = 6.057.
- Tidak ada profil identik tersebar lintas partisi: **terverifikasi**.
- Tidak ada kolom identitas dalam input maupun file hasil; group key tidak menjadi kolom output: **terverifikasi**.
- Missing value pada setiap partisi: train_fit = 0, val = 0, test = 0.
- Multiset seluruh baris ketiga partisi sama persis dengan input; tidak ada baris hilang atau tergandakan lintas partisi: **terverifikasi**.
- Seed tetap 42; splitting dapat dijalankan ulang melalui `python3 src/splitting.py`.

## Catatan metodologis

Pembagian test dilakukan lebih dahulu sebesar 20%; validation diambil sebesar 20% dari sisa 80%. Alokasi distratifikasi menurut `Status` pada tingkat grup profil. Bila ukuran grup membuat proporsi nominal tidak dapat dicapai, grup tidak dipecah dan persentase aktual di atas menjadi acuan. Pembagian berdasarkan profil identik tidak mewakili pengelompokan pasien; batasan bahwa pengaitan pasien/sesi tidak dapat diverifikasi dari CSV tetap berlaku.
