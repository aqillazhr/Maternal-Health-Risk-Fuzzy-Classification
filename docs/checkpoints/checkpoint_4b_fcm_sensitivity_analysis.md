# Checkpoint 4b — Rancangan Eksperimen Sensitivitas FCM

**Status: rancangan saja; eksperimen tambahan belum dijalankan.** Dokumen ini menetapkan prosedur, kontrol, keluaran, dan kriteria interpretasi untuk eksperimen sensitivitas. Tidak ada scaler pemenang yang dipilih dan belum ada kesimpulan dari konfigurasi baru.

## Tujuan

1. Menguji apakah degenerasi MinMaxScaler dan StandardScaler berubah ketika matriks membership awal FCM dibentuk dari pusat K-Means.
2. Menguji apakah RobustScaler dengan rentang kuantil `(10,90)` mengurangi dominasi Body Temperature dibanding RobustScaler default `(25,75)`.

Eksperimen ini mempertahankan delapan fitur klinis. `Status` bukan masukan K-Means atau FCM; label hanya digunakan untuk ARI/NMI validation. Tidak ada pemetaan ID cluster ke kelas risiko.

## Baseline aktual yang menjadi pembanding

Tabel baseline random-init diambil dari artefak Checkpoint 4 yang telah tersedia, bukan dihitung ulang. Eksperimen sebelumnya menggunakan `train_fit` sebanyak 3.877 observasi dan validation 969 observasi.

| Scaler baseline | FPC train | PE train | Temuan baseline |
|---|---:|---:|---|
| MinMaxScaler | 0,333333 | 1,098612 | Pusat hampir bertumpuk; membership nyaris seragam; setidaknya satu hard cluster kosong per run. |
| StandardScaler | 0,333333 | 1,098612 | Pusat hampir bertumpuk; membership nyaris seragam; satu hard cluster kosong per run. |
| RobustScaler `(25,75)` | 0,873193 | 0,258815 | Tiga pusat terpisah dan stabil; ukuran hard cluster sekitar 3.112, 417, dan 348. |

Pada baseline, IQR suhu train-fit adalah 0,2 °F. RobustScaler default memetakan rentang suhu 95–104 °F kira-kira ke −18 sampai 27. Diagnosis terdahulu menghitung suhu sebagai sekitar 90,8% variasi jarak kuadrat antar-sampel dan 58,0% objective FCM untuk RobustScaler default. Nilai ini adalah temuan baseline terdahulu, bukan hasil eksperimen 4b.

## Desain eksperimen

### A. Sensitivitas inisialisasi

Random-init baseline menggunakan tabel/checkpoint CSV yang telah tersedia. Tidak ada FCM baseline yang dijalankan ulang. Eksperimen tambahan memakai K-Means untuk membentuk membership awal:

| Scaler | Inisialisasi | Seed |
|---|---|---|
| MinMaxScaler | K-Means (`n_clusters=3`, `n_init=10`) → membership fuzzy | 11, 21, 42, 73, 101 |
| StandardScaler | K-Means (`n_clusters=3`, `n_init=10`) → membership fuzzy | 11, 21, 42, 73, 101 |
| RobustScaler `(25,75)` | K-Means (`n_clusters=3`, `n_init=10`) → membership fuzzy | 11, 21, 42, 73, 101 |

K-Means hanya membuat initial prototypes. Jarak Euclidean dari setiap sampel ke tiga pusat K-Means dikonversi dengan formula membership FCM untuk `m=2`; hasil harus berbentuk `(3, n_train)`, non-negatif, finite, dan jumlah per sampel satu. Jarak tepat nol ditangani dengan membagi membership sama rata di antara center yang berjarak nol. Matriks diserahkan ke `skfuzzy.cmeans(init=U0)`; proses clustering tetap FCM.

### B. Sensitivitas rentang kuantil suhu

RobustScaler default `(25,75)` dari Eksperimen A dibandingkan dengan RobustScaler `(10,90)`. Keduanya memakai inisialisasi K-Means, `n_init=10`, dan seed yang sama. Seluruh fitur diikutsertakan.

Sebelum FCM dijalankan, notebook menghitung q10 dan q90 setiap fitur pada train-fit. Konfigurasi `(10,90)` hanya dijalankan apabila seluruh rentang q90−q10 positif. Bila rentang suhu nol, konfigurasi dilewati tanpa fitting FCM; rentang nol pada fitur lain juga membuat konfigurasi scaling tidak valid dan harus dilaporkan.

## Parameter dan pencegahan leakage

FCM menggunakan `c=3`, `m=2.0`, Euclidean, `error=1e-5`, `maxiter=1000`, dan seed `[11,21,42,73,101]`. `n_init=10` K-Means dan `random_state=seed` digunakan untuk membuat inisialisasi tiap run.

Scaler dan K-Means hanya di-fit pada `train_fit`. Validation ditransformasikan dengan scaler training lalu dievaluasi memakai center FCM training melalui `cmeans_predict`. `Status` hanya digunakan pada ARI/NMI validation. `test.csv` tidak dibaca. Baseline random-init diambil dari artefak Checkpoint 4 yang sudah ada.

## Metrik dan diagnostik

Setiap run melaporkan:

- Riwayat objective Jm, jumlah iterasi, status cap/konvergensi, FPC, PE, dan XB.
- Jarak antar-center, rasio jarak center minimum terhadap RMS radius data training, serta flag diagnostik near-degenerate. Rasio kontinu tetap dilaporkan; ambang flag adalah penanda numerik operasional, bukan kriteria universal.
- Jumlah anggota hard cluster, massa fuzzy `Σu`, massa berbobot `Σu^m`, dan distribusi maksimum membership per sampel.
- Kontribusi objective FCM per fitur dan proporsi varians scaled sebagai kontribusi ekspektasi jarak kuadrat antar-sampel.
- ARI untuk seluruh pasangan seed per konfigurasi.
- FPC, PE, ARI, dan NMI validation. ARI/NMI adalah evaluasi eksternal sekunder, bukan satu-satunya dasar pemilihan.

FPC dan PE mengukur fuzziness partisi, bukan kualitas keseluruhan. XB dihitung dalam geometri scaler terkait; nilai lintas scaler tidak dianggap berada pada skala yang sama. Pusat berimpit membuat XB tidak terdefinisi; pusat yang sangat dekat ditandai dengan rasio pemisahan relatif.

## Interpretasi yang akan digunakan

Hasil K-Means-init yang menghindari center collapse pada MinMax/Standard akan menjadi bukti bahwa inisialisasi memengaruhi solusi, tetapi tidak otomatis membuktikan cluster lebih bermakna. Jika center tetap berimpit, hipotesis geometri/data atau fixed point degeneratif menjadi lebih kuat, namun tidak otomatis membuktikan dataset tidak memiliki subkelompok.

Robust `(10,90)` dinilai dari perubahan rentang/kuantil/varians suhu, kontribusi suhu ke jarak, kontribusi objective, pemisahan center, stabilitas, ukuran cluster, dan membership. Penurunan kontribusi suhu saja bukan bukti hasil lebih baik; perlu melihat delapan fitur dan stabilitas keseluruhan.

Cluster hanya dapat dipertimbangkan sebagai sumber inisialisasi Mamdani bila pusat terpisah secara numerik dan relatif terhadap skala data, membership tidak seragam/degeneratif, hasil stabil antar-seed, kontribusi fitur dapat dipahami, dan pusat dalam satuan asli dapat ditafsirkan dengan batasan unit. Tidak boleh menyebut cluster sebagai Low/Mid/High Risk tanpa evaluasi dan justifikasi terpisah.

## Artefak yang akan dihasilkan saat eksekusi disetujui

Notebook `notebooks/04b_fcm_sensitivity_analysis.ipynb` memuat kode, tabel yang ditampilkan, visualisasi 300 DPI, dan interpretasi aktual setelah Run All. File tambahan ditulis dengan prefix `checkpoint_4b_` di `outputs/tables/` dan `outputs/figures/`. Notebook membaca artefak baseline, tetapi tidak mengubah atau menimpa artefak tersebut.

Penyimpanan membership dipisahkan: `checkpoint_4b_membership_distribution.csv` berisi satu ringkasan statistik maksimum-membership per run dan partisi (mean, standar deviasi, median, persentil 10 dan 90); `checkpoint_4b_membership_train.csv` dan `checkpoint_4b_membership_validation.csv` berisi membership individual per sampel, dilengkapi konfigurasi, metode inisialisasi, seed, dan `sample_order`. File individual mencakup salinan baseline yang telah ada dan run K-Means-init baru. Ringkasan cluster mass dan hard count tetap tersimpan terpisah di `checkpoint_4b_cluster_mass_and_hard_counts.csv`. Data baseline hanya dibaca dan disalin ke artefak 4b; file Checkpoint 4 tidak ditimpa.

**Belum ada hasil konfigurasi K-Means-init atau RobustScaler `(10,90)` dalam dokumen ini.** Rancangan menunggu persetujuan sebelum eksekusi.
