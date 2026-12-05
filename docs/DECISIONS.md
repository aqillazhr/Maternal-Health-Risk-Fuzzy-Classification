# Log Keputusan Desain

Dokumen ini mencatat keputusan metodologis yang disepakati untuk proyek, alasan pemilihannya, batasan sumber, dan status implementasi. Keputusan yang dicatat sebagai rencana belum berarti tahap cleaning atau split telah dijalankan.

## 2026-12-04 — Audit dataset mentah dan keputusan sebelum cleaning

**Fase:** 1 — Audit kualitas data (checkpoint 1)\
**Sumber yang ditinjau:** `dataset/raw/Mathernal_Risk.csv`, `agent_brief.md`, metadata Mendeley Data, dan artikel Hossain et al. (2026).\
**Status:** keputusan metodologis ditetapkan; cleaning dan splitting belum dilakukan.

| Aspek | Keputusan | Alasan metodologis | Keterbatasan/catatan |
|---|---|---|---|
| Kriteria pembersihan nilai ekstrem | Tandai untuk dikeluarkan hanya baris yang memenuhi salah satu kriteria artikel: Age > 100 tahun; Body Temperature < 95 °F atau > 105 °F; Diastolic BP < 50 mmHg. Verifikasi jumlah per kategori dan gabungan baris unik. | Mengikuti prosedur pembersihan yang dilaporkan artikel; jumlah gabungan yang diharapkan 45 unik. Verifikasi per-kriteria menghindari menjadikan ukuran akhir 6.058 sebagai bukti tunggal dan mengungkap overlap bila ada. | Artikel melaporkan 6.103 sampel awal dan 6.058 setelah pembersihan. Kecocokan jumlah tidak membuktikan baris yang sama telah terpilih. Artikel juga menyebut rentang suhu bersih 95–104 °F sementara kriteria penghapusan ditulis di luar 95–105 °F; nilai maksimum lokal 104 °F. Cleaning belum dijalankan. |
| File sumber | Pertahankan CSV mentah tanpa perubahan. Buat data hasil cleaning terpisah hanya pada tahap cleaning yang diminta. | Menjaga sumber asli agar audit dapat diulang dan perubahan dapat ditelusuri. | Dataset hasil cleaning belum dibuat. |
| Pengukuran berulang dan split | Gunakan stratified random split dengan seed 42; dokumentasikan bahwa pengelompokan pasien tidak dapat diverifikasi secara independen dari CSV. Jangan menggunakan `Name` untuk membentuk grup pasien. | Artikel menyebut pembacaan sensor setiap 30 menit dalam sesi 8 jam, tetapi juga menjelaskan sampel sebagai satu pasien pada satu titik waktu dan dataset sebagai cross-sectional, bukan longitudinal. CSV tidak memiliki timestamp/session ID dan `Patient ID` unik per baris. Dengan informasi yang tersedia, split berbasis grup pasien tidak dapat dibentuk secara andal. | Tidak dapat membuktikan dari CSV bahwa pengukuran berulang tidak terjadi. Hasil split per baris memiliki potensi kontaminasi antarpartisi jika pasien yang sama muncul lebih dari sekali. Ini adalah keterbatasan data, bukan bukti independensi pasien. Split belum dilakukan. |
| Proporsi split | Ikuti brief: sisihkan test 20% lebih dahulu, stratified menurut target dengan seed 42; dari sisa train, sisihkan validation 20% (rencana keseluruhan: train-fit 64%, validation 16%, test 20%). | Menetapkan test holdout sebelum pemodelan dan menyisihkan validation hanya dari train mendukung pemilihan model tanpa menggunakan test. | Karena profil fitur identik harus tetap satu partisi, hasil aktual mungkin sedikit berbeda dari proporsi nominal. Prosedur tetap harus melaporkan ukuran partisi serta distribusi kelas. |
| Profil fitur identik | Pertahankan semua observasi. Bentuk group key dari delapan fitur klinis saja; jangan sertakan `Patient ID`, `Name`, maupun `Status`. Seluruh baris dengan group key identik harus berada di partisi yang sama. | Mencegah profil klinis identik tersebar lintas train/validation/test dan mengurangi kebocoran evaluasi akibat duplikasi fitur. Status target dikeluarkan agar definisi grup tidak bergantung pada label. | Pengelompokan ini hanya untuk profil identik dan **bukan** pengelompokan pasien. Audit menemukan satu duplikasi berlebih untuk profil klinis dengan label sama dan tidak menemukan profil identik dengan label berbeda. Tidak ada observasi yang dibuang atas dasar ini. |
| Kolom identitas | `Patient ID` dan `Name` bukan fitur model; hapus keduanya dari dataset hasil cleaning sebelum pemodelan. Pertahankan CSV mentah. | Mengurangi paparan identitas dan mencegah model mempelajari pengenal non-klinis. | Kolom ID unik per baris tidak membantu mengidentifikasi kelompok pasien. Nama berulang bukan pengganti kunci pasien yang dapat dipercaya. Nilai identitas tidak boleh masuk ke log, grafik, tabel, atau artefak yang dibagikan. |
| Satuan glukosa | Pertahankan nilai numerik sebagaimana tersimpan. Jangan melakukan konversi dan jangan menerapkan ambang klinis sampai satuan dipastikan. Catat inkonsistensi/ketidaklengkapan satuan HbA1c dan fasting glucose pada publikasi dan header. | Mencegah konversi salah dan penerapan ambang yang tidak sesuai konteks pemeriksaan. | Header fasting glucose menyebut mg/dL, tetapi dokumentasi satuan tidak konsisten/kurang jelas dan nilai lokal tidak mendukung interpretasi langsung sebagai mg/dL. Satuan HbA1c juga tidak dapat dipastikan dari metadata yang diperiksa. |

### Batasan sumber yang harus tetap terlihat

- Mendeley Data mengidentifikasi dataset dan lisensinya, tetapi metadata ringkas tidak berfungsi sebagai kamus data lengkap.
- Artikel Hossain et al. melaporkan protokol sensor berkala sekaligus menggambarkan data sebagai cross-sectional; CSV lokal tidak menyediakan timestamp atau session ID untuk merekonsiliasi setiap rekaman.
- Perbedaan antara 6.103 baris mentah dan 6.058 baris bersih hanya digunakan sebagai pemeriksaan tambahan. Validasi cleaning harus berdasarkan kriteria dan jumlah baris unik yang ditandai.
- Target risiko merupakan klasifikasi yang divalidasi ahli menurut artikel, bukan bukti bahwa dataset berisi luaran klinis aktual.

**Rujukan:** [Mendeley Data, DOI 10.17632/ckhgtgdg4f.1](https://data.mendeley.com/datasets/ckhgtgdg4f/1); [Hossain et al. (2026), BMC Medical Informatics and Decision Making](https://link.springer.com/article/10.1186/s12911-026-03343-1).

## 2026-12-04 — Cleaning dan verifikasi dataset

**Fase:** 1 — Implementasi cleaning setelah persetujuan checkpoint 1\
**Status:** selesai.

- Implementasi berulang tersedia di `src/preprocessing.py`.
- CSV mentah `dataset/raw/Mathernal_Risk.csv` dipertahankan tanpa ditimpa. Hasil disimpan terpisah di `dataset/processed/maternal_risk_clean.csv`.
- Kriteria yang dijalankan: Age > 100 tahun, Body Temperature < 95 °F atau > 105 °F, dan Diastolic BP < 50 mmHg.
- Verifikasi aktual: masing-masing kriteria menandai 1, 43, dan 1 baris; irisan pasangan kriteria semuanya nol; gabungan penghapusan adalah 45 baris unik.
- Ukuran hasil 6.058 × 9; distribusi target aktual High Risk 2.016, Mid Risk 2.043, dan Low Risk 1.999. Hasil cocok dengan target verifikasi.
- `Patient ID` dan `Name` dihilangkan dari output pemodelan. Delapan fitur klinis dan label `Status` dipertahankan; nilai fitur dan label tidak dikonversi atau diubah.
- Satu grup profil fitur identik (dua observasi) tetap seluruhnya dipertahankan; belum dilakukan split.
- Laporan agregat verifikasi disimpan di `docs/checkpoints/checkpoint_1_cleaning_verification.md`. Tidak ada nilai identitas pasien yang dicetak atau disimpan dalam laporan.

**Batasan yang tetap berlaku:** satuan/definisi dua fitur glukosa belum terverifikasi; label risiko merupakan klasifikasi ahli, bukan luaran klinis aktual; dan hubungan pengukuran pasien/sesi tidak dapat diverifikasi secara independen dari CSV.

## 2026-12-04 — Data splitting

**Fase:** 1 — Pembentukan train-fit, validation, dan test setelah persetujuan checkpoint cleaning\
**Status:** selesai.

- Implementasi reproducible tersedia di `src/splitting.py`; random state default `42` dan dapat diberikan sebagai parameter `--seed`.
- Group key sementara memakai nilai CSV persis dari delapan fitur klinis; `Status`, `Patient ID`, dan `Name` tidak dimasukkan. Sebelum split, semua profil diverifikasi hanya memiliki satu label target. Group key tidak ditulis ke keluaran.
- Pembagian berurutan: test 20% terlebih dahulu, lalu validation 20% dari sisa train. Seleksi grup distratifikasi menurut kelas target. Semua baris suatu profil tetap utuh pada satu partisi.
- Hasil aktual: train_fit 3.877 baris (64,00%), val 969 baris (16,00%), test 1.212 baris (20,01%). Selisih test dari 20% nominal timbul dari pembulatan jumlah baris, tanpa memecah profil identik.
- Distribusi kelas dan seluruh pemeriksaan integritas/privasi direkam di `docs/checkpoints/checkpoint_1_split_verification.md`.
- Berkas hasil berada di `dataset/processed/splits/`, yang dikecualikan dari commit melalui `.gitignore`.

**Batasan:** pengelompokan profil identik bukan pengelompokan pasien. Artikel menyebut pembacaan sensor berkala sekaligus menyebut dataset cross-sectional; CSV tidak menyediakan timestamp/session ID dan `Patient ID` unik per baris. Karena itu, stratifikasi per baris-grup profil dipilih sesuai keputusan pengguna, tetapi kemungkinan pengukuran berulang dari pasien yang sama tidak dapat disingkirkan secara independen.
