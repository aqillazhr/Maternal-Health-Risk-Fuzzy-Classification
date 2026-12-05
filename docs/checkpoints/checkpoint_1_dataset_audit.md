# Checkpoint 1 — Audit Dataset Mentah

**Berkas yang diperiksa:** `dataset/raw/Mathernal_Risk.csv`\
**Cakupan:** inspeksi struktur dan kualitas mentah sesuai bagian 4.2 `agent_brief.md`. Tidak ada baris/kolom yang diubah atau dihapus. Tidak dilakukan scaling, preprocessing, split, EDA, seleksi fitur, atau pemodelan. Nilai nama dan ID pasien tidak dicetak atau disimpan dalam laporan ini.

## 1. Struktur dan target

File berisi **6.103 baris × 11 kolom**. Header kolom dan tipe hasil pemeriksaan CSV:

| Kolom | Tipe teramati | Peran/temuan |
|---|---|---|
| `Patient ID` | integer-like | Kandidat identitas pasien |
| `Name` | teks | Kandidat identitas pasien |
| `Age` | integer-like | Prediktor klinis |
| `Body Temperature(F) ` | numerik | Prediktor klinis; header memiliki spasi di akhir |
| `Heart rate(bpm)` | integer-like | Prediktor klinis |
| `Systolic Blood Pressure(mm Hg)` | integer-like | Prediktor klinis |
| `Diastolic Blood Pressure(mm Hg)` | integer-like | Prediktor klinis |
| `BMI(kg/m 2)` | numerik | Prediktor klinis |
| `Blood Glucose(HbA1c)` | integer-like | Prediktor klinis; satuan belum terverifikasi |
| `Blood Glucose(Fasting hour-mg/dl)` | numerik | Prediktor klinis; definisi header dan satuan perlu dikonfirmasi |
| `Status` | teks | **Target**, konsisten dengan kategori risiko di artikel, meskipun nama kolom berbeda dari `Risk_Level` yang digunakan artikel |

Artikel data mendeskripsikan skema 11 kolom: 2 kolom identitas, 8 fitur klinis, dan satu target risiko tiga kelas. Struktur lokal cocok dalam jumlah kolom dan fungsi tersebut, tetapi beberapa nama kolom berbeda. Artikel menyebut versi awal 6.103 rekaman dan versi setelah pembersihan 6.058; jumlah lokal cocok dengan versi awal yang belum dibersihkan. [Data article](https://link.springer.com/article/10.1186/s12911-026-03343-1)

## 2. Missing value

Tidak ditemukan nilai kosong pada seluruh 11 kolom (**0 missing value per kolom**). Pemeriksaan mengenali sel kosong dan token kosong umum (`NA`, `N/A`, `NaN`, `null`, `none`).

## 3. Privasi, pengukuran berulang, dan keputusan split

`Patient ID` dan `Name` berpotensi mengidentifikasi pasien. Nilainya tidak ditampilkan. Kolom ID memiliki 6.103 nilai unik untuk 6.103 baris, sehingga **tidak ada ID yang berulang**. Kolom nama memiliki 5.794 nilai unik; 300 nilai nama muncul berulang, mencakup 609 baris. Kesamaan nama tidak cukup untuk menyimpulkan bahwa rekaman berasal dari pasien yang sama; `Name` tidak akan digunakan untuk membentuk grup.

Artikel melaporkan pembacaan sensor setiap 30 menit selama sesi pemantauan 8 jam. Bagian lain menjelaskan bahwa setiap sampel merepresentasikan satu pasien pada satu titik waktu dan dataset bersifat cross-sectional, bukan longitudinal. CSV menyediakan `Patient ID` yang unik per baris, tetapi tidak menyediakan timestamp atau session ID. Karena bukti sumber dan struktur CSV ini tidak memungkinkan pengaitan rekaman secara independen ke pasien/sesi, keputusan metodologisnya adalah menggunakan **stratified random split dengan seed 42**, sambil mencatat keterbatasan bahwa pengelompokan pasien tidak dapat diverifikasi dari CSV. `Name` tidak digunakan sebagai pengganti ID pasien. Keputusan ini bukan klaim bahwa pengukuran berulang pasti tidak ada. [Protokol dan batasan temporal dalam artikel](https://link.springer.com/article/10.1186/s12911-026-03343-1)

Sesuai brief, rencana split adalah test 20% lebih dahulu, lalu validation 20% dari sisa train (sehingga proporsi keseluruhan yang direncanakan adalah 64% train-fit, 16% validation, 20% test). Split belum dilakukan. Untuk mencegah profil fitur identik melintasi partisi, group key akan dibentuk dari **delapan fitur klinis saja**, tanpa `Patient ID`, `Name`, atau `Status`; seluruh observasi dengan profil identik harus ditempatkan pada partisi yang sama. Ini adalah pengelompokan profil fitur untuk mencegah duplikasi lintas partisi, **bukan** pengelompokan pasien.

## 4. Rentang dan nilai yang ditandai

Rentang teramati berikut bersifat agregat; tidak ada contoh baris atau identitas yang disertakan.

| Variabel | Rentang teramati | Acuan yang tersedia | Temuan |
|---|---:|---:|---|
| Age | 15–250 | Kriteria pembersihan artikel: Age > 100 tahun; artikel mengidentifikasi nilai 250 tahun sebagai anomali | **1** nilai memenuhi kriteria |
| Body Temperature(F) | 39,6–104 | Kriteria pembersihan artikel: di luar 95–105 °F; artikel melaporkan 43 nilai suhu dikeluarkan | **43** nilai memenuhi kriteria; minimum 39,6 |
| Heart rate | 45–150 | Artikel menyebut 45–150 bpm | **0** nilai di luar acuan |
| Systolic BP | 90–169 | Satuan mmHg ada pada header; batas rentang valid spesifik tidak dapat dipastikan dari metadata yang diperiksa | Tidak diberi flag rentang |
| Diastolic BP | 9–142 | Kriteria pembersihan artikel: Diastolic BP < 50 mmHg; rentang bersih artikel 57–142 mmHg | **1** nilai memenuhi kriteria; minimum 9 |
| BMI | 14,9–27,9 | Satuan kg/m² tercantum pada header; rentang pembersihan spesifik tidak terverifikasi | Tidak diberi flag rentang |
| HbA1c | 30–50 | Artikel mengidentifikasi fitur sebagai HbA1c, tetapi satuannya tidak terverifikasi | Tidak diberi flag rentang |
| Fasting glucose | 3,5–8,9 | Artikel mengidentifikasi fasting blood glucose; satuan pada header perlu dikonfirmasi | Tidak diberi flag rentang |

Pemeriksaan menggunakan kriteria pembersihan artikel secara terpisah menghasilkan **Age > 100: 1 baris; suhu di luar 95–105 °F: 43 baris; Diastolic BP < 50 mmHg: 1 baris**. Gabungan ketiganya berjumlah **45 baris unik**, tanpa overlap antar-kriteria. Jadi, 6.058 adalah jumlah yang diharapkan setelah penerapan kriteria tersebut, tetapi verifikasi cleaning tetap harus memeriksa kriteria per kategori, gabungan baris unik, dan nilai akhir—bukan hanya mencocokkan jumlah baris dengan artikel. Tidak ada baris yang dihapus dalam audit ini. Artikel juga menyebut rentang suhu bersih 95–104 °F, sementara uraian penghapusan menyebut di luar 95–105 °F; pada file lokal nilai maksimum 104 °F, sehingga batas ini tidak mengubah hitungan teramati. [Rentang dan prosedur pembersihan artikel](https://link.springer.com/article/10.1186/s12911-026-03343-1)

## 5. Duplikat dan profil berlabel berbeda

- **Duplikat persis seluruh kolom:** 0 baris terlibat.
- **Profil klinis identik dengan label berbeda:** 0 profil.
- **Profil klinis identik dengan label sama:** ditemukan satu duplikasi berlebih (dua baris memiliki profil klinis dan label yang sama). Kedua observasi dipertahankan. Saat split kelak dilakukan, group key delapan fitur klinis memastikan profil tersebut tetap pada satu partisi. Profil ini tidak ditafsirkan sebagai pasien yang sama.

Tidak ada data yang dihapus atau label yang diubah.

## 6. Distribusi target

Target yang teridentifikasi adalah `Status`, dengan tiga kelas:

| Kelas | Jumlah |
|---|---:|
| `high risk` | 2.059 |
| `mid risk` | 2.043 |
| `low risk` | 2.001 |

Jumlah kelas sama dengan total 6.103 baris. Ini mendukung asumsi tiga kelas dalam brief. Distribusi pada data lokal tidak sama persis dengan angka versi bersih dalam artikel, yang wajar untuk diperiksa karena jumlah baris lokal cocok dengan versi awal sebelum pembersihan.

## 7. Satuan dan definisi variabel: status verifikasi

| Variabel | Terverifikasi dari file/sumber | Belum terverifikasi atau perlu catatan |
|---|---|---|
| Age | Usia maternal; artikel menyatakan tahun | Tidak ada kolom usia kehamilan/gestational age yang terlihat |
| Body Temperature | Header menyatakan °F; artikel juga menyebut °F | Rentang minimum lokal 39,6 bertentangan dengan rentang bersih artikel 95–104 °F; tidak dikonversi atau diubah |
| Heart rate | bpm pada header dan artikel | Protokol posisi/kondisi pengukuran per baris tidak terinci di metadata yang diperiksa |
| Systolic/Diastolic BP | mm Hg pada header; artikel membahas tekanan darah dalam konteks mmHg | Detail waktu/posisi pengukuran tidak terverifikasi |
| BMI | Header menyatakan kg/m² dan artikel mengidentifikasi BMI | Waktu pengukuran selama kehamilan tidak diketahui; jangan mengasumsikan ambang BMI dewasa sebagai ambang kehamilan |
| HbA1c | Artikel mengidentifikasi fitur sebagai HbA1c; kolom lokal bernama `Blood Glucose(HbA1c)` | Publikasi/metadata yang tersedia tidak menetapkan satuan secara konsisten untuk kolom lokal; nilai asli dipertahankan tanpa konversi |
| Fasting glucose | Artikel mengidentifikasi fasting blood glucose; header lokal menyertakan teks `Fasting hour-mg/dl` | Ada inkonsistensi/ketidakjelasan antara header dan dokumentasi satuan. Nilai asli dipertahankan; tidak dilakukan konversi atau penerapan ambang klinis sebelum satuan dipastikan |
| Status | Artikel menjelaskan target tiga tingkat risiko yang divalidasi ahli: high, mid, low | Aturan/parameter yang dipakai ahli untuk memberi label tiap baris tidak cukup jelas untuk menyatakan bahwa target adalah luaran klinis aktual |

Mendeley Data mengidentifikasi dataset dengan DOI `10.17632/ckhgtgdg4f.1`, versi 1, dan lisensi CC BY 4.0, tetapi halaman metadata ringkas tidak memberikan kamus variabel rinci. Artikel menyebut definisi fitur serta beberapa satuan/rentang, namun tidak menyelesaikan ambiguitas unit glukosa pada file lokal. [Metadata Mendeley Data](https://data.mendeley.com/datasets/ckhgtgdg4f/1) · [Artikel data](https://link.springer.com/article/10.1186/s12911-026-03343-1)

## 8. Keputusan metodologis setelah peninjauan

**Kualitas dataset:** struktur dan distribusi target konsisten dengan dataset risiko maternal tiga kelas yang dirujuk. Tidak ada missing value, duplikat persis, atau konflik label pada profil klinis identik. Namun, kolom identitas pasien ada di file; rentang usia, suhu, dan diastolik mengandung 45 nilai yang ditandai; serta dua kolom glukosa memerlukan klarifikasi satuan/definisi.

**Pengukuran berulang dan split:** keputusan yang ditetapkan adalah stratified random split dengan seed 42 berdasarkan pertimbangan gabungan bahwa sumber menyebut sampling berkala sekaligus menyebut sampel cross-sectional pada satu titik waktu, sementara CSV tidak memiliki timestamp/session ID dan `Patient ID` unik per baris. Keterbatasan pengelompokan pasien akan dicatat; `Name` tidak dipakai sebagai pengganti ID. Split belum dijalankan.

**Keputusan yang ditetapkan untuk tahap cleaning berikutnya (belum dilaksanakan):**

1. Terapkan kriteria artikel secara eksplisit: Age > 100 tahun, Body Temperature < 95 °F atau > 105 °F, dan Diastolic BP < 50 mmHg. Hitung jumlah setiap kategori dan jumlah gabungan baris unik secara terpisah; expected count 1, 43, 1, dan 45 unik. Target 6.058 baris hanya pemeriksaan tambahan, bukan satu-satunya kriteria keberhasilan.
2. Pertahankan seluruh observasi dengan profil fitur identik dan gunakan group key delapan fitur klinis tanpa identitas/target agar profil identik masuk ke partisi yang sama. Ini tidak menyatakan bahwa observasi tersebut berasal dari pasien yang sama.
3. Pertahankan CSV mentah tanpa perubahan. Dataset hasil cleaning yang akan dipakai pemodelan tidak akan memuat `Patient ID` dan `Name`.
4. Pertahankan angka asli dua kolom glukosa. Jangan konversi atau menerapkan ambang klinis sampai satuan dapat dipastikan; catat inkonsistensi/ketidaklengkapan satuan pada publikasi.

Keterbatasan sumber yang tetap berlaku: artikel dan CSV tidak menyediakan hubungan pasien-sesi yang dapat diverifikasi secara independen; metadata tidak menyelesaikan satuan glukosa; artikel melaporkan label risiko yang divalidasi ahli, bukan luaran klinis aktual; dan jumlah baris bersih yang sama tidak membuktikan identitas baris yang dihapus. Audit ini hanya mencatat keputusan; **cleaning dan splitting belum dilakukan**.
