# BRIEF AGENT: Sistem Pendukung Keputusan Tingkat Risiko Kehamilan
# (Fuzzy Mamdani + Fuzzy C-Means + Particle Swarm Optimization)

Proyek Besar Individu, mata kuliah Komputasi Lunak, Informatika Universitas Diponegoro.

## 0. Cara memakai brief ini
1. Baca `Proyek Besar Individu.md` sampai habis. Itu ketentuan resmi dari dosen dan acuan tertinggi.
2. Baca brief ini sampai habis sebelum menulis kode.
3. Buat `docs/REQUIREMENTS_CHECKLIST.md`: tabel yang memetakan SETIAP ketentuan di file tugas dan di bagian 2 ke artefak nyata (file kode, gambar, tabel). Perbarui di setiap fase.
4. Kerjakan per fase (bagian 12). Berhenti di setiap checkpoint dan tunggu persetujuan pengguna.
5. Semua angka yang dilaporkan harus berasal dari eksekusi kode dan tersimpan di `outputs/`. Jangan mengarang hasil, angka, atau referensi.
6. Jika brief ini bertentangan dengan file tugas, ikuti file tugas dan laporkan pertentangannya. Jika dua bagian brief ini tampak bertentangan, berhenti dan tanyakan.
7. Peran agent: membangun kode, artefak hasil, dan bahan dokumentasi. Pengguna menulis laporan akhirnya sendiri.

### 0.1 Protokol pengerjaan bertahap (WAJIB DIIKUTI)

AGENT_BRIEF.md merupakan spesifikasi keseluruhan proyek, bukan instruksi untuk mengeksekusi seluruh fase sekaligus.

1. Agent hanya boleh mengerjakan satu tahap yang secara eksplisit diminta pengguna pada setiap instruksi.
2. Agent dilarang melanjutkan ke tahap berikutnya secara otomatis, meskipun tahap tersebut tidak memiliki checkpoint pada bagian 12.
3. Sebelum mengerjakan tahap, jelaskan secara singkat ruang lingkup dan artefak yang akan dibuat atau diubah.
4. Setelah menyelesaikan tahap, laporkan:
   - Pekerjaan yang telah dilakukan.
   - File yang dibuat atau diubah.
   - Hasil pengujian atau eksekusi.
   - Temuan, asumsi, dan kendala.
   - Keputusan yang membutuhkan persetujuan pengguna.
   - Rekomendasi tahap berikutnya.
5. Berhenti setelah laporan tahap selesai. Tunggu instruksi eksplisit pengguna sebelum melanjutkan.
6. Jangan menjalankan pipeline lengkap, membuat seluruh notebook sekaligus, atau mengimplementasikan metode yang belum diminta.
7. Jika ditemukan masalah yang memengaruhi tahap berikutnya, laporkan terlebih dahulu. Jangan mengambil keputusan penting secara sepihak.
8. Setiap tahap harus tetap mematuhi seluruh batasan metodologi, privasi, pencegahan data leakage, dan ketentuan tugas dalam brief ini.

## 1. Topik dan model (TIDAK BOLEH diganti tanpa persetujuan pengguna)
- Studi kasus: penentuan tingkat risiko kehamilan (rendah, sedang, tinggi) dari data tanda vital.
- Model utama: **Fuzzy Mamdani** (bukan Sugeno/ANFIS).
- Clustering fuzzy: **Fuzzy C-Means (FCM)**.
- Estimasi parameter: **Particle Swarm Optimization (PSO)**, ditambah penurunan parameter awal berbasis data dari FCM.
- Keluaran sistem: skor risiko 0 sampai 100 (representasi ordinal, BUKAN probabilitas dan BUKAN diagnosis medis), dipetakan ke tiga kelas.

## 2. Ketentuan tugas yang tidak boleh terlewat
Ringkasan dari file tugas (file aslinya tetap acuan):
- Individu, kasus nyata, minimal 3 referensi ilmiah (jurnal, buku, atau prosiding) yang menjadi dasar pemilihan model fuzzy, metode clustering, teknik estimasi parameter, dan studi kasus. Sitasi konsisten.
- **Konsep dasar:** himpunan fuzzy, variabel linguistik, fungsi keanggotaan, operator, inferensi, defuzzifikasi, dan alasan memilih Mamdani.
- **Clustering:** konsep, hard vs fuzzy clustering, keunggulan; formulasi (fungsi objektif, derajat keanggotaan, pusat cluster, kriteria konvergensi); hasil (jumlah cluster, pusat, nilai membership, visualisasi).
- **Estimasi parameter (wajib):** dasar teori, tahapan, parameter hasil estimasi, pengaruh estimasi terhadap kinerja model.
- **Perancangan sistem:** input, output, rule base.
- **Simulasi:** dataset (dengan sumber), parameter model, hasil clustering, hasil estimasi, hasil inferensi, hasil akhir sistem.
- **Analisis:** interpretasi clustering, interpretasi parameter, analisis inferensi, kelebihan, kelemahan, potensi pengembangan.
- **Implementasi Python minimal:** pengolahan data, clustering fuzzy, estimasi parameter, inferensi fuzzy, visualisasi hasil.
- **Bonus GUI** (Streamlit): minimal menerima input pengguna, menampilkan hasil clustering, menampilkan fungsi keanggotaan, menampilkan hasil inferensi, menampilkan keputusan akhir.
- **Luaran:** laporan PDF (oleh pengguna), kode (.py/.ipynb), link Colab/GitHub, dokumentasi GUI (screenshot/video), dataset jika boleh dibagikan (pengguna yang memutuskan).
- Bobot penilaian: relevansi studi kasus 10%, literatur 15%, pemodelan fuzzy 20%, clustering 15%, estimasi parameter 15%, analisis 15%, implementasi 5%, kerapian 5%. Pemodelan fuzzy, clustering, dan estimasi parameter harus yang paling matang dan dapat dijelaskan secara matematis.

## 3. Dataset
- **Maternal health risk data**, Mendeley Data, doi:10.17632/ckhgtgdg4f.1 (https://data.mendeley.com/datasets/ckhgtgdg4f/1), lisensi CC BY 4.0.
- Data article: Hossain, Nayan & Kashem (2026), BMC Med Inform Decis Mak, doi:10.1186/s12911-026-03343-1. Dokumentasi yang dilaporkan: sekitar 6.103 rekaman dari sensor IoT di 9 institusi kesehatan di Bangladesh (Feb 2021 sampai Jan 2023); atribut usia, suhu tubuh, detak jantung, tekanan darah sistolik dan diastolik, BMI, glukosa darah; target risiko rendah/sedang/tinggi (sekitar seimbang). Data article menyebut pembersihan 6.103 menjadi 6.058 baris, jadi file yang tersedia bisa berupa versi mentah atau bersih.
- Agent tidak mengunduh data. Pengguna menaruh file di `dataset/raw/`.
- File juga berisi kolom identitas (mis. nama dan ID pasien; periksa nama sebenarnya, jangan berasumsi). Kolom target bernama sesuai file (mis. Risk_Level; periksa).
- JANGAN berasumsi nama kolom, satuan (mis. suhu °F atau °C), jenis glukosa (puasa atau acak) dan satuannya (mmol/L atau mg/dL), kapan BMI diukur, atau jumlah kelas. Verifikasi dari file, metadata Mendeley, dan data article, lalu laporkan. Jika tidak dapat diverifikasi, tanyakan pengguna.
- Jika target ternyata bukan 3 kelas, berhenti dan laporkan sebelum melanjutkan.

## 4. Aturan data: privasi, kualitas, kebocoran data
### 4.1 Privasi
- Jangan menyimpan, mencetak, atau menampilkan identitas pasien di artefak, notebook, log, gambar, atau GUI.
- Jangan unggah data mentah atau data olahan yang bersifat per-baris ke repository publik. Saat `.gitignore` dibuat, wajib memuat `dataset/raw/` dan `dataset/processed/`. Dataset dirujuk lewat DOI.
- Jika perlu menyimpan split agar reproducible, simpan indeks baris atau ID grup anonim (mis. hash bergaram yang tidak disimpan), bukan identitas asli.

### 4.2 Kualitas data (urutan wajib)
1. Inspeksi file: nama kolom, tipe, satuan, jumlah baris, missing value.
2. Periksa pengukuran berulang dari pasien yang sama SEBELUM kolom identitas dibuang. Informasi ini hanya dipakai sementara untuk split berbasis grup.
3. Periksa nilai di luar rentang wajar. Hanya TANDAI dan laporkan (jumlah, rentang, contoh tanpa identitas). Jangan berasumsi nilai ekstrem tertentu pasti salah sebelum memeriksa file dan dokumentasi klinis.
4. Periksa duplikat persis (semua fitur dan label sama) dan profil fitur identik dengan label berbeda. Laporkan jumlah dan contoh tanpa identitas. JANGAN menghapus atau mengubah label yang bertentangan secara otomatis.
5. Penghapusan apa pun (duplikat persis, nilai di luar rentang) dilakukan hanya setelah persetujuan pengguna pada checkpoint 1.
6. Split (4.3), lalu kolom identitas dibuang dari semua artefak.

### 4.3 Split dan pencegahan kebocoran
- Test set 20% disisihkan lebih dulu: stratified menurut kelas, `random_state=42`. Jika ada pengukuran berulang, gunakan split berbasis grup (mis. StratifiedGroupKFold atau GroupShuffleSplit) agar pasien yang sama tidak berada di train dan test.
- Dari train, sisihkan validation set internal 20% (stratified, berbasis grup bila perlu) menjadi `train_fit` dan `val`. `val` dipakai untuk memilih iterasi, seed, dan hiperparameter PSO. Test set hanya dipakai untuk evaluasi akhir, satu kali.
- Seluruh proses fitting model hanya menggunakan train_fit. Ini mencakup scaler, seleksi variabel, FCM multivariat, FCM 1D, dan PSO.
- Validation (val) digunakan untuk mengevaluasi model serta memilih konfigurasi, iterasi, seed, dan hiperparameter terbaik.
- Test hanya digunakan pada tahap evaluasi akhir setelah seluruh keputusan desain dan konfigurasi model dikunci.
- Data val dan test hanya ditransformasikan menggunakan scaler yang telah di-fit pada train_fit. Jangan melakukan fitting ulang scaler pada val atau test.
- Fitur FCM hanya prediktor klinis numerik. JANGAN memasukkan kolom target, nama, ID, atau kolom identitas lain.

## 5. Pipeline teknis
### 5.1 Preprocessing (`src/preprocessing.py`)
Ikuti urutan 4.2 dan 4.3. Standarisasi (z-score) hanya dipakai untuk FCM dan visualisasi. Scaler di-fit menggunakan train_fit, kemudian digunakan untuk mentransformasikan train_fit, val, dan test tanpa fitting ulang. Mamdani bekerja dalam satuan asli supaya aturan dan fungsi keanggotaan dapat dibaca secara klinis. Simpan data bersih ke `dataset/processed/` (tidak di-commit).

### 5.2 EDA dan seleksi variabel (`src/eda.py`)
- Distribusi kelas, statistik deskriptif, histogram dan boxplot per kelas, heatmap korelasi, semuanya dari train_fit.
- Pilih **4 sampai 5 variabel masukan Mamdani** (agar rule base tetap bisa dijelaskan). Dasar: relevansi klinis DAN dukungan data (mis. ANOVA, mutual information, importance Random Forest) yang dihitung HANYA dari train_fit. Usulkan ke pengguna pada checkpoint 1; jangan finalisasi sendiri.
- FCM multivariat memakai semua prediktor numerik klinis.

### 5.3 Fuzzy C-Means (`src/fcm.py`, `src/validity.py`)
- Implementasi sendiri dengan numpy (transparan), lalu validasi silang dengan `scikit-fuzzy` (`skfuzzy.cmeans`) pada data yang sama (toleransi ditentukan dan dilaporkan).
- FCM multivariat dan FCM 1D hanya di-fit menggunakan train_fit. Data val dan test tidak digunakan untuk menghitung ulang pusat cluster maupun parameter fungsi keanggotaan. Jika diperlukan derajat keanggotaan untuk val dan test, hitung menggunakan pusat cluster yang telah diperoleh dari train_fit.
- Parameter awal (ubah via config): m=2, toleransi 1e-5, maxiter 150, beberapa inisialisasi acak (mis. 10) dengan memilih nilai objektif terkecil. Urutkan pusat cluster supaya hasil stabil.
- Docstring dan `METHODOLOGY_NOTES.md` memuat rumus:
  - fungsi objektif J_m = Σ_i Σ_k (u_ik)^m ||x_k − v_i||²
  - update keanggotaan u_ik = 1 / Σ_j (||x_k − v_i|| / ||x_k − v_j||)^(2/(m−1))
  - update pusat v_i = Σ_k (u_ik)^m x_k / Σ_k (u_ik)^m
  - konvergensi ||U(t+1) − U(t)|| < ε
- Simpan nilai objektif per iterasi.
- Pemilihan jumlah cluster c = 2 sampai 8 dengan Partition Coefficient, Partition Entropy, dan Xie-Beni Index. Plot ketiganya. Jika indeks tidak sepakat, laporkan semuanya dan jangan memilih diam-diam (c=2 sering dipilih secara struktural oleh PC dan XB; catat).
- Dua penggunaan:
  a. **FCM multivariat** (c terpilih): pusat cluster dalam satuan asli, matriks keanggotaan (contoh baris dan ringkasan), crosstab cluster vs kelas risiko (hanya untuk interpretasi, label tidak dipakai untuk fitting), visualisasi PCA 2D berwarna menurut cluster.
  b. **FCM 1D per variabel masukan dengan c=3** (Rendah, Sedang, Tinggi): pusat v_i diurutkan menaik; lebar σ_i = sqrt( Σ_k u_ik^m (x_k − v_i)² / Σ_k u_ik^m ). Hasilnya parameter awal Gaussian untuk skenario S2. Periksa degenerasi (pusat terlalu berdekatan atau σ terlalu kecil); beri batas minimum σ dan pemisahan pusat, lalu laporkan jika batas aktif.

### 5.4 Mamdani (`src/mamdani.py`)
- Implementasi sendiri, divektorisasi (cepat untuk PSO). `scikit-fuzzy` hanya untuk verifikasi silang (acak minimal 100 sampel, selisih skor di bawah toleransi) dan visualisasi.
- Masukan: fungsi keanggotaan Gaussian (pusat, σ), 3 himpunan (Rendah, Sedang, Tinggi) per variabel, dan bentuk yang sama di S1, S2, S3 supaya efek FCM dan PSO dapat dipisahkan.
- Keluaran: universe 0 sampai 100 (default 201 titik, 501 untuk verifikasi akhir), 3 himpunan tetap: Rendah trapesium (0,0,20,50), Sedang segitiga (20,50,80), Tinggi trapesium (50,80,100,100). Nilai 20/50/80 adalah representasi ordinal kategori, bukan probabilitas klinis.
- Operator: AND = min, OR = max, implikasi = min, agregasi = max, defuzzifikasi = centroid. Optimasi yang setara secara eksak: untuk tiap himpunan konsekuen k, ambil kekuatan maksimum S_k dari semua aturan berkonsekuen k, lalu μ(y) = max_k min(S_k, μ_k(y)).
- Pemetaan skor ke kelas dengan dua ambang, default 35 dan 65 (titik tengah target ordinal), dapat dikonfigurasi.
- Fungsi `explain(x)` mengembalikan: derajat keanggotaan tiap masukan, aturan aktif dan kekuatannya, kurva agregasi, skor centroid, kelas. Dipakai GUI dan contoh perhitungan laporan.
- Pastikan tidak ada keluaran kosong untuk masukan valid (lihat aturan cadangan di 5.5).

### 5.5 Rule Base (`configs/rules.yaml`)
- Gunakan **6–9 aturan awal** agar sistem tetap sederhana dan mudah diinterpretasikan. Jumlah final dapat disesuaikan berdasarkan hasil EDA dan evaluasi cakupan aturan.
- Gunakan 3 himpunan fuzzy untuk setiap input (Rendah, Sedang, Tinggi) dan 3 himpunan output (Low, Mid, High Risk).
- Aturan disusun berdasarkan literatur klinis yang relevan dan penalaran domain yang dapat dipertanggungjawabkan.
- Pastikan ketiga kategori output terwakili dalam rule base.
- Setiap aturan memiliki ID, antecedent, konsekuen, alasan pemilihan, dan referensi atau keterangan asumsi desain.
- Rule base harus identik pada skenario S1, S2, dan S3. Perbedaan ketiga skenario hanya terletak pada parameter fungsi keanggotaan.
- Periksa cakupan aturan pada data training dan validation, potensi konflik antaraturan, serta aturan yang redundan.
- Jika 6–9 aturan belum mampu merepresentasikan variasi kondisi data secara memadai, usulkan penambahan aturan beserta alasannya dan minta persetujuan pengguna sebelum mengubah rule base.
- Hindari membuat seluruh kombinasi Cartesian product secara otomatis.
- Jangan mengarang aturan klinis atau menganggap semua indikator memiliki hubungan monoton terhadap tingkat risiko.
- Jika tidak ada aturan yang aktif untuk suatu input, sistem harus menandainya sebagai UNCOVERED dan tidak memaksakan kategori risiko.
- Agent harus melaporkan contoh kondisi yang tidak tercakup beserta penyebabnya, kemudian mengusulkan penambahan aturan jika diperlukan.
- Penambahan aturan harus mendapat persetujuan pengguna.
- Rule base final harus diuji agar seluruh data valid pada train_fit dan validation memperoleh hasil inferensi yang terdefinisi.
- Input di luar rentang data yang digunakan dalam perancangan harus ditandai sebagai out-of-domain, bukan dipaksakan menghasilkan keputusan.

### 5.6 Estimasi parameter PSO (`src/pso.py`)
- Implementasi sendiri dengan numpy (`pyswarms` hanya pembanding opsional).
- Partikel = vektor pusat dan σ seluruh himpunan masukan (sekitar 24 sampai 30 dimensi untuk 4–5 variabel). Ambang kelas dan bobot aturan TIDAK dioptimasi di S3 utama (boleh sebagai ablasi terpisah "S3+" setelah persetujuan).
- Batas: pusat di rentang variabel pada train; σ antara 5% sampai 50% rentang; urutan pusat Rendah < Sedang < Tinggi dengan jarak minimum (perbaiki lewat sorting/repair).
- Inisialisasi: sebagian swarm di sekitar solusi S2 (ditambah derau), sisanya acak.
- Fungsi tujuan, dihitung pada `train_fit`: J = α · (MSE skor terhadap target ordinal 20/50/80 dibagi 100²) + (1 − α) · (1 − macro-F1), default α = 0,5 (config). Komponen dinormalisasi supaya skalanya sebanding (keduanya berskala 0–1).
- `val` dihitung tiap iterasi (hanya untuk pemantauan dan pemilihan iterasi, seed, hiperparameter). Parameter S3 yang dilaporkan = konfigurasi terbaik menurut `val`, tanpa menyetel berdasarkan test set. Opsi tambahan: K-fold bersarang jika waktu hitung memungkinkan dan pengguna setuju.
- Hiperparameter awal: swarm 30 sampai 50, iterasi 100 sampai 200, w=0,7298, c1=c2=1,49618 (constriction). Ulangi minimal 5 seed; laporkan mean ± std. Simpan kurva konvergensi (objektif train_fit dan val per iterasi).
- Jalankan PSO dengan minimal 5 seed berbeda.
- Untuk setiap seed, pilih parameter dari iterasi dengan hasil validation terbaik.
- Setelah parameter terbaik untuk setiap seed ditentukan berdasarkan validation, simpan dan kunci konfigurasi tersebut sebelum evaluasi menggunakan test set.
- Jangan menggunakan hasil test untuk memilih seed, iterasi, parameter, maupun hiperparameter.
- Simpan parameter sebelum dan sesudah estimasi (JSON/CSV).
- Laporkan hasil apa adanya, termasuk jika PSO tidak meningkatkan kinerja.

### 5.7 Skenario dan evaluasi (`src/experiments.py`)
- **S1:** Mamdani, fungsi keanggotaan manual dari jangkar klinis/penalaran domain (pusat dan σ didokumentasikan alasannya; pilihan σ diusulkan agent dan disetujui pengguna di checkpoint 3).
- **S2:** Mamdani, parameter fungsi keanggotaan dari FCM 1D.
- **S3:** Mamdani, parameter dari FCM lalu disetel PSO.
- **Baseline:** Logistic Regression dan Decision Tree (Random Forest sebagai referensi) dengan masukan yang sama dengan Mamdani, dan versi semua fitur sebagai pembanding. Protokol sama (fit di `train_fit`, tuning di `val`) supaya adil; boleh ditambah CV pada seluruh train.
- Metrik: accuracy, macro-F1, precision dan recall per kelas, confusion matrix, MAE ordinal (jarak kelas), opsional quadratic weighted kappa. Laporkan di `train_fit`, `val`, dan test (test dilaporkan satu kali di akhir). Tambah bootstrap 95% CI untuk metrik test.
- Estimasi batas atas yang masuk akal: kinerja maksimum yang mungkin akibat profil identik berlabel berbeda (dari 4.2 butir 4), dilaporkan sebagai konteks.
- **Analisis sensitivitas (soal meminta pengaruh parameter terhadap kinerja):** variasikan σ (faktor skala) dan pergeseran pusat di sekitar S2 dan S3, plot metrik terhadap perubahan.
- Pada tahap evaluasi akhir, evaluasi setiap model S3 yang telah dipilih berdasarkan validation menggunakan test set. Laporkan mean dan standard deviation dari metrik test berdasarkan minimal 5 seed PSO.
- Evaluasi test dilakukan setelah seluruh konfigurasi model dikunci. Hasil test hanya digunakan untuk pelaporan kinerja akhir dan tidak boleh digunakan untuk mengubah model atau memilih seed.
- Variasi hasil antar-seed digunakan untuk menganalisis kestabilan optimasi PSO, bukan untuk memilih konfigurasi berdasarkan kinerja test.

## 6. Validasi asumsi klinis
- Verifikasi satuan semua variabel dan jenis pemeriksaan glukosa dari metadata dan data article. Jangan menerapkan ambang WHO atau ACOG jika konteks pengukurannya tidak sesuai.
- ACOG Practice Bulletin 222 (hipertensi kehamilan ≥140/90 mmHg, berat ≥160/110) hanya sebagai panduan. Definisinya mengacu pada usia kehamilan di atas 20 minggu, sedangkan dataset tampaknya tidak memuat usia kehamilan; catat sebagai keterbatasan.
- Ambang glukosa WHO 2013 (puasa 5,1 sampai 6,9 mmol/L) hanya jika kolom glukosa terbukti puasa dan satuannya sesuai.
- Titik BMI Asia (WHO 2004) berlaku untuk dewasa tidak hamil; JANGAN dipakai sebagai dasar rule base kehamilan. Waktu pengukuran BMI pada data tidak diketahui. Justifikasi BMI harus dinyatakan secara eksplisit atau ditentukan dari data (sebagai asumsi desain).
- Jangan menyebut keluaran Mamdani sebagai probabilitas atau diagnosis. Sistem adalah prototipe akademik.

## 7. Struktur proyek
```
maternal-risk-fuzzy/
├── README.md
├── requirements.txt
├── .gitignore                 (dataset/raw/, dataset/processed/, artefak sensitif)
├── configs/                   config.yaml, rules.yaml
├── dataset/                   raw/ (tidak di-commit), processed/ (tidak di-commit)
├── notebooks/                 01_eda.ipynb, 02_fcm.ipynb, 03_mamdani.ipynb,
│                              04_pso.ipynb, 05_evaluasi.ipynb  (jalan top-to-bottom di Google Colab)
├── src/                       preprocessing.py, eda.py, fcm.py, validity.py,
│                              mamdani.py, pso.py, experiments.py, viz.py, utils.py
├── app/                       streamlit_app.py
├── outputs/                   figures/ (png, dpi 300), tables/ (csv), models/ (json)
├── tests/                     test_data.py, test_fcm.py, test_mamdani.py, test_pso.py
└── docs/                      REQUIREMENTS_CHECKLIST.md, REFERENCES.md,
                               METHODOLOGY_NOTES.md, REPORT_OUTLINE.md,
                               DECISIONS.md, checkpoints/
```
- Tanpa path absolut. Seed tetap di config. Python ≥ 3.10, type hints dan docstring.
- Kode dan nama variabel dalam bahasa Inggris. Label grafik, GUI, dan dokumen dalam bahasa Indonesia.
- Notebook memuat sel setup Colab (instal paket, unggah data manual, tanpa data pasien di repo).

## 8. Artefak keluaran (bahan Bab IV dan VI laporan)
Simpan di `outputs/` dengan nama jelas: ringkasan data dan pembersihan; hasil seleksi variabel; indeks validitas cluster (PC, PE, XB) per c; pusat cluster, contoh matriks keanggotaan, crosstab cluster vs kelas; parameter fungsi keanggotaan S1, S2, S3 (sebelum dan sesudah PSO); daftar aturan lengkap; kurva konvergensi FCM dan PSO; tabel metrik per skenario dan baseline (mean ± std untuk S3); confusion matrix; plot fungsi keanggotaan sebelum dan sesudah PSO; analisis sensitivitas; contoh inferensi lengkap untuk satu pasien sintetis atau anonim (fuzzifikasi, aturan aktif, agregasi, centroid); versi paket dan seed (`outputs/tables/environment.txt`). Simpan juga model terlatih untuk GUI (parameter scaler, pusat FCM, komponen PCA, parameter fungsi keanggotaan, aturan, ambang).

## 9. GUI Streamlit (`app/streamlit_app.py`, bonus)
Memuat parameter dari `outputs/models/` tanpa melatih ulang dan tanpa data pasien. Minimal:
1. Input pengguna: slider/number input per variabel (rentang dan satuan sesuai data).
2. Hasil clustering: posisi pasien pada plot PCA 2D dan derajat keanggotaan pada tiap cluster.
3. Fungsi keanggotaan: grafik per variabel dengan nilai input ditandai (pilihan S2 vs S3).
4. Hasil inferensi: tabel aturan aktif, grafik agregasi, nilai centroid.
5. Keputusan akhir: skor 0 sampai 100 dan kelas risiko.
Tambahkan peringatan jelas: prototipe akademik, bukan alat diagnosis; skor bukan probabilitas. Sediakan tab ringkasan metrik. Siapkan juga cara mengambil screenshot atau perekaman layar untuk dokumentasi.

## 10. Pengujian (`tests/`, pytest)
- Data: tidak ada kolom identitas atau target pada matriks fitur FCM; split tidak punya irisan grup/pasien; scaler hanya di-fit pada train; split reproducible dengan seed sama.
- FCM: keanggotaan dalam [0,1] dan jumlah per data ≈ 1; objektif FCM tersimpan dan tidak naik antar iterasi (toleransi numerik); hasil mendekati `skfuzzy.cmeans`.
- Mamdani: keluaran dalam [0,100]; tidak ada keluaran kosong untuk masukan valid (uji cakupan pada data train dan grid masukan); hasil sesuai verifikasi silang `scikit-fuzzy`; uji monotonik HANYA pada irisan satu-variabel yang memang dirancang monotonik, jangan memaksa seluruh model multivariabel monotonik.
- PSO: posisi partikel selalu dalam batas dan urutan pusat terjaga; objektif terbaik per iterasi tidak naik dan tersimpan; hasil reproducible dengan seed sama.

## 11. Dokumentasi akademik (`docs/`)
- `REFERENCES.md`: HANYA memakai Lampiran A. Tiap referensi dengan DOI/URL dan kontribusinya (dasar model, clustering, estimasi parameter, studi kasus, rujukan klinis). Referensi tambahan apa pun harus ditandai "BELUM TERVERIFIKASI" dan tidak boleh diberi metadata karangan. Minimal 3 referensi ilmiah harus menjadi dasar keempat hal pada bagian 2.
- `METHODOLOGY_NOTES.md`: himpunan fuzzy, variabel linguistik, fungsi keanggotaan, operator, inferensi, defuzzifikasi; hard vs fuzzy clustering; formulasi FCM (objektif, keanggotaan, pusat, konvergensi); teori PSO (kecepatan, posisi, parameter, fungsi tujuan, proses pencarian); parameter hasil estimasi; pengaruh perubahan parameter; asumsi dan keterbatasan. Disusun dari implementasi yang sebenarnya dijalankan.
- `REPORT_OUTLINE.md`: sistematika Lampiran B.
- `DECISIONS.md`: log keputusan desain, alasan, dan penyimpangan dari brief (tanggal, fase, alternatif).
- `checkpoints/checkpoint_N.md`: laporan tiap checkpoint.

## 12. Rencana kerja dan checkpoint
| Fase | Pekerjaan | Checkpoint |
|---|---|---|
| 0 | Baca tugas, checklist, struktur proyek, config, `.gitignore` | tidak |
| 1 | Inspeksi data, kualitas data (4.2), split (4.3), EDA, usulan variabel | **YA, berhenti** |
| 2 | FCM (dari nol dan validasi skfuzzy), pemilihan c, FCM 1D | **YA, berhenti** |
| 3 | Mamdani, rule base RB-A, S1, `explain()`, uji cakupan | **YA, berhenti** (karena pemodelan fuzzy berbobot 20% dan pengguna harus memahami aturan) |
| 4 | S2 (parameter dari FCM) | tidak |
| 5 | PSO (S3), multi-seed, analisis sensitivitas | tidak |
| 6 | Evaluasi semua skenario dan baseline, semua gambar/tabel | **YA, berhenti sebelum GUI** |
| 7 | GUI Streamlit | tidak |
| 8 | Notebook Colab, README, tes, dokumen `docs/`, checklist final | tidak |

Isi laporan tiap checkpoint:
- **Checkpoint 1:** nama kolom, satuan, jumlah baris, missing value, pengukuran berulang (ada atau tidak), nilai di luar rentang (jumlah, rentang), duplikat persis, profil identik berlabel beda, distribusi kelas, usulan penghapusan (menunggu persetujuan), usulan 4–5 variabel beserta alasan, jenis glukosa, dan masalah apa pun.
- **Checkpoint 2:** indeks validitas per c, pilihan c dan alasannya, pusat cluster, crosstab cluster vs kelas, parameter 1D, hasil validasi skfuzzy, kendala degenerasi.
- **Checkpoint 3:** daftar aturan lengkap dengan alasan dan referensi, uji cakupan dan konflik, parameter S1 beserta alasan, hasil awal S1, dan keputusan yang perlu persetujuan.
- **Checkpoint 6:** seluruh tabel metrik, kurva konvergensi, perbandingan skenario dan baseline, serta penyimpangan dari rencana.

Jika menemukan masalah dataset atau keterbatasan metodologi, laporkan lebih dulu beserta alternatif penyelesaian. Jangan melanjutkan ke fase berikutnya sebelum pengguna menyetujui hasil dan keputusan desain pada fase ber-checkpoint.

## 13. Larangan dan kejujuran
- Jangan mengganti Mamdani, FCM, atau PSO tanpa persetujuan.
- Jangan menyetel atau memilih apa pun berdasarkan test set.
- Jangan mengubah atau menghapus label secara otomatis.
- Jangan menyimpan atau menampilkan identitas pasien; jangan mengunggah data ke repository publik.
- Jangan menyebut skor sebagai probabilitas atau diagnosis; jangan mengklaim validitas klinis.
- Jangan mengarang angka, hasil, referensi, DOI, atau metadata.
- Laporkan semua hasil secara objektif, termasuk jika PSO atau FCM tidak meningkatkan kinerja.
- Keterbatasan yang wajib tercermin di README dan `METHODOLOGY_NOTES.md`:
  - Label risiko berasal dari penilaian ahli berdasarkan parameter, bukan hasil klinis nyata, sehingga akurasi tinggi dapat berarti model meniru aturan pelabelan.
  - Data dari satu negara (Bangladesh); parameter belum tentu berlaku untuk populasi Indonesia.
  - Dataset tidak memuat usia kehamilan; ambang klinis hanya panduan.
  - Prototipe akademik untuk mata kuliah.

## 14. Definition of Done
- Semua baris `REQUIREMENTS_CHECKLIST.md` terisi dan merujuk ke artefak nyata.
- Notebook berjalan utuh di Google Colab tanpa error; GUI berjalan dengan `streamlit run app/streamlit_app.py`.
- Semua tes pada bagian 10 lulus; hasil reproducible dengan seed yang sama.
- Dokumen `docs/` terisi dan tidak memuat referensi yang tidak terverifikasi.
- README: cara menjalankan, struktur proyek, ringkasan hasil, keterbatasan.
- Tidak ada identitas pasien atau data mentah dalam artefak yang akan dibagikan.

---

## LAMPIRAN A. Referensi terverifikasi (satu-satunya sumber untuk REFERENCES.md)
Metadata bertanda (*) belum lengkap: lengkapi dari halaman aslinya, jangan dikarang.

**Studi kasus dan dataset**
- Hossain, M. M., Nayan, N. M., & Kashem, M. A. (2026). BMC Med. Inform. Decis. Mak., 26, art. 79. https://doi.org/10.1186/s12911-026-03343-1
- Hossain, M. M. (2025). *Maternal health risk data* (v1) [Dataset]. Mendeley Data. https://doi.org/10.17632/ckhgtgdg4f.1
- Hossain, M. M., Kashem, M. A., Nayan, N. M., & Chowdhury, M. A. (2024). Healthcare Analytics, 5, 100285. https://doi.org/10.1016/j.health.2023.100285
- Ahmed, M., Kashem, M. A., Rahman, M., & Khatun, S. (2020). LNEE vol. 632. https://doi.org/10.1007/978-981-15-2317-5_30

**Penelitian fuzzy untuk kehamilan**
- Sumon & Rahman (2018), IEEE IS, hlm. 73–79 (*). https://ieeexplore.ieee.org/document/8710512
- Wulandari & Susanto (2018), JTSiskom Undip (*). https://jtsiskom.undip.ac.id/index.php/jtsiskom/article/view/13029
- Rule-based expert system untuk komplikasi maternal (*). https://pmc.ncbi.nlm.nih.gov/articles/PMC10836132/
- Fuzzy expert system untuk risiko perdarahan postpartum (*). https://pubmed.ncbi.nlm.nih.gov/32210499/
- Xesquevixos & Araujo (2022), CBEB 2020, Springer (*). https://link.springer.com/chapter/10.1007/978-3-030-70601-2_153
- Preprint arXiv 2601.07866, bukan peer-reviewed, cek isi sebelum dipakai (*). https://arxiv.org/pdf/2601.07866

**Model fuzzy dan clustering**
- Zadeh, L. A. (1965). Inf. Control, 8(3), 338–353. https://doi.org/10.1016/S0019-9958(65)90241-X
- Mamdani, E. H., & Assilian, S. (1975). Int. J. Man-Machine Stud., 7(1), 1–13. https://doi.org/10.1016/s0020-7373(75)80002-2
- Bezdek, J. C. (1981). *Pattern Recognition with Fuzzy Objective Function Algorithms*. Plenum. https://link.springer.com/book/9781475704525
- Xie, X. L., & Beni, G. (1991). IEEE TPAMI, 13(8), 841–847. https://doi.org/10.1109/34.85677

**Estimasi parameter**
- Kennedy, J., & Eberhart, R. (1995). Proc. IEEE ICNN, hlm. 1942–1948. https://doi.org/10.1109/ICNN.1995.488968
- Wang, X., Chen, Y., et al. (2022). Scientific Reports (*). https://www.nature.com/articles/s41598-022-20015-y
- Fang, Kwok & Ha (2008), PACIIA (*). https://researchers.westernsydney.edu.au/en/publications/automatic-fuzzy-membership-function-tuning-using-the-particle-swa-2/
- Azam, M. H., Hasan, M. H., Hassan, S., & Abdulkadir, S. J. (2020). ICCI 2020, hlm. 115–120. https://doi.org/10.1109/ICCI51257.2020.9247773
- Azam, M. H., Hasan, M. H., Hassan, S., & Abdulkadir, S. J. (2021). Symmetry, 13(10), 1932. https://doi.org/10.3390/sym13101932

**Kebutuhan interpretabilitas**
- Amann, J., et al. (2020). BMC Med. Inform. Decis. Mak., 20, art. 310. https://doi.org/10.1186/s12911-020-01332-6
- Rudin, C. (2019). Nat. Mach. Intell., 1(5), 206–215. https://doi.org/10.1038/s42256-019-0048-x

**Rujukan klinis (hanya panduan; lihat bagian 6)**
- ACOG Practice Bulletin No. 222 (2020). Obstet. Gynecol., 135(6), e237–e260. https://doi.org/10.1097/AOG.0000000000003891
- WHO (2013). Diagnostic criteria and classification of hyperglycaemia first detected in pregnancy. https://www.who.int/publications/i/item/WHO-NMH-MND-13.2
- WHO Expert Consultation (2004). Lancet, 363(9403), 157–163. https://doi.org/10.1016/S0140-6736(03)15268-3 (BMI dewasa Asia; TIDAK untuk rule base kehamilan)

**Latar belakang (urgensi)**
- Antara, SUPAS 2025 (AKI 144): https://www.antaranews.com/berita/5712241/peneliti-nilai-perlu-putus-ketimpangan-akses-demi-kurangi-kematian-ibu
- InfoPublik (kesenjangan wilayah): https://infopublik.id/kategori/nasional-sosial-budaya/980115/angka-kematian-ibu-di-indonesia-timur-tiga-kali-lebih-tinggi-daripada-jawa-bali
- UGM (deteksi dini): https://ugm.ac.id/?p=94550

**Opsional (pengembangan ANFIS/Sugeno)**
- Jang (1993), IEEE Trans. SMC, 23(3), 665–685. https://doi.org/10.1109/21.256541
- Takagi & Sugeno (1985), IEEE Trans. SMC, 15(1), 116–132. https://doi.org/10.1109/TSMC.1985.6313399
- Chiu (1994), J. Intell. Fuzzy Syst., 2(3), 267–278. https://doi.org/10.3233/IFS-1994-2306

## LAMPIRAN B. Sistematika laporan (isi `REPORT_OUTLINE.md`)
Format JMASIF (Times New Roman 12, spasi 1,15, abstrak 100–200 kata + 4–5 kata kunci), bahasa Indonesia, sitasi IEEE bernomor, DOI valid, deklarasi penggunaan AI generatif.
```
Halaman Judul; Abstrak dan Kata Kunci; Daftar Isi, Gambar, Tabel
BAB I   PENDAHULUAN: 1.1 Latar Belakang; 1.2 Rumusan Masalah; 1.3 Tujuan; 1.4 Batasan
BAB II  TINJAUAN PUSTAKA: 2.1 Penelitian Terdahulu; 2.2 Kesehatan Maternal dan Tingkat Risiko;
        2.3 Logika Fuzzy; 2.4 Fuzzy Mamdani; 2.5 Fuzzy C-Means; 2.6 PSO; 2.7 Evaluasi Kinerja
BAB III METODOLOGI: 3.1 Tahapan Penelitian; 3.2 Dataset; 3.3 Preprocessing; 3.4 Seleksi Variabel;
        3.5 Perancangan FCM; 3.6 Perancangan Mamdani (input-output, himpunan dan fungsi keanggotaan,
        basis aturan, inferensi dan defuzzifikasi); 3.7 Estimasi Parameter dengan PSO;
        3.8 Skenario Pengujian (S1, S2, S3, baseline)
BAB IV  PEMBAHASAN DAN HASIL: 4.1 EDA dan Seleksi Variabel; 4.2 Hasil Clustering FCM;
        4.3 Hasil Estimasi Parameter; 4.4 Hasil Inferensi Mamdani; 4.5 Hasil Evaluasi Kinerja
BAB V   IMPLEMENTASI PROGRAM: 5.1 Lingkungan; 5.2 Preprocessing; 5.3 FCM; 5.4 Mamdani; 5.5 PSO;
        5.6 Visualisasi Hasil; 5.7 Sistem Pendukung Keputusan (GUI)
BAB VI  ANALISIS HASIL: 6.1 Interpretasi Clustering; 6.2 Parameter Hasil Optimasi;
        6.3 Hasil Inferensi dan Kinerja; 6.4 Perbandingan Antar-Skenario;
        6.5 Kelebihan dan Kelemahan; 6.6 Potensi Pengembangan
BAB VII KESIMPULAN DAN SARAN (jawab lima rumusan masalah satu per satu)
Declarations; Daftar Pustaka; Lampiran
```
Rumusan masalah (untuk konsistensi bab): (1) perancangan sistem Mamdani; (2) FCM dan parameter awal fungsi keanggotaan; (3) estimasi parameter dengan PSO dan pengaruhnya; (4) kinerja pada S1, S2, S3 dibanding baseline; (5) implementasi Python dan antarmuka.
