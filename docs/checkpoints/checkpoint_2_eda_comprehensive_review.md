# Review Komprehensif EDA — Checkpoint 2

## Ringkasan temuan

Review ini membandingkan notebook yang tersimpan, implementasi `src/eda.py`, laporan checkpoint, seluruh enam tabel CSV dan empat grafik PNG, keputusan metodologis dalam `docs/DECISIONS.md`, serta data `train_fit.csv`. Pemeriksaan data hanya membaca partisi `train_fit`; validation dan test tidak dibaca.

Hasil aktual konsisten pada aspek utama: 3.877 baris, delapan fitur numerik, tidak ada missing atau nilai non-finite, dan distribusi kelas Low/Mid/High Risk masing-masing 1.279/1.307/1.291. Nilai statistik pada tabel CSV sesuai dengan output notebook dan angka yang dibulatkan dalam checkpoint. Tidak ada bukti bahwa flag Tukey menyebabkan penghapusan baris.

Catatan review: metadata kernel notebook kini sesuai spesifikasi (`maternal-risk`, `Python (.venv - Maternal Risk)`, Python) dan notebook telah dieksekusi dengan interpreter `.venv`. Laporan checkpoint tetap merupakan ringkasan dan belum memuat statistik lengkap tiap kombinasi kelas-fitur, seluruh pagar Tukey, atau matriks Pearson antarfitur penuh; tambahan ini melengkapi korelasi Spearman fitur-target dan matriks Spearman penuh, bukan mengubah hitungan lama. Grafik suhu memperlihatkan konsentrasi besar pada 98,6 °F yang perlu diperhatikan saat menafsirkan flag outlier.

## 1. Pelaksanaan dan cakupan EDA

Tujuan EDA adalah mendeskripsikan data training dan memahami bentuk distribusi fitur, sebaran menurut kelas target, variasi, flag statistik, serta korelasi antarfitur sebagai konteks awal pengembangan Mamdani. Analisis dijalankan pada `dataset/processed/splits/train_fit.csv`, berisi 3.877 observasi dan sembilan kolom: delapan fitur klinis dan target `Status`.

Fitur yang dianalisis:

1. `Age`
2. `Body Temperature(F) `
3. `Heart rate(bpm)`
4. `Systolic Blood Pressure(mm Hg)`
5. `Diastolic Blood Pressure(mm Hg)`
6. `BMI(kg/m 2)`
7. `Blood Glucose(HbA1c)`
8. `Blood Glucose(Fasting hour-mg/dl)`

Notebook mengimplementasikan analisis dengan Pandas dan NumPy serta visualisasi dengan Matplotlib dan Seaborn. Statistik menggunakan `describe()` dengan kuartil interpolasi linear; standar deviasi adalah sampel (`ddof=1`); korelasi antarfitur awal menggunakan Pearson dan tambahan korelasi fitur-target menggunakan Spearman dengan pemetaan ordinal sementara; flag outlier menggunakan pagar Tukey 1,5 × IQR. Histogram memakai bin otomatis. Boxplot menampilkan whisker standar 1,5 × IQR dan titik di luarnya. Heatmap Pearson awal tetap hanya memuat fitur; heatmap Spearman tambahan memuat delapan fitur dan `Status` ordinal.

Kode notebook hanya menunjuk `train_fit.csv`, memvalidasi skema delapan fitur dan `Status`, serta tidak membuka validation atau test. Output menampilkan path input yang sesuai. `src/eda.py` juga secara eksplisit menunjuk file yang sama. Tidak dilakukan scaling, normalisasi, feature engineering, feature selection final, atau pemodelan.

## 2. Pemeriksaan kualitas data

| Pemeriksaan | Hasil aktual |
|---|---:|
| Baris | 3.877 |
| Kolom | 9 |
| Fitur numerik | 8 |
| Target kategorikal | `Status` |
| Missing value | 0 pada seluruh kolom |
| Nilai numerik non-finite | 0 |
| Kolom identitas | Tidak ada dalam skema input |
| Label target | Hanya `low risk`, `mid risk`, `high risk` |

Tipe hasil pembacaan CSV: `Age`, `Heart rate(bpm)`, kedua tekanan darah, dan `Blood Glucose(HbA1c)` bertipe bilangan bulat; suhu, BMI, dan fasting glucose bertipe float; `Status` bertipe string. Nilai numerik berhasil dikonversi tanpa error dan lolos pemeriksaan finite di kode notebook serta `src/eda.py`. Kapitalisasi label sumber adalah huruf kecil; notebook menghitung distribusi melalui bentuk casefold untuk urutan dan tampilan kelas, tanpa menulis ulang label dalam data.

Histogram menunjukkan beberapa fitur tersimpan sebagai nilai diskret atau bertumpuk pada nilai tertentu. Yang paling menonjol adalah suhu: nilai 98,6 °F mendominasi plot, sejalan dengan Q1=98,6, median=98,6, Q3=98,8, dan IQR=0,2. Ini temuan distribusi yang perlu dipahami dari konteks pencatatan/pengukuran; grafik sendiri tidak membuktikan penyebabnya atau bahwa nilai tersebut salah.

## 3. Statistik deskriptif lengkap

Nilai di bawah berasal dari `eda_train_fit_descriptive_stats.csv`. Angka disajikan hingga empat desimal agar terbaca; CSV menyimpan presisi penuh. CV adalah `SD / |mean| × 100%`.

| Fitur | Mean | Median | SD | Min | Q1 | Q3 | Maks | IQR | CV (%) | Skewness | Flag Tukey |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Usia (tahun) | 26,3539 | 25,0000 | 5,6813 | 15,0000 | 22,0000 | 30,0000 | 46,0000 | 8,0000 | 21,5576 | 0,7925 | 51 |
| Suhu tubuh (°F) | 98,6993 | 98,6000 | 1,3382 | 95,0000 | 98,6000 | 98,8000 | 104,0000 | 0,2000 | 1,3558 | 0,8466 | 1.094 |
| Detak jantung (bpm) | 86,3928 | 81,0000 | 22,8394 | 45,0000 | 72,0000 | 91,0000 | 150,0000 | 19,0000 | 26,4367 | 1,1100 | 495 |
| Tekanan sistolik (mmHg) | 129,4511 | 128,0000 | 17,0863 | 93,0000 | 120,0000 | 141,0000 | 169,0000 | 21,0000 | 13,1990 | 0,2317 | 0 |
| Tekanan diastolik (mmHg) | 87,4256 | 87,0000 | 7,6561 | 57,0000 | 82,0000 | 92,0000 | 125,0000 | 10,0000 | 8,7573 | 0,1235 | 85 |
| BMI (kg/m²) | 21,4441 | 21,3000 | 2,1442 | 15,6000 | 19,6000 | 23,1000 | 27,9000 | 3,5000 | 9,9992 | 0,2398 | 0 |
| HbA1c (unit belum terverifikasi) | 37,8860 | 38,0000 | 4,4086 | 30,0000 | 34,0000 | 41,0000 | 50,0000 | 7,0000 | 11,6364 | 0,4212 | 0 |
| Glukosa puasa (unit belum terverifikasi) | 5,5020 | 5,7000 | 0,9033 | 3,5000 | 4,8000 | 6,0000 | 8,2000 | 1,2000 | 16,4169 | -0,0347 | 17 |

Secara deskriptif, detak jantung memiliki CV tertinggi (26,4367%) dan suhu terendah (1,3558%). CV berguna sebagai ukuran relatif, tetapi tidak menggantikan pemeriksaan bentuk distribusi. Untuk suhu, konsentrasi pada 98,6 °F dan ekor nilai lain berarti CV rendah tidak menceritakan seluruh bentuk distribusinya. SD mentah antarfitur bersatuan berbeda tidak dapat dibandingkan sebagai variasi yang setara.

Skewness terbesar positif terdapat pada detak jantung (1,1100), diikuti suhu (0,8466) dan usia (0,7925); nilai tersebut sejalan dengan ekor kanan yang tampak pada histogram. Fitur lainnya memiliki skewness dekat nol sampai positif ringan. Skewness adalah ringkasan kemencengan, bukan uji distribusi normal.

## 4. Distribusi kelas target

| Kelas | Jumlah | Persentase |
|---|---:|---:|
| Low Risk | 1.279 | 32,9894% |
| Mid Risk | 1.307 | 33,7116% |
| High Risk | 1.291 | 33,2989% |
| **Total** | **3.877** | **100,0000%** |

Jumlah terbesar adalah Mid Risk dan terkecil Low Risk. Rentang proporsi antar kelas hanya sekitar 0,7222 poin persentase; distribusi `train_fit` tampak hampir seimbang secara jumlah. Ini hanya menggambarkan partisi training, bukan klaim tentang prevalensi populasi.

## 5. Statistik fitur berdasarkan kelas

Tabel berikut memuat seluruh statistik yang tersedia pada `eda_train_fit_class_feature_summary.csv`: jumlah, mean, median, SD sampel, minimum, dan maksimum untuk setiap fitur pada setiap kelas. Nilai ditampilkan hingga empat desimal; tabel CSV berisi presisi penuh.

| Kelas | Fitur | n | Mean | Median | SD | Min | Maks |
|---|---|---:|---:|---:|---:|---:|---:|
| Low Risk | Usia (tahun) | 1.279 | 24,2322 | 24,0000 | 3,1227 | 19,0000 | 30,0000 |
| Low Risk | Suhu tubuh (°F) | 1.279 | 98,5997 | 98,6000 | 0,0112 | 98,2000 | 98,6000 |
| Low Risk | Detak jantung (bpm) | 1.279 | 78,2682 | 78,0000 | 5,9544 | 70,0000 | 90,0000 |
| Low Risk | Tekanan sistolik (mmHg) | 1.279 | 127,7193 | 127,0000 | 6,3621 | 120,0000 | 141,0000 |
| Low Risk | Tekanan diastolik (mmHg) | 1.279 | 84,3565 | 84,0000 | 3,0524 | 75,0000 | 93,0000 |
| Low Risk | BMI (kg/m²) | 1.279 | 21,1040 | 20,9000 | 1,9310 | 18,5000 | 27,0000 |
| Low Risk | HbA1c (unit belum terverifikasi) | 1.279 | 36,6661 | 37,0000 | 3,1242 | 30,0000 | 42,0000 |
| Low Risk | Glukosa puasa (unit belum terverifikasi) | 1.279 | 5,0998 | 5,2000 | 0,7141 | 3,7000 | 6,7000 |
| Mid Risk | Usia (tahun) | 1.307 | 27,3887 | 27,0000 | 5,0958 | 19,0000 | 36,0000 |
| Mid Risk | Suhu tubuh (°F) | 1.307 | 98,5621 | 98,6000 | 0,9714 | 95,1000 | 101,9000 |
| Mid Risk | Detak jantung (bpm) | 1.307 | 86,4047 | 82,0000 | 17,9279 | 61,0000 | 139,0000 |
| Mid Risk | Tekanan sistolik (mmHg) | 1.307 | 129,6396 | 129,0000 | 17,5220 | 100,0000 | 159,0000 |
| Mid Risk | Tekanan diastolik (mmHg) | 1.307 | 88,8110 | 89,0000 | 6,4407 | 71,0000 | 99,0000 |
| Mid Risk | BMI (kg/m²) | 1.307 | 21,5090 | 21,5000 | 1,8973 | 18,5000 | 26,8000 |
| Mid Risk | HbA1c (unit belum terverifikasi) | 1.307 | 38,1936 | 38,0000 | 4,3798 | 30,0000 | 46,0000 |
| Mid Risk | Glukosa puasa (unit belum terverifikasi) | 1.307 | 5,6890 | 5,8000 | 0,8098 | 3,8000 | 6,9000 |
| High Risk | Usia (tahun) | 1.291 | 27,4082 | 26,0000 | 7,3736 | 15,0000 | 46,0000 |
| High Risk | Suhu tubuh (°F) | 1.291 | 98,9370 | 98,6000 | 2,0831 | 95,0000 | 104,0000 |
| High Risk | Detak jantung (bpm) | 1.291 | 94,4299 | 91,0000 | 32,8135 | 45,0000 | 150,0000 |
| High Risk | Tekanan sistolik (mmHg) | 1.291 | 130,9760 | 127,0000 | 22,8236 | 93,0000 | 169,0000 |
| High Risk | Tekanan diastolik (mmHg) | 1.291 | 89,0635 | 88,0000 | 10,5322 | 57,0000 | 125,0000 |
| High Risk | BMI (kg/m²) | 1.291 | 21,7153 | 21,6000 | 2,5068 | 15,6000 | 27,9000 |
| High Risk | HbA1c (unit belum terverifikasi) | 1.291 | 38,7831 | 38,0000 | 5,1894 | 30,0000 | 50,0000 |
| High Risk | Glukosa puasa (unit belum terverifikasi) | 1.291 | 5,7111 | 5,7000 | 1,0211 | 3,5000 | 8,2000 |

Perbedaan deskriptif yang terlihat meliputi kenaikan median detak jantung dari Low ke Mid ke High Risk (78, 82, 91), sedangkan median usia adalah 24, 27, 26 dan median sistolik 127, 129, 127. Median diastolik 84, 89, 88. Semua fitur memiliki rentang/penyebaran yang tidak sama antarkelas, terutama suhu, detak jantung, dan tekanan darah; angka tabel tidak menyatakan distribusi terpisah sempurna atau sebab-akibat.

## 6. Analisis flag outlier Tukey

Untuk tiap fitur, `IQR = Q3 − Q1`; pagar bawah adalah `Q1 − 1,5 × IQR`, dan pagar atas adalah `Q3 + 1,5 × IQR`. Nilai di luar pagar dihitung sebagai flag Tukey. Metode ini menandai nilai relatif terhadap sebaran kuartil, bukan memverifikasi kewajaran klinis.

| Fitur | Q1 | Q3 | IQR | Pagar bawah | Pagar atas | Jumlah flag |
|---|---:|---:|---:|---:|---:|---:|
| Usia (tahun) | 22,00 | 30,00 | 8,00 | 10,00 | 42,00 | 51 |
| Suhu tubuh (°F) | 98,60 | 98,80 | 0,20 | 98,30 | 99,10 | 1.094 |
| Detak jantung (bpm) | 72,00 | 91,00 | 19,00 | 43,50 | 119,50 | 495 |
| Tekanan sistolik (mmHg) | 120,00 | 141,00 | 21,00 | 88,50 | 172,50 | 0 |
| Tekanan diastolik (mmHg) | 82,00 | 92,00 | 10,00 | 67,00 | 107,00 | 85 |
| BMI (kg/m²) | 19,60 | 23,10 | 3,50 | 14,35 | 28,35 | 0 |
| HbA1c (unit belum terverifikasi) | 34,00 | 41,00 | 7,00 | 23,50 | 51,50 | 0 |
| Glukosa puasa (unit belum terverifikasi) | 4,80 | 6,00 | 1,20 | 3,00 | 7,80 | 17 |

Suhu memiliki flag terbanyak (1.094), diikuti detak jantung (495). Pada suhu, IQR global hanya 0,20 °F dan batas atas 99,10 °F, sementara histogram menunjukkan massa data yang sangat besar di 98,6 °F serta nilai lain yang tersebar jauh dari pusat tersebut. Boxplot memperlihatkan banyak titik di luar whisker untuk kelas Mid Risk; ini menjelaskan tingginya hitungan flag relatif terhadap pagar global. Flag tidak sama dengan kesalahan pengukuran. Nilai yang ditandai tidak dihapus, dan tahap EDA tidak melakukan penghapusan baris.

## 7. Korelasi Pearson antarfitur

Matriks berikut menyalin hasil `eda_train_fit_correlation.csv`, dibulatkan menjadi enam desimal. Diagonal bernilai 1 karena setiap fitur berkorelasi sempurna dengan dirinya sendiri.

| Fitur | Usia | Suhu | Detak jantung | Sistolik | Diastolik | BMI | HbA1c | Glukosa puasa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Usia | 1,000000 | 0,124391 | 0,159794 | -0,118461 | 0,160245 | 0,126630 | 0,120957 | 0,066790 |
| Suhu | 0,124391 | 1,000000 | -0,013056 | -0,030617 | 0,071904 | 0,112386 | 0,054614 | 0,021579 |
| Detak jantung | 0,159794 | -0,013056 | 1,000000 | 0,216168 | 0,288767 | 0,110461 | 0,054707 | 0,072978 |
| Sistolik | -0,118461 | -0,030617 | 0,216168 | 1,000000 | 0,238449 | 0,023020 | 0,082913 | -0,067849 |
| Diastolik | 0,160245 | 0,071904 | 0,288767 | 0,238449 | 1,000000 | 0,183728 | 0,099225 | 0,088703 |
| BMI | 0,126630 | 0,112386 | 0,110461 | 0,023020 | 0,183728 | 1,000000 | 0,074831 | -0,000476 |
| HbA1c | 0,120957 | 0,054614 | 0,054707 | 0,082913 | 0,099225 | 0,074831 | 1,000000 | 0,013533 |
| Glukosa puasa | 0,066790 | 0,021579 | 0,072978 | -0,067849 | 0,088703 | -0,000476 | 0,013533 | 1,000000 |

Pasangan off-diagonal dengan korelasi positif terbesar adalah detak jantung–diastolik, `r = 0,288767`; hubungan linear positifnya lemah. Nilai negatif terkuat adalah usia–sistolik, `r = -0,118461`, juga lemah. Pasangan sistolik–diastolik bernilai `0,238449` dan detak jantung–sistolik `0,216168`, keduanya positif tetapi tidak kuat. Heatmap sesuai dengan angka tersebut: sebagian besar sel off-diagonal berwarna dekat netral, tanpa pasangan yang menunjukkan korelasi linear kuat. Tidak ada korelasi yang ditafsirkan sebagai sebab-akibat.

## 8. Pemeriksaan visualisasi langsung

Ketiga PNG diperiksa secara visual, bukan hanya melalui nama file atau metadata.

### Histogram — `outputs/figures/eda_histograms.png`

- Usia paling padat sekitar awal hingga akhir usia 20-an, dengan ekor menuju usia lebih tinggi sampai 46; konsisten dengan skewness positif 0,7925.
- Suhu didominasi satu spike sangat tinggi di 98,6 °F, dengan nilai yang lebih jarang tersebar kira-kira 95–104 °F. Pola ini konsisten dengan median/Q1 98,6, Q3 98,8, dan IQR 0,2, tetapi membuat ringkasan pusat tidak mewakili keseluruhan ekor.
- Detak jantung memiliki beberapa puncak nilai diskret, terutama sekitar 70–90 bpm, dan ekor ke nilai lebih tinggi sampai 150; sejalan dengan skewness 1,1100 dan CV tertinggi.
- Sistolik dan diastolik memperlihatkan pengelompokan pada angka-angka tertentu, bukan kurva halus. Sistolik tampak memiliki puncak di sekitar rentang 120-an dan 140-an; diastolik paling terkonsentrasi sekitar 80-an sampai 90-an dengan ekor ke nilai lebih tinggi.
- BMI dan kedua ukuran glukosa menunjukkan nilai diskret/berpola. Glukosa puasa memiliki massa tertinggi sekitar 5–6 dan ekor kanan sampai 8,2. Satuan kedua glukosa tetap tidak terverifikasi; grafik tidak memberi dasar untuk konversi klinis.

### Boxplot kelas — `outputs/figures/eda_boxplots_by_status.png`

- Suhu memperlihatkan Low Risk nyaris berupa garis di 98,6 °F (SD 0,0112); Mid Risk memiliki sebaran lebih lebar dengan banyak titik di luar whisker; High Risk memiliki IQR/rentang paling lebar. Median semua kelas tetap 98,6 °F. Ini sesuai dengan ringkasan kelas dan tidak boleh disederhanakan menjadi perbedaan median.
- Detak jantung menunjukkan median meningkat 78 → 82 → 91. Mid Risk memiliki sejumlah titik di luar whisker atas, sedangkan High Risk memiliki kotak dan whisker yang jauh lebih lebar (SD 32,8135; rentang 45–150). Kelas tetap memiliki area sebaran yang tumpang tindih.
- Usia memiliki median Low/Mid/High 24/27/26 dan penyebaran High Risk paling luas (rentang 15–46). Median High tidak melanjutkan kenaikan Mid.
- Tekanan sistolik memiliki median 127/129/127; kotak/rentang Mid dan High lebih lebar daripada Low. Diastolik memiliki median 84/89/88 dengan rentang High paling luas dan titik ekstrem yang tampak.
- BMI, HbA1c, dan fasting glucose memperlihatkan tumpang tindih antar kelas meskipun median berbeda sedikit. Boxplot mendukung kehati-hatian terhadap interpretasi median saja.

### Heatmap — `outputs/figures/eda_feature_correlation.png`

Heatmap menampilkan diagonal 1,00 dan mayoritas pasangan di luar diagonal mendekati nol. Sel paling positif terlihat pada detak jantung–diastolik; sel negatif terkuat adalah usia–sistolik tetapi warnanya lemah. Ini konsisten dengan matriks Pearson lengkap. Pembulatan anotasi menjadi dua desimal berarti nilai kecil dapat tampil sebagai `0,00` atau `-0,00`; nilai sebenarnya tetap tercatat pada CSV dan matriks di atas.

## 9. Implikasi deskriptif untuk Mamdani

Usulan EDA yang tercatat adalah tekanan diastolik, suhu, sistolik, usia, dan detak jantung. Review ini menilai dukungan deskriptifnya, bukan menetapkan input final:

| Kandidat | Temuan aktual yang relevan | Catatan untuk interpretasi |
|---|---|---|
| Diastolik | Median kelas 84/89/88; SD meningkat 3,0524/6,4407/10,5322. | Perbedaan pusat Mid–High kecil dan distribusi tumpang tindih; variasi kelas juga meningkat. |
| Suhu | Median sama 98,6 pada ketiga kelas; SD 0,0112/0,9714/2,0831; rentang High 95–104. | Perbedaan terutama tampak pada sebaran, bukan median. Spike 98,6 dan 1.094 flag Tukey meminta kehati-hatian saat menentukan batas fuzzy. |
| Sistolik | Median 127/129/127; SD 6,3621/17,5220/22,8236. | Median antarkelas dekat; rentang kelas lebih lebar di Mid/High dan banyak overlap. |
| Usia | Median 24/27/26; SD 3,1227/5,0958/7,3736. | Median High di bawah Mid, sedangkan rentang dan SD High terbesar. Hubungan dengan kelas tidak monoton dari median. |
| Detak jantung | Median 78/82/91; SD 5,9544/17,9279/32,8135. | Median meningkat, tetapi penyebaran High sangat lebar dan ada overlap serta flag Tukey. |

Kedua fitur glukosa belum menjadi kandidat usulan karena satuan/definisinya belum dipastikan dalam `docs/DECISIONS.md`; nilai asli tidak dikonversi. BMI tidak tercantum dalam lima kandidat yang diusulkan. EDA menunjukkan median 20,9/21,5/21,6, tetapi dokumen EDA yang ada tidak memberikan alasan metodologis khusus untuk mengecualikan BMI. Ini adalah celah penjelasan dalam usulan, bukan rekomendasi untuk memasukkan atau menghapus BMI. Feature selection tetap belum final dan keputusan input Mamdani tetap menunggu tahap serta persetujuan berikutnya.

## 10. Evaluasi metodologi dan konsistensi sumber

### Selaras dengan keputusan proyek

- EDA dibatasi ke training-fit. Pemakaian validation/test untuk mengenali pola atau merancang fitur tidak terjadi pada alur notebook yang diperiksa.
- `Status` dipakai untuk distribusi kelas, ringkasan per kelas, dan boxplot—sesuai tujuan EDA deskriptif berbasis kelas—tetapi tidak dimasukkan ke korelasi fitur.
- Tidak ada scaling, normalisasi, feature engineering, pemodelan, ataupun seleksi fitur final.
- Nilai dan satuan glucose dipertahankan; ketidakpastian satuan ditampilkan dalam label grafik, laporan, dan keputusan proyek.
- Flag statistik tidak menghapus observasi. CSV input tetap dipakai untuk perhitungan langsung.
- `docs/DECISIONS.md` menetapkan keterbatasan identifikasi pasien/pengukuran berulang serta profil identik untuk splitting. EDA hanya mendeskripsikan `train_fit`; tidak membuat klaim bahwa baris mewakili pasien independen dan tidak menggunakan data EDA untuk menyangkal keterbatasan tersebut.

### Kelengkapan dan konsistensi artefak

- **Angka notebook vs CSV:** ringkasan statistik, distribusi kelas, statistik per kelas, korelasi, dan flag Tukey yang tersimpan selaras pada nilai yang diperiksa. Input aktual menghasilkan 3.877 baris, kelas sesuai, missing=0, dan finite=0.
- **CSV vs laporan checkpoint:** tidak ditemukan pertentangan numerik pada nilai yang ditampilkan; laporan membulatkan statistik deskriptif menjadi dua desimal, sedangkan CSV mempertahankan lebih banyak presisi. Namun laporan checkpoint hanya memberi median per kelas, enam pasangan korelasi teratas, dan jumlah flag Tukey; ia tidak menampilkan ringkasan lengkap 24 kombinasi kelas-fitur, matriks korelasi penuh, atau batas pagar. CSV menyediakan informasi lebih lengkap. Dokumen review ini memuat semuanya.
- **Notebook vs `src/eda.py`:** notebook kini mempertahankan analisis train-fit-only deskriptif, Pearson antarfitur, Tukey, tiga grafik EDA awal, dan lima tabel awal, serta menambahkan Spearman fitur-target, heatmap matriks lengkap, tabel korelasi, dan laporan. `src/eda.py` tetap berisi implementasi baseline tanpa tambahan Spearman; ia tidak dijalankan ulang agar artefak tidak tertulis ulang. Implementasi `.py` memakai root berbasis `__file__`, sedangkan notebook mencari root dari working directory/induknya. Perbedaan ini sesuai konteks eksekusi; angka terbaru diverifikasi dari notebook/CSV dan train_fit.
- **Metadata kernel notebook:** metadata kini diverifikasi sebagai `name: maternal-risk`, `display_name: Python (.venv - Maternal Risk)`, dan `language: python`. Notebook EDA berhasil dijalankan ulang menggunakan kernel tersebut dan interpreter `.venv/bin/python`.
- **Keputusan EDA dalam `DECISIONS.md`:** dokumen keputusan merekam cleaning, splitting, privasi, satuan, dan batas identifikasi pasien, tetapi tidak memiliki entri khusus yang menetapkan metode/hasil EDA. Tidak ditemukan konflik dengan keputusan yang ada, namun jejak persetujuan khusus EDA tidak tercatat di sana.

### Hal yang perlu dibawa ke tahap berikutnya

1. Pertahankan prinsip train-fit-only untuk keputusan desain, dan dokumentasikan secara eksplisit bila suatu ringkasan EDA digunakan untuk merancang batas keanggotaan Mamdani.
2. Jangan menyamakan 1.094 flag suhu dengan 1.094 data salah; distribusi dan nilai-nilai yang terkonsentrasi pada 98,6 perlu dipahami dalam batas dokumentasi pengukuran yang tersedia.
3. Jangan mengonversi atau menafsirkan ambang klinis untuk HbA1c/fasting glucose sampai satuan dipastikan.
4. Ingat bahwa label `Status` merupakan kategori risiko yang divalidasi ahli menurut catatan proyek, bukan luaran klinis aktual. Hasil EDA tidak membuktikan kemampuan prediksi atau hubungan kausal.
5. Pastikan spesifikasi kernel notebook tetap terdokumentasi untuk reproduksibilitas, tanpa mengubah keputusan metodologi yang telah disepakati.

## Sumber lokal yang diperiksa

- `notebooks/02_eda.ipynb` — isi, metadata, dan output tersimpan.
- `src/eda.py` — kode sumber EDA alternatif.
- `docs/checkpoints/checkpoint_2_eda.md` — laporan checkpoint.
- Enam CSV di `outputs/tables/` — lima artefak baseline (statistik, distribusi kelas, ringkasan fitur per kelas, korelasi Pearson, dan Tukey) serta tabel korelasi Spearman fitur-target.
- Empat PNG di `outputs/figures/` — tiga grafik baseline dan heatmap Spearman fitur-target yang baru; heatmap tambahan diperiksa secara visual.
- `docs/DECISIONS.md` — keputusan dan batasan metodologis proyek.
- `dataset/processed/splits/train_fit.csv` — satu-satunya partisi data yang dibaca untuk verifikasi angka. Validation dan test tidak dibaca.


## Analisis tambahan: korelasi Spearman fitur-target

Setelah review awal, notebook EDA ditambah analisis Spearman dengan menggunakan `train_fit` yang sama (3.877 observasi); validation dan test tetap tidak dibaca. Target dipetakan sementara untuk analisis sebagai Low Risk = 0, Mid Risk = 1, High Risk = 2. Pemetaan tidak mengubah label di CSV sumber. Matriks fitur-target berukuran 8 × 1; visualisasi tambahan menampilkan matriks Spearman lengkap 9 × 9 (delapan fitur dan Status ordinal), sejalan dengan gaya heatmap beranotasi. Matriks Pearson antarfitur sebelumnya tidak diganti.

Seluruh rho fitur-target positif. Magnitudo terbesar adalah **Tekanan diastolik (mmHg)** (rho = 0.2800); terkecil adalah **Tekanan sistolik (mmHg)** (rho = 0.0333). Angka-angka tersebut menunjukkan kecenderungan monoton yang lemah pada dataset ini; label arah tidak mengandung klaim kausal dan nilai terbesar tidak otomatis berarti fitur Mamdani terbaik. Glukosa puasa muncul di peringkat kedua (rho = 0.2603), tetapi satuan/definisinya masih belum terverifikasi.

| Peringkat | Fitur | rho Spearman | |rho| | Arah |
|---:|---|---:|---:|---|
| 1 | Tekanan diastolik (mmHg) | 0.2800 | 0.2800 | positif |
| 2 | Glukosa puasa (unit belum jelas) | 0.2603 | 0.2603 | positif |
| 3 | Detak jantung (bpm) | 0.1855 | 0.1855 | positif |
| 4 | Suhu tubuh (°F) | 0.1669 | 0.1669 | positif |
| 5 | Usia (tahun) | 0.1656 | 0.1656 | positif |
| 6 | HbA1c (unit belum jelas) | 0.1488 | 0.1488 | positif |
| 7 | BMI (kg/m²) | 0.1098 | 0.1098 | positif |
| 8 | Tekanan sistolik (mmHg) | 0.0333 | 0.0333 | positif |

### Matriks Spearman lengkap (9 × 9)

| Variabel | Usia (tahun) | Suhu tubuh (°F) | Detak jantung (bpm) | Tekanan sistolik (mmHg) | Tekanan diastolik (mmHg) | BMI (kg/m²) | HbA1c (unit belum jelas) | Glukosa puasa (unit belum jelas) | Status (ordinal) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Usia (tahun) | 1.000 | 0.013 | 0.138 | -0.080 | 0.196 | 0.158 | 0.128 | 0.072 | 0.166 |
| Suhu tubuh (°F) | 0.013 | 1.000 | -0.097 | 0.022 | -0.003 | 0.079 | 0.072 | 0.070 | 0.167 |
| Detak jantung (bpm) | 0.138 | -0.097 | 1.000 | 0.206 | 0.289 | 0.134 | 0.055 | 0.066 | 0.185 |
| Tekanan sistolik (mmHg) | -0.080 | 0.022 | 0.206 | 1.000 | 0.147 | 0.017 | 0.081 | -0.090 | 0.033 |
| Tekanan diastolik (mmHg) | 0.196 | -0.003 | 0.289 | 0.147 | 1.000 | 0.215 | 0.118 | 0.118 | 0.280 |
| BMI (kg/m²) | 0.158 | 0.079 | 0.134 | 0.017 | 0.215 | 1.000 | 0.059 | -0.009 | 0.110 |
| HbA1c (unit belum jelas) | 0.128 | 0.072 | 0.055 | 0.081 | 0.118 | 0.059 | 1.000 | 0.024 | 0.149 |
| Glukosa puasa (unit belum jelas) | 0.072 | 0.070 | 0.066 | -0.090 | 0.118 | -0.009 | 0.024 | 1.000 | 0.260 |
| Status (ordinal) | 0.166 | 0.167 | 0.185 | 0.033 | 0.280 | 0.110 | 0.149 | 0.260 | 1.000 |

Korelasi Spearman fitur-target menjawab pertanyaan tentang arah monoton setelah target diurutkan. Korelasi tidak menyatakan sebab-akibat. Besaran dan peringkat dapat berbeda dari Kruskal–Wallis/epsilon-squared di Checkpoint 3 karena Kruskal–Wallis menguji perbedaan distribusi omnibus dan dapat menangkap pola antarkelas yang tidak monoton. Perbedaan itu tidak mengubah hasil feature selection Checkpoint 3 dan tidak menetapkan input Mamdani final.

Artefak tambahan: `outputs/tables/eda_train_fit_feature_target_spearman.csv` dan `outputs/figures/eda_feature_target_spearman.png` (300 DPI).
