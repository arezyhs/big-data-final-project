# Draf Manuscript — MALCOM (Versi Bahasa Indonesia)

> **Status:** working draft, belum siap submit. Dokumen ini merupakan versi bahasa Indonesia dari draft manuscript MALCOM. Struktur, angka hasil, tabel, gambar, dan urutan referensi harus konsisten dengan `docs/manuscript_malcom_draft.md`.
>
> **Placeholder yang masih wajib diisi:** biografi author, foto author, acknowledgments bila diperlukan, final reference verification, dan pemeriksaan akhir format Word. Nama author, affiliation, corresponding author, dan email sudah diisi berdasarkan informasi kelompok.

## Judul Bahasa Indonesia

**Prediksi PM2.5 Antarstasiun di Indonesia Menggunakan Data Per Jam OpenAQ**

## English Title

**Cross-Station PM2.5 Forecasting in Indonesia Using OpenAQ Hourly Data**

## Authors and Affiliations

**Akbar Rezy Hanara Setiyawan¹**, **Erkhamuddin Abadan¹**, **Sakti Maulana Hidayatullah¹**, **Rizqi Sabililhaq¹**

¹Department of Informatics, Faculty of Engineering, Universitas Negeri Surabaya, Surabaya, Indonesia

**Corresponding author:** Akbar Rezy Hanara Setiyawan, Department of Informatics, Faculty of Engineering, Universitas Negeri Surabaya, Surabaya, Indonesia.

**Email:** akbar.23335@mhs.unesa.ac.id

## Abstrak

Evaluasi prediksi PM2.5 per jam tidak sederhana. Model dapat terlihat baik apabila pengujian hanya dilakukan pada stasiun yang sudah digunakan saat training. Penelitian ini menguji apakah model regresi berbasis machine learning dapat memberikan hasil yang lebih baik daripada persistence pada horizon 1, 3, 6, dan 24 jam, menggunakan snapshot data OpenAQ dari Indonesia. Pipeline penelitian memanfaatkan riwayat PM2.5 dan fitur waktu siklik, Linear Regression dan Random Forest dari Spark MLlib, baseline persistence dan diurnal persistence, temporal cutoff dengan horizon embargo, serta evaluasi five-fold held-out station. Pada evaluasi held-out station, Random Forest menurunkan MAE dibandingkan persistence sebesar 3,5%, 14,0%, 23,6%, dan 6,5% untuk keempat horizon tersebut. Pada pengujian temporal pada periode yang lebih akhir, penurunannya masing-masing sebesar 3,9%, 14,8%, 24,1%, dan 7,0%. Seven-day moving-block bootstrap menghasilkan interval temporal-block yang tetap berada di atas nol pada seluruh horizon dan temporal split ketika dibandingkan dengan persistence. Hasil ini menunjukkan bahwa fitur yang diuji memberikan manfaat paling besar pada horizon 3–6 jam. Penelitian ini merupakan evaluasi empiris terhadap satu snapshot OpenAQ. Penelitian ini tidak mengusulkan algoritma forecasting baru dan tidak melakukan external validation untuk kualitas udara Indonesia.

**Kata Kunci:** prediksi antarstasiun, OpenAQ, PM2.5, persistence baseline, Random Forest

## Abstract (English)

Hourly PM2.5 forecasting is difficult to evaluate because a model can appear useful when tested only at stations seen during training. This study evaluates whether machine-learning regression provides improvement over persistence for 1-, 3-, 6-, and 24-hour horizons using an OpenAQ Indonesia snapshot. The pipeline uses historical PM2.5 and cyclic time features, Spark MLlib Linear Regression and Random Forest, persistence and diurnal persistence baselines, temporal cutoffs with horizon embargo, and five-fold held-out-station evaluation. Random Forest improves mean absolute error over persistence by 3.5%, 14.0%, 23.6%, and 6.5% across the four horizons in the held-out-station evaluation. In the later temporal test, the corresponding improvements are 3.9%, 14.8%, 24.1%, and 7.0%. A seven-day moving-block bootstrap produces positive temporal-block intervals relative to persistence across all horizons and temporal splits. The results indicate that the practical value of the tested features is strongest at 3–6 hours. The study is an empirical evaluation of an OpenAQ snapshot, not a new forecasting algorithm or external validation of Indonesian air quality.

**Keywords:** cross-station forecasting, OpenAQ, PM2.5, persistence baseline, Random Forest

## 1. PENDAHULUAN

PM2.5 merupakan salah satu indikator penting kualitas udara. Konsentrasinya dapat berubah cukup besar menurut waktu dan lokasi, dan hasil pengukurannya juga dipengaruhi oleh karakteristik sensor serta kondisi kalibrasi [1], [8]. Forecasting untuk jangka pendek dapat membantu pemantauan dan pengambilan keputusan operasional. Namun, evaluasi perlu membedakan performa pada stasiun yang sudah dikenal model dari performa pada stasiun yang tidak digunakan saat training. Model yang hanya bekerja baik pada stasiun yang pernah dilihat selama training belum tentu dapat bekerja dengan baik ketika diterapkan pada lokasi pemantauan lain.

Persistence merupakan baseline yang penting dalam konteks ini. Pada horizon pendek, observasi terakhir dapat menjadi prediksi yang kuat karena observasi PM2.5 yang berdekatan biasanya memiliki korelasi temporal. Oleh karena itu, model yang lebih kompleks seharusnya dinilai berdasarkan peningkatannya terhadap persistence, bukan hanya berdasarkan absolute error. Baseline same-hour-previous-day, yang dalam penelitian ini disebut diurnal persistence, memberikan pembanding tambahan ketika observasi yang diperlukan tersedia.

Penelitian sebelumnya telah menggunakan deep learning, Random Forest, hybrid model, spatiotemporal model, dan multiple stasiun untuk prediksi kualitas udara [2]–[7]. Namun, studi tersebut berbeda dalam resolusi waktu, variabel prediktor, cakupan wilayah, definisi target, dan rancangan validasi. Oleh sebab itu, nilai performanya tidak dapat dibandingkan langsung dengan hasil penelitian ini. Kombinasi beberapa horizon, persistence, dan beberapa stasiun dalam penelitian ini juga tidak diajukan sebagai kebaruan metodologis.

Penelitian ini berfokus pada satu pertanyaan empiris: seberapa besar peningkatan dibandingkan persistence yang dihasilkan oleh model regresi Spark MLlib ketika forecast diuji pada held-out stasiun dan pada blok waktu yang lebih akhir? Kontribusi penelitian ini dibatasi pada: (1) rancangan evaluasi yang terdokumentasi untuk satu snapshot OpenAQ Indonesia; (2) perbandingan Linear Regression dan Random Forest dengan persistence dan diurnal persistence pada empat horizon exact-hour; (3) hasil held-out station dengan mengeluarkan stasiun pengujian sepenuhnya dari training; dan (4) analisis robustness pada tingkat stasiun dan blok waktu yang memperhitungkan ketergantungan antarobservasi.

Penelitian ini tidak mengusulkan algoritma baru, tidak mengklaim bahwa Spark lebih unggul, dan tidak menganggap snapshot yang digunakan mewakili seluruh lokasi pemantauan di Indonesia. Pertanyaan penelitian yang dijawab adalah:

1. Apakah salah satu model regresi meningkatkan MAE dan RMSE dibandingkan persistence pada horizon 1, 3, 6, dan 24 jam?
2. Apakah peningkatan tersebut tetap terlihat ketika stasiun pengujian sepenuhnya dikeluarkan dari training?
3. Apakah peningkatan tersebut konsisten antarstasiun dan blok waktu?

## 2. BAHAN DAN METODE

### 2.1 Dataset dan snapshot OpenAQ

Dataset diperoleh melalui OpenAQ API v3 menggunakan resource sensor per jam `/v3/sensors/{sensor_id}/hours`, yang menyediakan nilai rata-rata per jam [9]. Snapshot raw lokal memuat 182.546 baris data dalam format long dari 83 lokasi OpenAQ, dengan rentang observasi 1 Januari 2025 sampai 2 Desember 2026 UTC. Dari jumlah tersebut, 175.586 baris memiliki parameter `pm25`. Setelah preprocessing, data yang digunakan untuk analisis mencakup 76 lokasi.

Snapshot ini didokumentasikan dalam `docs/openaq_snapshot_manifest.json`, yang memuat jumlah baris, rentang waktu, jumlah setiap parameter, ukuran file, dan hash SHA-256. File CSV raw tidak disertakan dalam Git. Metadata lokasi terkini untuk 83 lokasi diperoleh dari `/v3/lokasi/{location_id}` dan disimpan dalam `docs/openaq_location_metadata.json`. Metadata tersebut merupakan metadata saat query, bukan provenance historis. Karena CSV raw tidak menyimpan `sensor_id`, kandidat sensor saat ini tidak dapat dihubungkan secara pasti dengan setiap observasi historis.

Menurut dokumentasi OpenAQ, nilai per jam merupakan nilai rata-rata dari hasil pengukuran dan ketentuan lisensinya bergantung pada penyedia data asal [9]–[11]. Literatur tentang kualitas sensor juga menunjukkan bahwa pengukuran particulate matter perlu memperhatikan kalibrasi dan kondisi lingkungan [1], [8]. Oleh karena itu, penelitian ini melaporkan performa prediksi untuk snapshot yang digunakan dan tidak menafsirkan nilainya sebagai pengukuran dari reference monitor atau estimasi paparan populasi.

### 2.2 Preprocessing dan pembentukan fitur

Nilai null dan nilai negatif dihapus sebelum tabel analisis dibentuk. Data pengukuran kemudian dipivot sehingga setiap baris mewakili satu lokasi dan satu timestamp, sedangkan observed flag tetap dipertahankan sebelum imputation. PM2.5 target dan baseline harus berasal dari observasi yang tersedia; PM2.5 yang diimputasi tidak digunakan sebagai target atau baseline.

Untuk waktu asal (origin time) \(t\) dan horizon \(h\), target didefinisikan sebagai nilai PM2.5 yang teramati tepat pada \(t+h\). Pasangan data dibuang apabila target timestamp tidak sesuai dengan exact horizon atau salah satu PM2.5 observasi yang diperlukan tidak tersedia. Model menggunakan 13 prediktor: nilai PM2.5 saat ini, PM2.5 lag dan fitur selisih, fitur rolling 3, 6, dan 24 jam, fitur dispersion dan range berbasis rolling, serta fitur siklik untuk jam dan bulan. Jendela berbasis timestamp digunakan agar proses tidak mengasumsikan bahwa baris yang berurutan selalu merepresentasikan jam yang berurutan. Nilai fitur historis yang hilang diisi sesuai implementasi pada `src/spark/03_pm25_regression.py`.

### 2.3 Model dan baseline

Dua model regresi dari Spark MLlib dievaluasi:

- **Linear Regression:** `maxIter=50`, `regParam=0.1`.
- **Random Forest Regressor:** 80 trees, maximum depth 8, subsampling rate 0.8, seed 42.

Baseline utama adalah persistence, yang memprediksi target menggunakan nilai PM2.5 pada waktu asal. Diurnal persistence menggunakan nilai PM2.5 tepat 24 jam sebelum waktu asal. Baseline ini hanya dihitung ketika observasi tersebut tersedia. Pada horizon 24 jam, diurnal persistence dan persistence memiliki nilai yang sama pada pasangan data yang valid.

### 2.4 Evaluasi temporal dan held-out station

Untuk setiap horizon, forecast origin yang valid diurutkan berdasarkan waktu. Persentil ke-60 dan ke-80 digunakan sebagai batas waktu. Data training dibatasi hingga satu horizon sebelum batas waktu agar target training tidak melewati batas data untuk pengujian. Aturan ini membentuk horizon embargo. Rancangan berbasis urutan waktu ini mencegah observasi yang saling bergantung diperlakukan sebagai data yang dapat dipertukarkan; blocked validation umumnya lebih sesuai daripada random cross-validation untuk forecasting [12].

Dua pengujian temporal dilaporkan:

1. **Temporal middle:** data untuk training mencakup observasi sampai persentil ke-60 dengan embargo; forecast origin untuk pengujian berada setelah persentil ke-60 sampai dan termasuk persentil ke-80.
2. **Temporal late:** data untuk training mencakup observasi sampai persentil ke-80 dengan embargo; forecast origin untuk pengujian berada setelah persentil ke-80.

Pada evaluasi held-out station, stasiun yang memiliki pasangan data untuk pengujian yang valid setelah persentil ke-80 dibagi secara acak dengan seed 42 menjadi lima fold yang saling terpisah. Seluruh observasi dari held-out stasiun dikeluarkan dari data untuk training pada fold terkait. Setiap stasiun yang memenuhi syarat hanya muncul pada satu fold pengujian. Eksperimen terakhir mencakup 55 stasiun yang memenuhi syarat untuk setiap horizon.

### 2.5 Metrik dan analisis robustness

Metrik utama yang digunakan adalah mean absolute error (MAE) dan root mean square error (RMSE). Peningkatan relatif dihitung sebagai MAE skill:

\[
\mathrm{MAE\ skill}=1-\frac{\mathrm{MAE}_{model}}{\mathrm{MAE}_{baseline}}.
\]

Ketidakpastian pada tingkat stasiun dihitung menggunakan paired bootstrap resampling dengan stasiun sebagai unit sampling dan 2.000 replikasi. Pendekatan ini mencegah setiap observasi per jam dianggap sebagai replikasi yang independen. Analisis robustness temporal yang terpisah menjumlahkan absolute error berdasarkan stasiun dan tanggal, kemudian menjalankan seven-day moving-block bootstrap dengan 5.000 replikasi. Block resampling mempertahankan ketergantungan jangka pendek secara lebih eksplisit daripada resampling observasi individual secara independen [13]. Seluruh stasiun yang memiliki data pada tanggal sampel dipertahankan sebagai satu kelompok. Interval yang dihasilkan bersifat bersyarat pada stasiun dan tanggal uji yang dievaluasi; interval tersebut bukan interval external validation atau confidence interval untuk populasi nasional.

### 2.6 Alur penelitian

Alur penelitian ditunjukkan sebagai berikut:

```text
Snapshot data per jam OpenAQ
        ↓
Penyaringan kualitas dan observed flags
        ↓
Location–timestamp pivot dan feature construction
        ↓
Pemasangan target exact-horizon
        ↓
Temporal cutoff dan horizon embargo
        ├── Temporal middle dan late tests
        └── Lima held-out-station folds
                    ↓
        Linear Regression / Random Forest
                    ↓
        Persistence dan diurnal persistence
                    ↓
        MAE, RMSE, skill, dan station bootstrap
                    ↓
        Temporal-block bootstrap
```

Ilustrasi alur tersedia pada `reports/manuscript_figures/figure1_research_workflow.png`. Pada versi Word, caption ditempatkan di bawah gambar sesuai template MALCOM.

## 3. HASIL DAN PEMBAHASAN

### 3.1 Snapshot dan cakupan evaluasi

Snapshot raw memuat 83 lokasi dan 175.586 baris data PM2.5. Setelah preprocessing, data yang digunakan mencakup 76 lokasi. Exact-horizon pairing dan batas waktu pengujian menghasilkan 55 held-out stasiun yang memenuhi syarat untuk setiap horizon. Jumlah pasangan data untuk pengujian pada late temporal test adalah 31.967, 31.646, 31.419, dan 30.630 untuk horizon 1, 3, 6, dan 24 jam. Jumlah pasangan pada middle temporal test adalah 31.866, 31.522, 31.332, dan 30.543.

**Table 1. Dataset dan evaluation coverage.**

| Item | Nilai |
|---|---:|
| Raw baris dalam format long | 182.546 |
| Jumlah baris PM2.5 | 175.586 |
| Jumlah lokasi OpenAQ raw | 83 |
| Lokasi yang digunakan setelah preprocessing | 76 |
| Held-out stasiun yang memenuhi syarat per horizon | 55 |
| Horizon forecast | 1, 3, 6, 24 jam |
| Fold held-out station | 5 |
| Replikasi station bootstrap | 2.000 |
| Replikasi temporal-block bootstrap | 5.000 |

### 3.2 Hasil held-out station

**Table 2. Random Forest MAE skill pada lima fold held-out station.**

| Horizon | Rata-rata MAE skill | SD skill | Minimum | Maksimum | Positive station-CI lower bounds |
|---:|---:|---:|---:|---:|---:|
| 1 jam | 3,5% | 1,0% | 2,1% | 4,7% | 1/5 |
| 3 jam | 14,0% | 3,2% | 9,9% | 18,0% | 4/5 |
| 6 jam | 23,6% | 4,1% | 17,8% | 28,7% | 5/5 |
| 24 jam | 6,5% | 1,3% | 5,0% | 8,0% | 2/5 |

Random Forest menurunkan MAE dibandingkan persistence pada setiap horizon dalam held-out-station evaluation. Penurunan rata-rata terbesar terjadi pada horizon enam jam, kemudian tiga jam. Penurunan pada horizon satu jam relatif kecil, walaupun seluruh point estimate pada lima fold bernilai positif. Penurunan pada horizon 24 jam juga positif, tetapi kurang konsisten berdasarkan interval tingkat stasiun.

Dibandingkan dengan diurnal persistence, Random Forest menghasilkan mean MAE skill sebesar 46,2%, 15,7%, 7,1%, dan 6,5% untuk horizon 1, 3, 6, dan 24 jam. Nilai pada horizon satu jam tidak boleh ditafsirkan sebagai keunggulan universal terhadap semua baseline forecasting karena perhitungan dilakukan pada subset berpasangan ketika observasi 24 jam sebelumnya tersedia. Pada horizon 24 jam, kedua definisi persistence tersebut sama.

Gambar 2 menampilkan MAE skill Random Forest terhadap persistence pada held-out-station, temporal middle, dan temporal late evaluations. File gambar berada di `reports/manuscript_figures/figure2_mae_skill_by_horizon.png`.

### 3.3 Hasil evaluasi temporal

**Table 3. Random Forest temporal evaluation.**

| Horizon | Middle temporal MAE skill | Late temporal MAE skill | Middle vs diurnal | Late vs diurnal |
|---:|---:|---:|---:|---:|
| 1 jam | 6,8% | 3,9% | 52,1% | 46,3% |
| 3 jam | 16,0% | 14,8% | 24,4% | 16,3% |
| 6 jam | 23,2% | 24,1% | 13,5% | 7,5% |
| 24 jam | 8,7% | 7,0% | 8,7% | 7,0% |

Hasil temporal menunjukkan pola utama yang sama dengan held-out-station evaluation. Penurunan error terbesar pada kedua periode temporal terjadi pada horizon enam jam. Hasil periode akhir mendekati hasil periode tengah pada horizon tersebut, sedangkan penurunan pada horizon satu jam berkurang dari 6,8% menjadi 3,9%. Perbedaan ini menunjukkan bahwa performa tidak konstan sepanjang waktu, meskipun arah perbandingan terhadap persistence tetap positif pada pengujian temporal yang dilaporkan.

### 3.4 Hasil temporal-block bootstrap

**Table 4. Seven-day temporal-block 95% CI untuk Random Forest MAE skill terhadap persistence.**

| Horizon | Middle temporal CI | Late temporal CI | Positive fraction, middle | Positive fraction, late |
|---:|---:|---:|---:|---:|
| 1 jam | [4,1%, 9,1%] | [1,2%, 6,7%] | 1,0000 | 0,9986 |
| 3 jam | [11,4%, 20,1%] | [10,5%, 19,1%] | 1,0000 | 1,0000 |
| 6 jam | [17,3%, 28,7%] | [19,5%, 27,9%] | 1,0000 | 0,9848 |
| 24 jam | [4,1%, 12,9%] | [1,4%, 12,1%] | 1,0000 | 0,9926 |

Interval temporal-block tetap berada di atas nol pada rentang persentil yang dilaporkan, walaupun interval periode akhir pada horizon satu jam relatif dekat dengan nol. Hasil ini mendukung estimasi skill conditional yang positif pada tanggal uji yang diamati, tetapi tidak membuktikan bahwa interval yang sama akan berlaku pada periode baru, penyedia data baru, atau populasi pemantauan nasional.

Gambar 3 menampilkan seven-day temporal-block bootstrap intervals. Batang galat menunjukkan interval 95% conditional yang tersimpan pada `pm25_temporal_robustness_summary.csv`. File gambar berada di `reports/manuscript_figures/figure3_temporal_block_bootstrap_ci.png`.

### 3.5 Pembahasan

Hasil penelitian menjawab pertanyaan penelitian pertama secara positif untuk snapshot yang diuji: point estimate dan hasil temporal-block bootstrap sama-sama menunjukkan penurunan terhadap persistence pada keempat horizon untuk Random Forest. Besarnya penurunan bergantung pada horizon dan tidak bersifat monoton. Penurunan error mencapai nilai terbesar pada enam jam dan menurun pada 24 jam, yang menunjukkan bahwa fitur historis dan fitur siklik yang diuji paling bermanfaat pada horizon menengah dalam dataset ini.

Pertanyaan penelitian kedua dijawab melalui held-out-station design. Model dievaluasi pada stasiun yang sepenuhnya dikeluarkan dari training, dan penurunan error tetap positif pada setiap fold berdasarkan point estimate. Hal ini menunjukkan bahwa hasil tersebut tidak semata-mata disebabkan oleh pengujian pada stasiun yang sudah dikenal model. Namun, hasil ini bukan bukti bahwa model dapat digeneralisasi ke setiap stasiun di Indonesia karena stasiun yang memenuhi syarat berasal dari satu snapshot dengan ketersediaan data dan metadata yang beragam.

Pertanyaan penelitian ketiga dijawab melalui station-level bootstrap dan temporal-block analysis. Hasil tingkat stasiun paling konsisten pada horizon enam jam, sementara horizon satu dan 24 jam memiliki lebih sedikit fold dengan batas bawah yang positif. Hasil temporal-block juga positif, tetapi unit resampling yang digunakan adalah blok tanggal di dalam periode pengujian. Kedua analisis tersebut menjawab pertanyaan robustness yang berbeda dan tidak boleh diperlakukan sebagai replikasi independen.

### 3.6 Keterbatasan dan reproducibility

Beberapa keterbatasan membatasi interpretasi hasil. Pertama, snapshot raw tidak mempertahankan ID sensor sehingga metadata API saat ini tidak dapat menetapkan asal sensor historis untuk setiap baris. Kedua, OpenAQ menggabungkan data dari instrumen dan penyedia yang berbeda; informasi tentang kalibrasi, ketidakpastian pengukuran, dan kesetaraan dengan reference monitor tidak tersedia dalam analisis ini. Ketiga, exact-horizon pairing hanya memilih periode yang memiliki observasi pada origin dan target sehingga dapat menimbulkan bias cakupan. Keempat, temporal-block bootstrap bersifat bersyarat pada stasiun dan tanggal pengujian yang dievaluasi serta bukan external validation. Kelima, pemetaan literatur dalam repositori ini merupakan audit awal, bukan systematic review berbasis PRISMA.

Kode, aturan pembagian data, metrik, hasil tingkat stasiun, hasil agregasi station-day, data manifest, dan metadata saat query dipertahankan dalam repositori. Raw CSV tidak disertakan dalam Git karena ukuran file dan pertimbangan lisensi sumber data. Reproduksi penelitian memerlukan akses ke snapshot yang sama atau snapshot pengganti yang didokumentasikan secara eksplisit, environment proyek, serta pemenuhan ketentuan atribusi dan lisensi OpenAQ yang berlaku.

## 4. KESIMPULAN

Penelitian ini mengevaluasi regresi PM2.5 per jam pada horizon 1, 3, 6, dan 24 jam menggunakan snapshot OpenAQ Indonesia. Random Forest menurunkan MAE dibandingkan persistence pada lima held-out-station folds dan dua periode pengujian temporal. Penurunan paling kuat dan konsisten terjadi pada horizon tiga dan enam jam, dengan penurunan terbesar berdasarkan point estimate pada enam jam. Interval seven-day temporal-block bootstrap untuk perbandingan terhadap persistence tetap positif pada periode temporal yang dilaporkan, dengan kondisi terbatas pada stasiun dan tanggal pengujian yang dievaluasi.

Kontribusi penelitian ini adalah perbandingan empiris dan rancangan evaluasi, bukan algoritma forecasting baru. Hasil harus ditafsirkan sebagai bukti untuk snapshot dan stasiun yang memenuhi syarat yang digunakan, bukan sebagai klaim tentang performa forecasting kualitas udara nasional. Penelitian selanjutnya perlu mempertahankan provenance pada tingkat sensor, menambahkan periode pengujian yang dikumpulkan secara independen, dan melakukan validasi menggunakan reference monitor yang terdokumentasi dengan baik atau informasi kualitas dari masing-masing penyedia data.

## ACKNOWLEDGMENTS

**[Diisi hanya jika terdapat institusi atau funding agency yang secara langsung mendukung penelitian ini.]**

## REFERENSI

Urutan dan metadata referensi sama dengan versi English. Peta penggunaan setiap referensi tersedia pada `docs/reference_usage_map.md`.

[1] M. R. Giordano, C. Malings, S. N. Pandis, A. A. Presto, V. F. McNeill, D. M. Westervelt, M. Beekmann, and R. Subramanian, “From low-cost sensors to high-quality data: A summary of challenges and best practices for effectively calibrating low-cost particulate matter mass sensors,” *Journal of Aerosol Science*, vol. 158, Art. no. 105833, 2021, doi: 10.1016/j.jaerosci.2021.105833.

[2] P. Muthukumar, K. Nagrecha, D. Comer, C. F. Calvert, N. Amini, J. Holm, and M. Pourhomayoun, “PM2.5 air pollution prediction through deep learning using multisource meteorological, wildfire, and heat data,” *Atmosphere*, vol. 13, no. 5, Art. no. 822, 2022, doi: 10.3390/atmos13050822.

[3] D. Li, J. Liu, and Y. Zhao, “Prediction of multi-site PM2.5 concentrations in Beijing using CNN-Bi LSTM with CBAM,” *Atmosphere*, vol. 13, no. 10, Art. no. 1719, 2022, doi: 10.3390/atmos13101719.

[4] H. S. Kim, K. M. Han, J. Yu, J. Kim, K. Kim, and H. Kim, “Development of a CNN+LSTM hybrid neural network for daily PM2.5 prediction,” *Atmosphere*, vol. 13, no. 12, Art. no. 2124, 2022, doi: 10.3390/atmos13122124.

[5] X. Ma, T. Chen, R. Ge, F. Xv, C. Cui, and J. Li, “Prediction of PM2.5 concentration using spatiotemporal data with machine learning models,” *Atmosphere*, vol. 14, no. 10, Art. no. 1517, 2023, doi: 10.3390/atmos14101517.

[6] M. W. M. Esager and K. D. Ünlü, “Forecasting air quality in Tripoli: An evaluation of deep learning models for hourly PM2.5 surface mass concentrations,” *Atmosphere*, vol. 14, no. 3, Art. no. 478, 2023, doi: 10.3390/atmos14030478.

[7] R. Rakholia, Q. Le, K. Vu, B. Q. Ho, and R. S. Carbajo, “Accurate PM2.5 urban air pollution forecasting using multivariate ensemble learning accounting for evolving target distributions,” *Chemosphere*, vol. 364, Art. no. 143097, 2024, doi: 10.1016/j.chemosphere.2024.143097.

[8] A. Kar, M. Ahmed, A. A. May, and H. T. K. Le, “High spatio-resolusi waktu predictions of PM2.5 using low-cost sensor data,” *Atmospheric Environment*, vol. 326, Art. no. 120486, 2024, doi: 10.1016/j.atmosenv.2024.120486.

[9] OpenAQ, “Measurements,” OpenAQ Documentation. [Online]. Available: https://docs.openaq.org/resources/hasil pengukuran. [Accessed: Dec. 9, 2026].

[10] OpenAQ, “Frequently Asked Questions,” OpenAQ Documentation. [Online]. Available: https://docs.openaq.org/about/faq. [Accessed: Dec. 9, 2026].

[11] OpenAQ, “Licenses,” OpenAQ Documentation. [Online]. Available: https://docs.openaq.org/resources/licenses. [Accessed: Dec. 9, 2026].

[12] S. Liu and D. J. Zhou, “Using cross-validation methods to select time series models: Promises and pitfalls,” *British Journal of Mathematical and Statistical Psychology*, vol. 77, no. 2, pp. 337–355, 2024, doi: 10.1111/bmsp.12330.

[13] Ł. Sroka, “Applying block bootstrap methods in silver prices forecasting,” *Econometrics. Ekonometria. Advances in Applied Data Analysis*, vol. 26, no. 2, 2022, doi: 10.15611/eada.2022.2.02.

## AUTHOR BIBLIOGRAPHY

### Akbar Rezy Hanara Setiyawan

**[Insert author photo.]**  
NIM: 23051204335. [Tuliskan biography singkat yang mencakup affiliation, research interests, dan relevant experience.]

### Erkhamuddin Abadan

**[Insert author photo.]**  
NIM: 23051204333. [Tuliskan biography singkat yang mencakup affiliation, research interests, dan relevant experience.]

### Sakti Maulana Hidayatullah

**[Insert author photo.]**  
NIM: 23051204322. [Tuliskan biography singkat yang mencakup affiliation, research interests, dan relevant experience.]

### Rizqi Sabililhaq

**[Insert author photo.]**  
NIM: 23051204345. [Tuliskan biography singkat yang mencakup affiliation, research interests, dan relevant experience.]

## Checklist Pengumpulan

- [x] Nama author dan NIM dicatat.
- [x] Affiliation, corresponding author, dan email diisi.
- [x] Struktur versi Indonesia disamakan dengan versi English.
- [x] Gambar workflow, MAE skill, dan temporal-block bootstrap disiapkan dari hasil eksperimen yang tersimpan.
- [ ] Mengisi biografi author dan foto author.
- [ ] Mengubah tabel ke format Word MALCOM.
- [ ] Melakukan final verification seluruh citation dan reference melalui publisher/DOI record.
- [ ] Menambahkan original-provider attribution sesuai OpenAQ metadata dan source terms.
- [ ] Memeriksa panjang manuscript 6–11 halaman setelah format Word.
- [ ] Melengkapi dan menandatangani `Publication Ethics Statement.docx` setelah seluruh author menyetujuinya.
