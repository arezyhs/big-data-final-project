# RANCANGAN PENELITIAN & PROJECT BRIEF: KLASIFIKASI KUALITAS UDARA MENGGUNAKAN ARSITEKTUR APACHE HADOOP DAN SPARK MLLIB

**Mata Kuliah:** Big Data (Program Studi S1 Informatika, Universitas Negeri Surabaya)  
**Kelompok:** 8 (Topik: Kualitas Udara)  
**Target Luaran:** Kode Program Terdistribusi, Demonstrasi Sistem, & Draf Artikel Ilmiah (Format Jurnal)  
**Anggota Tim:**
1. **Akbar Rezy HS** (NIM: 335) — *MLlib Pipeline, Eksperimen Skala & Arsitektur Sistem*
2. **Erkhamudin Abaddan** (NIM: 333) — *Data Ingestion (API) & Manajemen HDFS*
3. **Sakti Maulana Hidayatullah** (NIM: 322) — *Spark Data Preprocessing & Eksplorasi (Spark SQL)*
4. **Rizqi Sabillil Haq** (NIM: 345) — *Evaluasi Model, Penyusunan Artikel & Dokumentasi*

---

## 1. Latar Belakang
Pemantauan kualitas udara berbasis stasiun sensor menghasilkan deret waktu (*time-series*) berfrekuensi tinggi dengan volume data yang terus bertambah dan sering kali mengandung nilai hilang (*missing values*) akibat gangguan perangkat keras maupun transmisi. Pemrosesan data sensor multivariat semacam ini membutuhkan arsitektur komputasi terdistribusi agar proses agregasi, pembersihan, dan pemodelan tetap efisien saat skala data meningkat.

Meskipun berbagai studi terdahulu telah mengeksplorasi *machine learning* untuk prediksi maupun klasifikasi kualitas udara, sebagian besar masih berjalan pada lingkungan *single-node* (non-terdistribusi), mengevaluasi data tanpa uji skalabilitas volume, atau langsung mengklasifikasikan label dari fitur pada waktu yang sama ($t$) sehingga rentan terhadap *data leakage*. Oleh karena itu, penelitian ini merancang dan mengevaluasi *pipeline* komputasi terdistribusi ujung-ke-ujung (*end-to-end*) berbasis **Apache Hadoop (HDFS)**, **Apache Spark (PySpark & Spark SQL)**, dan **Spark MLlib (`LinearSVC`)** pada data sensor riil per jam dari **OpenAQ API v3** dengan skema prediksi horizon waktu $t+1$.

---

## 2. Tinjauan Pustaka & Jurnal Baseline (Q1–Q4, 5 Tahun Terakhir: 2021–2026)

Berikut adalah enam artikel jurnal terindeks bereputasi (Q1–Q4 / SINTA 2) dari lima tahun terakhir yang menjadi landasan teori, pembanding metode, serta dasar identifikasi *research gap* penelitian ini:

| No | Penulis & Tahun | Judul Artikel | Jurnal & Kuartil | Metode / Fokus | Keterbatasan (*Research Gap*) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Karmoude et al. (2025)** | *Machine learning for air quality prediction and data analysis: Review on recent advancements, challenges, and outlooks* | *Science of The Total Environment* (**Q1**), DOI: `10.1016/j.scitotenv.2025.180593` | Tinjauan sistematis ML/DL untuk analisis dan prediksi kualitas udara | Menyoroti tantangan *missing values* dan perlunya evaluasi terstandar, namun belum menguji implementasi *pipeline* Hadoop–Spark secara empiris |
| 2 | **Tırınk (2025)** | *Machine learning-based forecasting of air quality index under long-term environmental patterns: A comparative approach with XGBoost, LightGBM, and SVM* | *PLOS ONE* (**Q1**), DOI: `10.1371/journal.pone.0334252` | Perbandingan XGBoost, LightGBM, dan **SVM** pada pola AQI jangka panjang | Eksekusi dilakukan secara *single-node* tanpa arsitektur HDFS/Spark dan tanpa uji skalabilitas waktu eksekusi |
| 3 | **Sahu et al. (2024)** | *Multimodal Imputation-Based Multimodal Autoencoder Framework for AQI Classification and Prediction of Indian Cities* | *IEEE Access* (**Q1/Q2**), DOI: `10.1109/ACCESS.2024.3438573` | Imputasi data sensor yang jarang (*sparse*) dan klasifikasi AQI | Fokus pada arsitektur *deep learning* lokal, belum mengevaluasi efisiensi pemrosesan terdistribusi pada *cluster* |
| 4 | **Shih, To, Nguyen, Wu, & You (2021)** | *Design of a Spark Big Data Framework for PM2.5 Air Pollution Forecasting* | *Int. J. Environ. Res. Public Health* (MDPI, **Q2**), DOI: `10.3390/ijerph18137087` | Framework Big Data **Apache Spark** untuk *forecasting* $\text{PM}_{2.5}$ (Linear Regression, RF, GBDT) | Berfokus pada tugas regresi polutan tunggal ($\text{PM}_{2.5}$), bukan klasifikasi status kualitas udara multivariat berbasis `LinearSVC` |
| 5 | **MDPI Mathematics (2023)** | *EVCA Classifier: A MCMC-Based Classifier for Analyzing High-Dimensional Big Data* | *Mathematics* (MDPI, **Q1/Q2**), DOI: `10.3390/math11163462` | Klasifikasi biner data kualitas udara per jam berskala besar dengan **PySpark** | Menggunakan pendekatan probabilistik MCMC; belum membandingkan kestabilan *margin* **LinearSVC** dengan skema horizon $t+1$ |
| 6 | **Widyarini & Purnomo (2024)** | *Air Quality Prediction Using the Support Vector Machine Algorithm* | *J. Information Systems and Informatics* (**SINTA 2 / Q3–Q4**), DOI: `10.51519/journalisi.v6i2.705` | Penerapan **SVM** pada data polutan ($\text{PM}_{10}, \text{O}_3, \text{NO}_2, \text{CO}$) | Ukuran dataset terbatas, tidak menggunakan pemrosesan paralel Spark MLlib, dan belum menguji prediksi $t+1$ untuk mitigasi *data leakage* |

### Posisi Penelitian (*Novelty / Contribution*)
Berdasarkan pemetaan jurnal baseline di atas, penelitian Kelompok 8 memposisikan diri pada irisan:
1. **Arsitektur End-to-End Hadoop + Spark:** Mengintegrasikan akuisisi data riil **OpenAQ API v3** (2025–2026) ke **HDFS**, prapemrosesan & 3+ analisis **Spark SQL**, hingga pemodelan **Spark MLlib**.
2. **Mitigasi *Data Leakage* dengan Horizon $t+1$:** Memprediksi status kualitas udara **1 jam berikutnya ($t+1$)** dari fitur multivariat jam saat ini ($t$), bukan klasifikasi deterministik pada waktu yang sama.
3. **Evaluasi Skalabilitas `LinearSVC`:** Mengukur perubahan *Accuracy, Precision, Recall, F1-Score*, dan *wall-clock execution time* pada **25%**, **50%**, dan **100%** volume dataset.

---

## 3. Rumusan Masalah & Tujuan Penelitian

### A. Rumusan Masalah
1. Bagaimana merancang dan mengimplementasikan *pipeline* akuisisi data kualitas udara riil per jam (2025–2026) dari OpenAQ API v3 ke dalam penyimpanan terdistribusi **HDFS** serta melakukan restrukturisasi (*pivoting*) dan pembersihan data multivariat menggunakan **Apache Spark**?
2. Bagaimana karakteristik pola spasial, pola temporal/diurnal, dan distribusi kejadian polusi ekstrem (*Tidak Sehat*) pada data pemantauan udara menggunakan **Spark SQL**, serta bagaimana memformulasi target klasifikasi biner berbasis horizon waktu $t+1$ untuk mencegah *data leakage*?
3. Bagaimana performa klasifikasi (*Accuracy, Precision, Recall, F1-Score*) dan skalabilitas waktu eksekusi algoritma **Linear Support Vector Classifier (`LinearSVC`)** pada **Spark MLlib** ketika diuji pada proporsi volume data **25%**, **50%**, dan **100%**?

### B. Tujuan Penelitian
1. Membangun *pipeline* akuisisi data sensor kualitas udara riil per jam dari **OpenAQ API v3** ke **HDFS**, diikuti prapemrosesan terdistribusi (*pivoting* format *long-to-wide*, validasi nilai negatif, deduplikasi, dan imputasi median per stasiun) menggunakan **PySpark**.
2. Mengidentifikasi pola spasial, temporal/diurnal, dan frekuensi kejadian ekstrem melalui minimal tiga query **Spark SQL**, serta mengonstruksi label biner kualitas udara mengacu ambang batas baku mutu (ISPU KLHK / US EPA) dengan pergeseran horizon $t+1$.
3. Mengevaluasi performa klasifikasi dan efisiensi waktu komputasi model **`LinearSVC`** di **Spark MLlib** pada uji skalabilitas **25%**, **50%**, dan **100%** dataset untuk menghasilkan temuan empiris yang dituangkan ke dalam draf artikel ilmiah.

---

## 4. Spesifikasi Dataset & Metode Akuisisi
* **Sumber Data:** OpenAQ API v3 (`https://api.openaq.org/v3`) — agregator data pemantauan kualitas udara terbuka berskala global.
* **Sifat Data:** 100% data pengukuran sensor fisik riil (*non-synthetic*), ditarik pada resolusi per jam (*hourly measurements*) untuk rentang waktu **2025 – 2026**.
* **Cakupan Spasial & Volume Aktual:** Stasiun aktif di Indonesia (`iso=ID`) yang memenuhi durasi minimal $\ge 100$ jam (stasiun pendek $<100$ jam dan stasiun anomali salah tag negara dibuang saat *cleaning*), menghasilkan **182.546 baris mentah** (*long format*, 12,09 MB) dan **165.667 baris bersih** setelah *pivoting*, pembersihan anomali, validasi jarak jam eksak, dan pelabelan $t+1$. Distribusi final: **98.943 baris (59,7%) kelas Baik** dan **66.724 baris (40,3%) kelas Tidak Sehat** (tetap melampaui target 50.000–150.000+ baris).
* **Atribut Utama:** `timestamp` (UTC), `location_id`, `location_name`, `city`, `country`, polutan yang terukur ($\text{PM}_{2.5}$ dominan; $\text{PM}_{10}$ dan $\text{O}_3$ sangat jarang; $\text{NO}_2$, $\text{SO}_2$, $\text{CO}$ tidak dilaporkan oleh stasiun Indonesia periode ini), serta fitur temporal/lag hasil rekayasa (`hour_utc`, `month_utc`, `pm25_lag1`, `pm25_diff1`).
* **Lisensi & Kepatuhan:** Menggunakan akses terautentikasi melalui *API Key* resmi OpenAQ (`X-API-Key`), mematuhi *rate limiting* (60 request/menit, 2.000 request/jam) serta pemecahan kueri per kuartal, dan mencantumkan atribusi sumber terbuka **CC-BY 4.0** / penyedia stasiun asal.

---

## 5. Arsitektur Sistem & Alur Pemrosesan (*End-to-End Pipeline*)

```text
+-------------------------------------------------------------------------+
| 1. DATA ACQUISITION (src/ingestion/ingest_openaq.py)                    |
|    - Ekstraksi data riil per jam (2025-2026) via OpenAQ API v3          |
|    - Output awal: data/raw/openaq_raw.csv (format long)                 |
+-------------------------------------------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 2. DISTRIBUTED STORAGE (Hadoop Distributed File System / HDFS)          |
|    - Direktori: /user/kelompok8/air_quality/raw/                        |
|    - Unggah via docker exec kelompok8-namenode hdfs dfs -put            |
+-------------------------------------------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 3. DATA PROCESSING & EDA (src/spark/preprocessing_eda.py)               |
|    - Read CSV dari HDFS -> Pivot parameter menjadi format tabular lebar |
|    - Cleaning: filter nilai (<0), deduplikasi, min 1 polutan, med. imp. |
|    - Labeling: ambang batas ISPU/EPA & pergeseran horizon waktu (t+1)   |
|    - 3 Query Eksploratif menggunakan Spark SQL (Spasial, Temporal, Ekst)|
+-------------------------------------------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 4. FEATURE ENGINEERING & MODELING (src/spark/mllib_pipeline.py)         |
|    - VectorAssembler -> StandardScaler (Z-score normalization)          |
|    - Split Data (80% Train : 20% Test)                                  |
|    - Algoritma Utama: LinearSVC (Spark MLlib)                           |
+-------------------------------------------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 5. SCALABILITY EXPERIMENT, EVALUATION & OUTPUT                          |
|    - Uji Skala Data: 25%, 50%, dan 100% dataset                         |
|    - Metrik: Accuracy, Precision, Recall, F1-Score & Execution Time (s) |
|    - Opsional: Simpan sampel prediksi JSON ke MongoDB (mongo_sink.py)   |
|    - Luaran: Kode Program, Demo, & Draf Artikel Ilmiah (Bahasa Indonesia)|
+-------------------------------------------------------------------------+
```

---

## 6. Rincian Implementasi Teknis

### A. Lingkungan Eksekusi & Penyimpanan (Docker + HDFS)
Pipeline dijalankan pada cluster Docker terisolasi (`docker-compose.yml`, network `kelompok8-net`): `kelompok8-namenode`, `kelompok8-datanode`, `kelompok8-spark-master`, `kelompok8-spark-worker`, dan `kelompok8-mongo`. Dataset mentah diunggah ke HDFS `/user/kelompok8/air_quality/raw/openaq_raw.csv` dan dibaca langsung oleh Apache Spark melalui protokol `hdfs://kelompok8-namenode:9000/...`.

### B. Prapemrosesan, Rekayasa Fitur, & Pelabelan di Apache Spark
1. **Restrukturisasi (*Pivoting*):** Mengelompokkan data berdasarkan `(timestamp, location_id, location_name, city, country)` dan melakukan `pivot("parameter")` menjadi kolom $[\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3]$. Sebelum imputasi, setiap polutan diberi flag `*_observed` agar nilai hasil imputasi tidak diperlakukan sebagai pengukuran nyata.
2. **Validasi & Pembersihan:** Menghapus duplikasi `(timestamp, location_id)`, menyaring nilai negatif ($x < 0$), membuang stasiun anomali salah tag negara & stasiun berdurasi $< 100$ jam, mempertahankan baris dengan minimal 1 polutan aktif, dan mengimputasi nilai median per stasiun (`percentile_approx`). **Label hanya dibentuk dari polutan yang terukur**, bukan dari nilai imputasi.
3. **Rekayasa Fitur & Konstruksi Label ($t+1$):**
   * Menambahkan fitur `hour_utc`, `month_utc`, `pm25_lag1` ($\text{PM}_{2.5}$ pada $t-1$), dan `pm25_diff1` ($\text{PM}_{2.5}(t) - \text{PM}_{2.5}(t-1)$).
   * **Seleksi fitur berbasis cakupan:** kandidat polutan hanya dipakai jika terukur pada minimal **10%** baris. Pada data bersih, PM2.5 terukur **100%**, tetapi PM10 hanya **0,41%** dan O3 **0,52%**; keduanya dieksklusi. Daftar fitur final beserta alasannya dicatat di `data/processed/feature_quality.csv`.
   * **Mitigasi *Data Leakage*:** `pm25_lag1` dan target `label` hanya diambil jika pasangan waktunya **tepat 1 jam** (`unix_timestamp(t±1) - unix_timestamp(t) = 3600`). Dari 170.052 transisi jam, **98,49%** tepat 1 jam dan **1,51%** melompati *gap* sehingga dibuang; label benar-benar merepresentasikan $t+1$ jam, bukan sekadar baris berikutnya.
   * **Kelas `0` (Baik):** $\text{PM}_{2.5} \le 35.4\ \mu\text{g/m}^3$ dan $\text{PM}_{10} \le 50.0\ \mu\text{g/m}^3$ (nilai final mengikuti `data_quality_report.csv`).
   * **Kelas `1` (Tidak Sehat):** Melebihi salah satu ambang batas di atas (nilai final mengikuti `data_quality_report.csv`).

### C. Analisis Eksploratif (Spark SQL)
1. **Agregasi Spasial:** Rata-rata, standar deviasi, dan maksimum $\text{PM}_{2.5}$ per stasiun/kota (`eda_spatial.csv`). Agregat hanya memakai nilai yang benar-benar terukur, bukan hasil imputasi. Karena itu $\text{PM}_{10}$ hanya terisi untuk 3 stasiun yang punya sensornya (Qoryah Darussalam, Depok, Wedomartani), dan stasiun lain bernilai kosong.
2. **Pola Diurnal & Temporal:** Rata-rata polutan berdasarkan `MONTH(timestamp)` dan `HOUR(timestamp)` (`eda_temporal.csv`).
3. **Distribusi Kejadian Ekstrem:** Frekuensi dan persentase jam berstatus *Tidak Sehat* per lokasi pemantauan (`eda_extreme.csv`).

### D. Pemodelan & Skenario Eksperimen (Spark MLlib)
* **Transformasi Fitur:** `VectorAssembler` $\rightarrow$ `StandardScaler` ($\mu = 0, \sigma = 1$) karena optimasi *margin* `LinearSVC` sensitif terhadap perbedaan skala antar-fitur.
* **Seleksi Fitur:** Fitur polutan dengan cakupan observasi $<10\%$ (PM10, O3) tidak dipakai; daftar final dan alasannya tersimpan di `feature_quality.csv`.
* **Warm-up JVM:** Satu fit kecil dijalankan sebelum pengukuran agar waktu eksekusi tidak didominasi *startup* Spark/JVM.
* **Uji Skalabilitas:** Split kronologis 80:20 dilakukan sekali pada data penuh; `LinearSVC` dilatih pada **25%**, **50%**, dan **100%** subset train/test yang sama.
* **Perbandingan Algoritma:** Membandingkan `LinearSVC` dengan `LogisticRegression`, `RandomForestClassifier`, dan `GBTClassifier` pada 100% data train/test (angka final mengikuti `model_comparison.csv`).

---

## 7. Ringkasan Hasil Eksperimen (*Time-Based Split* Kronologis 80:20)

### A. Hasil Uji Skalabilitas `LinearSVC`
| Skala | Total Baris | Waktu rata-rata ± std (s, 5 ulangan) | Accuracy | F1-Score |
| :---: | :---: | :---: | :---: | :---: |
| **25%** | 41.404 | 5.097 ± 1.237 | 0.8932 | 0.8910 |
| **50%** | 83.073 | 3.983 ± 0.962 | 0.8939 | 0.8922 |
| **100%** | 165.667 | 7.067 ± 0.808 | 0.8946 | 0.8929 |

Sumber: `data/processed/evaluation/scalability_summary.csv` (rata-rata 5 ulangan setelah warm-up JVM). Skala 25% justru lebih lambat dari 50% dan 100%. Pola ini konsisten (juga muncul pada run lokal), bukan noise acak: jumlah iterasi `LinearSVC` sama (30) di semua skala, dan urutan eksekusi tidak berpengaruh. Pada volume ini waktu eksekusi didominasi *overhead* Spark, bukan jumlah data. Tabel ini tidak dipakai untuk klaim *speedup*. Accuracy dan F1 stabil di semua skala.

### B. Perbandingan 4 Model Spark MLlib (100% Data, `t+1`)
| Metode | Accuracy | F1 (weighted) | Precision *Tidak Sehat* | Recall *Tidak Sehat* | ROC-AUC | Δ Accuracy vs Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: persistence | 0.8911 | 0.8910 | 0.7990 | 0.7986 | – | 0 |
| Baseline: kelas mayoritas | 0.7292 | 0.6150 | 0.0000 | 0.0000 | – | −16,18 poin |
| **`LinearSVC`** *(Utama)* | 0.8946 | 0.8929 | **0.8378** | 0.7574 | 0.9473 | +0,35 poin |
| **`LogisticRegression`** | 0.8966 | 0.8958 | 0.8230 | 0.7873 | 0.9480 | +0,55 poin |
| **`RandomForest`** | 0.9015 | **0.9014** | 0.8193 | **0.8160** | 0.9531 | +1,04 poin |
| **`GBTClassifier`** | **0.9016** | 0.9012 | 0.8273 | 0.8046 | **0.9547** | +1,06 poin |

Sumber: `data/processed/evaluation/evaluation_detailed.csv` (data uji 33.245 baris, 27,1% *Tidak Sehat*). **Persistence** menebak status jam depan sama dengan status jam sekarang, tanpa ML. Keempat model hanya unggul 0,35–1,06 poin dari baseline ini, jadi akurasi ~0,90 sebagian besar berasal dari *persistence* PM2.5. Precision dan recall dihitung untuk kelas *Tidak Sehat*. *Weighted recall* tidak dilaporkan karena nilainya selalu sama dengan accuracy. Waktu latih + prediksi setelah warm-up (`model_comparison.csv`): `LinearSVC` 5,097 s, `LogisticRegression` 1,624 s, `RandomForest` 9,296 s, `GBTClassifier` 12,099 s.

### C. Hasil Uji Multi-Horizon 4 Model (`t+1`, `t+3`, `t+6`, `t+24` Jam)
| Horizon | `LinearSVC` (Acc / F1) | `LogisticRegression` (Acc / F1) | `RandomForest` (Acc / F1) | `GBTClassifier` (Acc / F1) |
| :---: | :---: | :---: | :---: | :---: |
| **$t+1$ jam** | 0.8946 / 0.8929 | 0.8966 / 0.8958 | **0.9026 / 0.9023** | 0.9020 / 0.9014 |
| **$t+3$ jam** | 0.8134 / 0.8092 | 0.8130 / 0.8105 | **0.8409 / 0.8375** | 0.8405 / 0.8342 |
| **$t+6$ jam** | 0.7777 / 0.7604 | 0.7739 / 0.7635 | **0.8113 / 0.8025** | 0.8077 / 0.7909 |
| **$t+24$ jam (besok)** | 0.8208 / 0.8099 | **0.8244 / 0.8174** | 0.8212 / 0.8086 | 0.8077 / 0.7861 |

Jumlah baris valid per horizon: **t+1 = 165.667**, **t+3 = 164.644**, **t+6 = 163.701**, **t+24 = 160.716**.

### D. Catatan Metodologi & Keterbatasan
* **Validasi jarak jam eksak.** `pm25_lag1` dan label $t+h$ hanya dipakai jika pasangan waktunya tepat $h$ jam. Dari 170.052 transisi jam, **98,49%** tepat 1 jam dan **1,51%** melompati *gap* sehingga dibuang. Tidak ada label yang sebenarnya berasal dari $t+2$ atau lebih.
* **Cakupan fitur.** PM2.5 terukur pada **100%** baris final, sedangkan PM10 hanya **0,41%** dan O3 **0,52%**; keduanya dieksklusi dari model (ambang 10%). Audit lengkap ada di `feature_quality.csv`.
* **Multi-horizon.** Label $t+h$ dihitung dari basis fitur penuh 170.128 baris (`air_quality_base.parquet`), sehingga horizon $t+3/t+6/t+24$ tidak bias oleh filter label $t+1$. Untuk $t+1$, jumlah baris tetap 165.667 seperti eksperimen utama; rincian tiap horizon ada di `horizon_metrics.csv`. Waktu eksekusi pada uji ini tidak dipakai untuk klaim skalabilitas karena model pertama tiap horizon memuat overhead *first-fit*. Angka $t+1$ berasal dari run terpisah sehingga dapat berbeda pada digit terakhir.
* **Waktu eksekusi.** Cluster hanya memakai satu worker (2 core, 2 GB) dan warm-up JVM dijalankan sebelum pengukuran. Metrik waktu adalah *wall-clock* pipeline pada lingkungan terbatas, bukan *strong scaling* ideal.
* **Akurasi.** Target $t+1$ sangat berkorelasi dengan kondisi $t$, sehingga skor sekitar 0,89–0,90 sebagian besar mencerminkan *persistence* PM2.5, bukan bukti kausalitas.
* **Embargo pada batas split.** Label baris jam $t$ berasal dari jam $t+h$, sehingga baris latih dalam $h$ jam terakhir sebelum batas split sebenarnya berlabel status di periode uji (0,04% data latih untuk $t+1$, 0,92% untuk $t+24$). Baris tersebut kini dibuang dari data latih (`time_based_split(..., horizon_hours=h)`). Tabel di atas masih berasal dari run sebelum embargo dan akan sedikit berubah setelah pipeline dijalankan ulang.
* **Komposisi data uji.** Split kronologis menempatkan sekitar 4 November–2 Desember 2026 sebagai data uji. Sekitar 86% baris ujinya berasal dari stasiun Bali, Jabodetabek dan Sumatera masing-masing di bawah 6%, dan DIY & Jateng tidak ada sama sekali. Proporsi *Tidak Sehat* di data uji sekitar 27%, sedangkan di data latih 44%. Metrik gabungan karena itu lebih mencerminkan Bali pada bulan November; rincian per region ada di `data/processed/evaluation/evaluation_by_region.csv`.
* **Batas split deterministik.** Cutoff 80% dihitung dengan kuantil eksak (`approxQuantile(..., 0.0)`). Sebelumnya toleransi 0,001 membuat cutoff bergeser hingga ±3 jam antar-run, sehingga `model_comparison.csv` (132.473 baris latih) dan `evaluation_detailed.csv` (132.422) memakai split yang sedikit berbeda.
* **Ambang label.** 35,4 µg/m³ untuk PM2.5 adalah batas atas kategori *Moderate* US EPA, sedangkan 50 µg/m³ untuk PM10 adalah batas kategori *Baik* ISPU (padanan EPA-nya 154 µg/m³). Keduanya standar rata-rata 24 jam yang di sini diterapkan pada data per jam. Karena PM10 hanya terukur pada 0,41% baris, label praktis ditentukan oleh PM2.5.
* **Stempel waktu.** Kolom `timestamp` berasal dari `period.datetimeTo` OpenAQ (akhir periode), sehingga rata-rata jam 00:00–01:00 tercatat sebagai pukul 01:00. Pola diurnal perlu dibaca dengan pergeseran ini.
* **Nilai ekstrem tidak difilter.** Contohnya USU (680–767 µg/m³) dan lonjakan di stasiun Palembang pada September 2026 (hingga ~595 µg/m³). Nilai ini diperlakukan sebagai pengukuran valid karena tidak ada dasar untuk membedakan kejadian nyata (mis. asap kebakaran) dari galat sensor.
* **Fitur efektif.** NO2, SO2, dan CO tidak tersedia, sedangkan PM10 dan O3 terukur di bawah 1% baris. Model karena itu hanya memakai PM2.5 (nilai, lag, selisih) dan fitur waktu, sehingga klasifikasinya pada praktiknya univariat. `hour_utc` dan `month_utc` dipakai sebagai angka linear (bukan siklik).

### E. Artefak Lokal Siap Pakai (Cadangan Non-HDFS)
* **Notebook Interaktif:** `notebooks/AirQuality_BigData_Pipeline.ipynb`
* **Grafik 300 DPI:** `reports/figures/fig1_*.png` s.d. `fig6_*.png`
* **Dataset & Metrik:** `data/processed/air_quality_clean.csv`, `data/processed/eda/*.csv`, `data/processed/scalability_metrics.csv`, `data/processed/model_comparison.csv`, `data/processed/horizon_metrics.csv`, `data/processed/data_quality_report.csv`, `data/processed/feature_quality.csv`, serta hasil evaluasi lanjutan di `data/processed/evaluation/` (baseline, confusion matrix, AUC, feature importance, skalabilitas berulang)
* **MongoDB:** 100 dokumen prediksi terverifikasi di `kelompok8_air_quality.predictions`.

---

## 8. Struktur Draf Artikel Ilmiah (Mengacu Panduan Bagian 8)
Seluruh artikel ditulis dalam **Bahasa Indonesia** dengan sistematika:
1. **Judul:** Spesifik mencerminkan masalah, metode (`LinearSVC`, Hadoop/Spark), dan konteks data (OpenAQ).
2. **Abstrak:** Ringkasan masalah, tujuan, metode, hasil utama (metrik & waktu eksekusi), dan kesimpulan.
3. **Pendahuluan:** Latar belakang, rumusan masalah, tinjauan jurnal baseline Q1–Q4 (2021–2026), *research gap*, dan tujuan penelitian.
4. **Metode Penelitian:** Sumber data OpenAQ v3 & lisensi, arsitektur HDFS–Spark, prapemrosesan & pelabelan $t+1$, `LinearSVC`, dan rancangan uji skalabilitas 25%/50%/100%.
5. **Hasil dan Pembahasan:** Karakteristik dataset, hasil 3 query Spark SQL EDA, bukti implementasi HDFS–Spark–MLlib, tabel evaluasi model & uji skalabilitas, serta interpretasi.
6. **Kesimpulan:** Jawaban atas 3 rumusan masalah, kontribusi, keterbatasan, dan peluang pengembangan.
7. **Daftar Pustaka:** Referensi jurnal baseline Q1–Q4 dan dokumentasi resmi teknologi.

---

## 9. Daftar Pustaka & Referensi

### A. Jurnal Ilmiah Baseline (Q1–Q4, 2021–2026)
1. Karmoude, M., Munhungewarwa, B., Chiraira, I., Mckenzie, R., Kong, J., Smith, B., Ayana, G., Njara, N., Mathaha, T., Kumar, M., & Mellado, B. (2025). *Machine learning for air quality prediction and data analysis: Review on recent advancements, challenges, and outlooks*. **Science of The Total Environment** (Scopus Q1). DOI: `https://doi.org/10.1016/j.scitotenv.2025.180593`
2. Tırınk, S. (2025). *Machine learning-based forecasting of air quality index under long-term environmental patterns: A comparative approach with XGBoost, LightGBM, and SVM*. **PLOS ONE** (Scopus Q1). DOI: `https://doi.org/10.1371/journal.pone.0334252`
3. Sahu et al. (2024). *Multimodal Imputation-Based Multimodal Autoencoder Framework for AQI Classification and Prediction of Indian Cities*. **IEEE Access** (Scopus Q1/Q2). DOI: `https://doi.org/10.1109/ACCESS.2024.3438573`
4. Shih, D.-H., To, T. H., Nguyen, L. S. P., Wu, T.-W., & You, W.-T. (2021). *Design of a Spark Big Data Framework for PM2.5 Air Pollution Forecasting*. **International Journal of Environmental Research and Public Health** (MDPI, Scopus Q2). DOI: `https://doi.org/10.3390/ijerph18137087`
5. *EVCA Classifier: A MCMC-Based Classifier for Analyzing High-Dimensional Big Data*. (2023). **Mathematics** (MDPI, Scopus Q1/Q2). DOI: `https://doi.org/10.3390/math11163462`
6. Widyarini, L., & Purnomo, H. D. (2024). *Air Quality Prediction Using the Support Vector Machine Algorithm*. **Journal of Information Systems and Informatics**, 6(2) (SINTA 2 / Q3–Q4). DOI: `https://doi.org/10.51519/journalisi.v6i2.705`

### B. Sumber Data, Standar Baku Mutu, & Dokumentasi Teknologi
7. **OpenAQ.** (2025). *OpenAQ API v3 & Global Air Quality Data Platform (Lisensi CC-BY 4.0)*. Diakses dari `https://explore.openaq.org` dan `https://api.openaq.org/v3`
8. **Apache Software Foundation.** (2025). *Apache Hadoop 3.4.3 (HDFS) Documentation*. Diakses dari `https://hadoop.apache.org/docs/r3.4.3/`
9. **Apache Software Foundation.** (2025). *Apache Spark 3.5.6 — Spark SQL & MLlib Programming Guide*. Diakses dari `https://spark.apache.org/docs/3.5.6/`
10. **MongoDB, Inc.** (2025). *MongoDB 8.0 Documentation*. Diakses dari `https://www.mongodb.com/docs/`
11. **KLHK RI & US EPA.** *Ambang Batas Indeks Standar Pencemar Udara (ISPU) & Air Quality Index (AQI) untuk Partikulat ($\text{PM}_{2.5}$ dan $\text{PM}_{10}$)*.
