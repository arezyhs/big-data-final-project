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
* **Cakupan Spasial & Volume Aktual:** Stasiun aktif di Indonesia (`iso=ID`) yang memenuhi durasi minimal $\ge 100$ jam (stasiun pendek $<100$ jam dan stasiun anomali salah tag negara dibuang saat *cleaning*), menghasilkan **182.546 baris mentah** (*long format*, 12,09 MB) dan **169.976 baris bersih** setelah *pivoting*, pembersihan anomali, dan pelabelan $t+1$ (tetap melampaui target 50.000–150.000+ baris).
* **Atribut Utama:** `timestamp` (UTC), `location_id`, `location_name`, `city`, `country`, polutan aktif ($\text{PM}_{2.5}$, $\text{PM}_{10}$, $\text{O}_3$; sedangkan $\text{NO}_2$, $\text{SO}_2$, $\text{CO}$ tidak dilaporkan oleh stasiun Indonesia periode ini), serta fitur temporal/lag hasil rekayasa (`hour_utc`, `month_utc`, `pm25_lag1`, `pm25_diff1`).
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
1. **Restrukturisasi (*Pivoting*):** Mengelompokkan data berdasarkan `(timestamp, location_id, location_name, city, country)` dan melakukan `pivot("parameter")` menjadi kolom $[\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3]$.
2. **Validasi & Pembersihan:** Menghapus duplikasi `(timestamp, location_id)`, menyaring nilai negatif ($x < 0$), membuang stasiun anomali salah tag negara & stasiun berdurasi $< 100$ jam, mempertahankan baris dengan minimal 1 polutan aktif, dan mengimputasi nilai median per stasiun (`percentile_approx`).
3. **Rekayasa Fitur & Konstruksi Label ($t+1$):**
   * Menambahkan fitur `hour_utc`, `month_utc`, `pm25_lag1` ($\text{PM}_{2.5}$ pada $t-1$), dan `pm25_diff1` ($\text{PM}_{2.5}(t) - \text{PM}_{2.5}(t-1)$), menghasilkan **7 fitur aktif** bervarians $> 0$: `['pm25', 'pm10', 'o3', 'pm25_lag1', 'pm25_diff1', 'hour_utc', 'month_utc']`.
   * **Kelas `0` (Baik):** $\text{PM}_{2.5} \le 35.4\ \mu\text{g/m}^3$ dan $\text{PM}_{10} \le 50.0\ \mu\text{g/m}^3$ (102.624 baris / 60,4%).
   * **Kelas `1` (Tidak Sehat):** Melebihi salah satu ambang batas di atas (67.352 baris / 39,6%).
   * **Mitigasi *Data Leakage*:** Target `label` digeser 1 jam ke depan ($t+1$) per stasiun menggunakan `Window.partitionBy("location_id").orderBy("timestamp")` dan `lead(..., 1)`.

### C. Analisis Eksploratif (Spark SQL)
1. **Agregasi Spasial:** Rata-rata, standar deviasi, dan maksimum $\text{PM}_{2.5}$ serta $\text{PM}_{10}$ per stasiun/kota (`eda_spatial.csv`).
2. **Pola Diurnal & Temporal:** Rata-rata polutan berdasarkan `MONTH(timestamp)` dan `HOUR(timestamp)` (`eda_temporal.csv`).
3. **Distribusi Kejadian Ekstrem:** Frekuensi dan persentase jam berstatus *Tidak Sehat* per lokasi pemantauan (`eda_extreme.csv`).

### D. Pemodelan & Skenario Eksperimen (Spark MLlib)
* **Transformasi Fitur:** `VectorAssembler` $\rightarrow$ `StandardScaler` ($\mu = 0, \sigma = 1$) karena optimasi *margin* `LinearSVC` sensitif terhadap perbedaan skala antar-fitur.
* **Uji Skalabilitas:** Eksekusi `LinearSVC` pada **25%**, **50%**, dan **100%** dataset bersih.
* **Perbandingan Algoritma:** Membandingkan `LinearSVC` dengan `LogisticRegression`, `RandomForestClassifier`, dan `GBTClassifier` pada 100% dataset (`140.304` train / `35.118` test).

---

## 7. Ringkasan Hasil Eksperimen (*Time-Based Split* Kronologis 80:20)

### A. Hasil Uji Skalabilitas `LinearSVC`
| Skala | Total Baris | Train / Test | Waktu (detik) | Accuracy | Precision | Recall | F1-Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **25%** | 42.737 | 34.155 / 8.582 | 15.615 | 0.9000 | 0.8981 | 0.9000 | 0.8981 |
| **50%** | 85.199 | 68.096 / 17.103 | 5.934 | 0.8929 | 0.8908 | 0.8929 | 0.8908 |
| **100%** | 169.976 | 135.908 / 34.068 | 7.357 | 0.8964 | 0.8944 | 0.8964 | 0.8946 |

### B. Perbandingan 4 Model Spark MLlib (100% Data, `t+1`)
| Model | Waktu (detik) | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LinearSVC`** *(Utama)* | 8.760 | 0.8964 | 0.8944 | 0.8964 | 0.8946 |
| **`LogisticRegression`** | **2.111** | 0.8984 | 0.8972 | 0.8984 | 0.8976 |
| **`RandomForest`** | 11.603 | 0.9030 | 0.9027 | 0.9030 | 0.9028 |
| **`GBTClassifier`** | 14.957 | **0.9049** | **0.9038** | **0.9049** | **0.9042** |

### C. Hasil Uji Multi-Horizon 4 Model (`t+1`, `t+3`, `t+6`, `t+24` Jam)
| Horizon | `LinearSVC` (Acc / F1) | `LogisticRegression` (Acc / F1) | `RandomForest` (Acc / F1) | `GBTClassifier` (Acc / F1) |
| :---: | :---: | :---: | :---: | :---: |
| **$t+1$ jam** | 0.8965 / 0.8946 | 0.8985 / 0.8977 | 0.9022 / 0.9021 | **0.9046 / 0.9041** |
| **$t+3$ jam** | 0.8177 / 0.8130 | 0.8172 / 0.8149 | 0.8433 / 0.8390 | **0.8474 / 0.8427** |
| **$t+6$ jam** | 0.7842 / 0.7660 | 0.7789 / 0.7690 | **0.8140 / 0.8039** | 0.8063 / 0.7874 |
| **$t+24$ jam (besok)** | 0.8208 / 0.8095 | 0.8242 / 0.8178 | **0.8259 / 0.8168** | 0.8114 / 0.7918 |

### D. Artefak Lokal Siap Pakai (Cadangan Non-HDFS)
* **Notebook Interaktif:** `notebooks/AirQuality_BigData_Pipeline.ipynb`
* **Grafik 300 DPI:** `reports/figures/fig1_*.png` s.d. `fig5_*.png`
* **Dataset & Metrik:** `data/processed/air_quality_clean.csv`, `data/processed/eda/*.csv`, `data/processed/scalability_metrics.csv`, dan `data/processed/model_comparison.csv`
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
