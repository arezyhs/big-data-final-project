# Klasifikasi Kualitas Udara Menggunakan Apache Hadoop & Spark MLlib

**Mata Kuliah:** Big Data — Program Studi S1 Informatika, Universitas Negeri Surabaya  
**Kelompok:** 8 (Topik: Kualitas Udara)

**Anggota Tim:**
1. **Akbar Rezy HS** (NIM: 335) — *MLlib Pipeline, Eksperimen Skala & Arsitektur Sistem*
2. **Erkhamudin Abaddan** (NIM: 333) — *Data Ingestion (API) & Manajemen HDFS*
3. **Sakti Maulana Hidayatullah** (NIM: 322) — *Spark Data Preprocessing & Eksplorasi (Spark SQL)*
4. **Rizqi Sabillil Haq** (NIM: 345) — *Evaluasi Model, Penyusunan Artikel & Dokumentasi*

---

## Struktur Proyek

```text
big-data-final-project/
├── docker/
│   ├── hadoop/                           # core-site.xml & hdfs-site.xml (HDFS Kelompok 8)
│   └── spark/                            # Dockerfile Spark 3.5.6 + numpy, pandas, pymongo
├── docs/
│   ├── Catatan.md                        # Rancangan penelitian, jurnal baseline Q1-Q4, & hasil aktual
│   ├── Catatan.pdf                       # Versi PDF dari Catatan.md
│   └── Panduan Proyek Akhir Big Data.pdf # Panduan resmi mata kuliah
├── data/
│   ├── raw/
│   │   └── openaq_raw.csv                # Data mentah OpenAQ (182.546 baris format long)
│   └── processed/
│       ├── air_quality_clean.csv         # Data bersih hasil pivot & label t+1 (175.422 baris)
│       ├── scalability_metrics.csv       # Hasil uji skala LinearSVC (25%, 50%, 100%)
│       ├── model_comparison.csv          # Perbandingan LinearSVC vs LR vs RF vs GBT
│       ├── horizon_metrics.csv           # Hasil uji multi-horizon (t+1, t+3, t+6, t+24 jam)
│       └── eda/                          # Output 3 query Spark SQL (spatial, temporal, extreme)
├── notebooks/
│   └── AirQuality_BigData_Pipeline.ipynb # Notebook ala Google Colab (sudah dieksekusi + grafik)
├── reports/
│   └── figures/                          # 6 grafik PNG resolusi 300 DPI siap masuk artikel
├── src/
│   ├── config.py                         # Konfigurasi terpusat (API, HDFS, ambang batas ISPU)
│   ├── dashboard/
│   │   └── app.py                        # Web Dashboard Interaktif (Streamlit + Plotly)
│   ├── ingestion/
│   │   └── ingest_openaq.py              # Akuisisi data per jam OpenAQ API v3
│   ├── spark/
│   │   ├── utils.py                      # Helper SparkSession
│   │   ├── preprocessing_eda.py          # Pivot, cleaning, fitur lag, label t+1, & Spark SQL EDA
│   │   └── mllib_pipeline.py             # Skalabilitas, perbandingan 4 model, & multi-horizon
│   ├── storage/
│   │   └── mongo_sink.py                 # Simpan & baca sampel prediksi JSON ke MongoDB
│   └── visualization/
│       └── generate_charts.py            # Generator 6 grafik PNG 300 DPI
├── docker-compose.yml                    # Cluster terisolasi: Hadoop, Spark, & MongoDB (port 2xxxx)
├── .env.example                          # Template environment variables
├── .gitignore
└── requirements.txt
```

---

## Prasyarat (*Prerequisites*)
1. **Python 3.10+** (teruji di Python 3.11.9)
2. **Docker Desktop** (untuk menjalankan Hadoop HDFS, Spark Master/Worker, dan MongoDB)
3. **API Key OpenAQ v3** (daftar gratis di `https://explore.openaq.org`)

---

## Panduan Replikasi dari Awal hingga Akhir (Windows PowerShell)

### Langkah 1: Setup Environment Python & API Key
```powershell
# 1. Buat & aktifkan virtual environment (opsional, disarankan)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install seluruh dependensi Python lokal
pip install -r requirements.txt

# 3. Buat file .env dari template, lalu isi OPENAQ_API_KEY
Copy-Item .env.example .env
```
Buka `.env` dan isi `OPENAQ_API_KEY=...` dengan API Key OpenAQ Anda.

---

### Langkah 2: Data Acquisition (Scraping OpenAQ API v3)
Skrip [src/ingestion/ingest_openaq.py](src/ingestion/ingest_openaq.py) menarik data pengukuran per jam (2025–2026) per kuartal agar aman dari timeout server `408` dan mematuhi *rate limit* 60 request/menit. Progres tiap sensor dicatat otomatis di `data/raw/openaq_raw.csv.done_sensors.txt` sehingga aman dilanjutkan (*resume*) jika terputus.

```powershell
# Uji coba cepat (5 stasiun pertama di Indonesia)
python -u -m src.ingestion.ingest_openaq --max-locations 5

# Tarik seluruh stasiun aktif di Indonesia (144 lokasi -> ~182.546 baris mentah)
python -u -m src.ingestion.ingest_openaq

# (Opsional) Jika ingin memperluas ke negara Asia Tenggara (ID, MY, SG, TH, VN, PH):
python -u -m src.ingestion.ingest_openaq --asean
```

---

### Langkah 3: Nyalakan Cluster Docker Terisolasi (`kelompok8-*`)
Stack Docker di [docker-compose.yml](docker-compose.yml) memakai nama container `kelompok8-*`, jaringan `kelompok8-net`, dan port `2xxxx` sehingga **tidak bentrok atau menimpa** container praktikum lain.

```powershell
# Build image Spark + start NameNode, DataNode, Spark Master, Spark Worker, & MongoDB
docker compose up -d --build

# Cek status seluruh container Kelompok 8
docker ps --filter "name=kelompok8-" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
```

**Akses Web UI Monitoring (untuk *screenshot* artikel ilmiah):**
* **HDFS NameNode UI:** `http://localhost:29870` (Explorer: `http://localhost:29870/explorer.html#/user/kelompok8/air_quality`)
* **HDFS DataNode UI:** `http://localhost:29864`
* **Spark Master UI:** `http://localhost:28080`
* **Spark Worker UI:** `http://localhost:28081`
* **MongoDB:** `mongodb://localhost:27018` (database `kelompok8_air_quality`, collection `predictions`)

---

### Langkah 4: Unggah Dataset Mentah ke HDFS
```powershell
docker exec kelompok8-namenode bash -c "hdfs dfsadmin -safemode wait && hdfs dfs -mkdir -p /user/kelompok8/air_quality/raw && hdfs dfs -put -f /app/data/raw/openaq_raw.csv /user/kelompok8/air_quality/raw/ && hdfs dfs -ls -h /user/kelompok8/air_quality/raw/"
```
Perintah di atas memastikan HDFS keluar dari *safe mode*, membuat direktori `/user/kelompok8/air_quality/raw`, mengunggah `openaq_raw.csv`, dan memverifikasi ukurannya (`12.1 M`).

---

### Langkah 5: Jalankan PySpark Preprocessing, Labeling ($t+1$), & Spark SQL EDA
```powershell
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/preprocessing_eda.py
```
**Apa yang dilakukan tahap ini:**
1. Membaca `openaq_raw.csv` langsung dari `hdfs://kelompok8-namenode:9000/...`.
2. Mem-*pivot* data dari format *long* ke *wide* (`pm25`, `pm10`, `no2`, `so2`, `co`, `o3`) dan menghapus duplikat `(timestamp, location_id)`.
3. Membuang nilai negatif (`< 0`), mempertahankan baris dengan minimal 1 polutan aktif, dan mengimputasi nilai kosong dengan **median per stasiun**.
4. Menambahkan fitur temporal & lag (`hour_utc`, `month_utc`, `pm25_lag1`, `pm25_diff1`) serta membuat target klasifikasi biner pada horizon **$t+1$** (`0` = Baik, `1` = Tidak Sehat jika $\text{PM}_{2.5} > 35.4$ atau $\text{PM}_{10} > 50.0$ pada jam berikutnya).
5. Menjalankan **3 query Spark SQL** (`spatial`, `temporal`, `extreme`) dan menyimpan hasilnya + `air_quality_clean.parquet` ke HDFS.

**Ekspor cadangan hasil EDA ke folder lokal `data/processed/eda/`:**
```powershell
docker exec kelompok8-namenode bash -c "mkdir -p /app/data/processed/eda && hdfs dfs -get -f /user/kelompok8/air_quality/eda/spatial/*.csv /app/data/processed/eda/eda_spatial.csv && hdfs dfs -get -f /user/kelompok8/air_quality/eda/temporal/*.csv /app/data/processed/eda/eda_temporal.csv && hdfs dfs -get -f /user/kelompok8/air_quality/eda/extreme/*.csv /app/data/processed/eda/eda_extreme.csv"
```

---

### Langkah 6: Jalankan Spark MLlib (`LinearSVC`, Perbandingan 4 Model, & MongoDB)
```powershell
# 1. Uji Skalabilitas LinearSVC (25%, 50%, 100%) + simpan 100 sampel prediksi ke MongoDB
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/mllib_pipeline.py --save-mongo

# 2. Perbandingan 4 Algoritma Spark MLlib (LinearSVC, LogisticRegression, RandomForest, GBTClassifier)
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/mllib_pipeline.py --compare --skip-scalability

# 3. Uji Multi-Horizon Prediksi (t+1, t+3, t+6, t+24 jam)
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/mllib_pipeline.py --horizons 1 3 6 24 --skip-scalability
```
Hasil otomatis tersimpan ke HDFS (`/user/kelompok8/air_quality/results/`) **dan** lokal:
* [data/processed/scalability_metrics.csv](data/processed/scalability_metrics.csv)
* [data/processed/model_comparison.csv](data/processed/model_comparison.csv)
* [data/processed/horizon_metrics.csv](data/processed/horizon_metrics.csv)

**Verifikasi data di MongoDB:**
```powershell
docker exec -it kelompok8-mongo mongosh --eval "use kelompok8_air_quality; db.predictions.find().limit(5).pretty()"
```

---

### Langkah 7: Generate Grafik 300 DPI & Jalankan Notebook
```powershell
# Buat ulang 5 grafik PNG resolusi tinggi di reports/figures/
python -m src.visualization.generate_charts

# Eksekusi ulang notebook ala Google Colab agar semua output & gambar ter-render
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/AirQuality_BigData_Pipeline.ipynb

# Jalankan Web Dashboard Interaktif (Streamlit + Plotly)
streamlit run src/dashboard/app.py
```

---

### Langkah 8: Menghentikan Cluster Docker
```powershell
# Matikan container (data volume HDFS & MongoDB tetap tersimpan)
docker compose down

# (Hati-hati) Matikan sekaligus hapus semua volume HDFS & MongoDB:
# docker compose down -v
```

---

## Ringkasan Hasil Eksperimen Aktual (169.976 Baris Bersih, *Time-Based Split* 80:20)

### A. Uji Skalabilitas `LinearSVC` (7 Fitur Aktif)
| Skala | Total Baris | Train / Test | Waktu (s) | Accuracy | Precision | Recall | F1-Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **25%** | 42.737 | 34.155 / 8.582 | 15.615 | 0.9000 | 0.8981 | 0.9000 | 0.8981 |
| **50%** | 85.199 | 68.096 / 17.103 | 5.934 | 0.8929 | 0.8908 | 0.8929 | 0.8908 |
| **100%** | 169.976 | 135.908 / 34.068 | 7.357 | 0.8964 | 0.8944 | 0.8964 | 0.8946 |

### B. Perbandingan 4 Model Spark MLlib (100% Data, `t+1`)
| Model | Waktu (s) | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LinearSVC`** *(Utama)* | 8.760 | 0.8964 | 0.8944 | 0.8964 | 0.8946 |
| **`LogisticRegression`** | **2.111** | 0.8984 | 0.8972 | 0.8984 | 0.8976 |
| **`RandomForest`** | 11.603 | 0.9030 | 0.9027 | 0.9030 | 0.9028 |
| **`GBTClassifier`** | 14.957 | **0.9049** | **0.9038** | **0.9049** | **0.9042** |

### C. Uji Multi-Horizon 4 Model (`t+1`, `t+3`, `t+6`, `t+24` Jam)
| Horizon | `LinearSVC` (Acc / F1) | `LogisticRegression` (Acc / F1) | `RandomForest` (Acc / F1) | `GBTClassifier` (Acc / F1) |
| :---: | :---: | :---: | :---: | :---: |
| **$t+1$ jam** | 0.8965 / 0.8946 | 0.8985 / 0.8977 | 0.9022 / 0.9021 | **0.9046 / 0.9041** |
| **$t+3$ jam** | 0.8177 / 0.8130 | 0.8172 / 0.8149 | 0.8433 / 0.8390 | **0.8474 / 0.8427** |
| **$t+6$ jam** | 0.7842 / 0.7660 | 0.7789 / 0.7690 | **0.8140 / 0.8039** | 0.8063 / 0.7874 |
| **$t+24$ jam (besok)** | 0.8208 / 0.8095 | 0.8242 / 0.8178 | **0.8259 / 0.8168** | 0.8114 / 0.7918 |

---

## Referensi
1. **Karmoude et al. (2025)** — *Science of The Total Environment* (Q1), DOI: `10.1016/j.scitotenv.2025.180593`
2. **Tırınk (2025)** — *PLOS ONE* (Q1), DOI: `10.1371/journal.pone.0334252`
3. **Sahu et al. (2024)** — *IEEE Access* (Q1/Q2), DOI: `10.1109/ACCESS.2024.3438573`
4. **Shih et al. (2021)** — *Int. J. Environ. Res. Public Health* (Q2), DOI: `10.3390/ijerph18137087`
5. **MDPI Mathematics (2023)** — *EVCA Classifier (PySpark)* (Q1/Q2), DOI: `10.3390/math11163462`
6. **Widyarini & Purnomo (2024)** — *J. Information Systems and Informatics* (SINTA 2 / Q3–Q4), DOI: `10.51519/journalisi.v6i2.705`
7. **OpenAQ API v3** (`https://api.openaq.org/v3`, Lisensi CC-BY 4.0)
8. **Apache Hadoop 3.4.3**, **Apache Spark 3.5.6 (SQL & MLlib)**, **MongoDB 8.0**, serta **Standar Baku Mutu ISPU KLHK / US EPA**.
