# Klasifikasi Kualitas Udara Menggunakan Apache Hadoop & Spark MLlib

**Mata Kuliah:** Big Data — Program Studi S1 Informatika, Universitas Negeri Surabaya  
**Kelompok:** 8 (Topik: Kualitas Udara)

## Struktur Proyek

```text
big-data-final-project/
├── docs/
│   ├── Catatan.md                        # Project brief & rancangan teknis Kelompok 8
│   └── Panduan Proyek Akhir Big Data.pdf # Panduan resmi mata kuliah
├── data/
│   ├── raw/                              # Lokasi openaq_raw.csv (sebelum upload ke HDFS)
│   └── processed/                        # Output EDA & ringkasan metrik skalabilitas
├── scripts/
│   ├── hdfs_upload.sh                    # Upload dataset mentah ke HDFS
│   └── run_pipeline.sh                   # Orkestrasi pipeline Spark (HDFS / --local)
├── src/
│   ├── config.py                         # Konfigurasi terpusat (API, HDFS, ambang batas ISPU)
│   ├── ingestion/
│   │   └── ingest_openaq.py              # Akuisisi data per jam OpenAQ API v3
│   ├── spark/
│   │   ├── utils.py                      # Helper SparkSession
│   │   ├── preprocessing_eda.py          # Pivot, cleaning, labeling t+1, & 3+ Spark SQL EDA
│   │   └── mllib_pipeline.py             # VectorAssembler, StandardScaler, LinearSVC, uji skala
│   └── storage/
│       └── mongo_sink.py                 # Opsional: simpan ringkasan prediksi ke MongoDB
├── .env.example                          # Template environment variables
├── .gitignore
└── requirements.txt
```

## Cara Menjalankan

### 1. Setup Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```
Isi `OPENAQ_API_KEY` di file `.env` dengan API Key gratis dari [OpenAQ Explorer](https://explore.openaq.org).

### 2. Data Acquisition (OpenAQ API v3)
Tarik data per jam (2025–2026) untuk Indonesia:
```bash
python -m src.ingestion.ingest_openaq
```
Jika baris setelah *pivoting* belum mencapai target 50.000–150.000+ baris, perluas ke negara Asia Tenggara:
```bash
python -m src.ingestion.ingest_openaq --asean
```

### 3. Upload ke HDFS
```bash
bash scripts/hdfs_upload.sh
```
Atau manual:
```bash
hdfs dfs -mkdir -p /user/kelompok8/air_quality/raw
hdfs dfs -put -f data/raw/openaq_raw.csv /user/kelompok8/air_quality/raw/
hdfs dfs -ls /user/kelompok8/air_quality/raw/
```

### 4. Spark Preprocessing, EDA & MLlib (`LinearSVC`)
**Mode HDFS / Cluster:**
```bash
python -m src.spark.preprocessing_eda
python -m src.spark.mllib_pipeline
```

**Mode Lokal (untuk uji coba tanpa HDFS):**
```bash
python -m src.spark.preprocessing_eda --local
python -m src.spark.mllib_pipeline --local
```
Tambahkan `--save-mongo` pada `mllib_pipeline` jika ingin menyimpan sampel hasil prediksi ke MongoDB.
