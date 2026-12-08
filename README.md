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
│   │   └── openaq_raw.csv                # Data mentah OpenAQ (182.546 baris format long; tidak di-commit)
│   └── processed/
│       ├── air_quality_clean.csv         # Data bersih hasil pivot & label t+1 (165.667 baris)
│       ├── air_quality_base.csv          # Basis fitur 170.128 baris (tanpa filter label) untuk multi-horizon (tidak di-commit)
│       ├── data_quality_report.csv       # Statistik gap jam, cakupan polutan, & distribusi label
│       ├── feature_quality.csv           # Audit cakupan/varians fitur & keputusan seleksi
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
│   │   ├── feature_engineering.py        # Fitur temporal/lag & label t+h dengan validasi jarak jam eksak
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
Skrip [src/ingestion/ingest_openaq.py](src/ingestion/ingest_openaq.py) menarik data pengukuran per jam (2025–2026) per kuartal agar aman dari timeout server `408` dan mematuhi *rate limit* 60 request/menit. Progres tiap sensor dicatat otomatis di `data/raw/openaq_raw.csv.done_sensors.txt` sehingga aman dilanjutkan (*resume*) jika terputus. Checkpoint ini selalu berpasangan dengan `openaq_raw.csv`, jadi keduanya tidak di-commit. Checkpoint tanpa CSV-nya diabaikan dan semua sensor diambil ulang. Sebaliknya, CSV tanpa checkpoint menghentikan skrip agar data tidak terduplikasi; gunakan `--no-resume` untuk mengambil ulang dari awal.

```powershell
# Uji coba cepat (5 stasiun pertama di Indonesia)
python -u -m src.ingestion.ingest_openaq --max-locations 5

# Tarik seluruh stasiun aktif di Indonesia (144 lokasi terdaftar; 83 lokasi dengan sensor target -> ~182.546 baris mentah)
python -u -m src.ingestion.ingest_openaq

# (Opsional) Jika ingin memperluas ke negara Asia Tenggara (ID, MY, SG, TH, VN, PH):
python -u -m src.ingestion.ingest_openaq --asean
```

---

### Langkah 3: Nyalakan Cluster Docker Terisolasi (`kelompok8-*`)
Stack Docker di [docker-compose.yml](docker-compose.yml) memakai nama container `kelompok8-*`, jaringan `kelompok8-net`, dan port `2xxxx` sehingga **tidak bentrok atau menimpa** container praktikum lain. Semua port hanya dibuka di `127.0.0.1`, karena MongoDB berjalan tanpa password dan HDFS tanpa pengecekan izin. Dengan begitu, perangkat lain di jaringan yang sama tidak bisa mengaksesnya.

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
# Pastikan user Spark dapat menulis hasil ekspor ke bind mount ./data (khusus Windows/Docker Desktop)
docker exec -u root kelompok8-spark-master chmod -R 777 /app/data/processed

# Jalankan preprocessing + EDA + ekspor lokal
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/preprocessing_eda.py
```
**Apa yang dilakukan tahap ini:**
1. Membaca `openaq_raw.csv` langsung dari `hdfs://kelompok8-namenode:9000/...`.
2. Mem-*pivot* data dari format *long* ke *wide* (`pm25`, `pm10`, `no2`, `so2`, `co`, `o3`), menandai nilai yang benar-benar terukur (`*_observed`), dan menghapus duplikat `(timestamp, location_id)`.
3. Membuang nilai negatif (`< 0`), mempertahankan baris dengan minimal 1 polutan aktif, membuang stasiun $<100$ jam, dan mengimputasi nilai kosong dengan **median per stasiun**. Label hanya dibentuk dari nilai yang **benar-benar terukur**, bukan dari hasil imputasi.
4. Menambahkan fitur temporal & lag (`hour_utc`, `month_utc`, `pm25_lag1`, `pm25_diff1`) dengan validasi **jarak waktu eksak**. Label $t+1$ hanya diambil jika observasi berikutnya tepat 1 jam; baris yang melompati *gap* dibuang agar tidak menimbulkan *data leakage*.
5. Menjalankan **3 query Spark SQL** (`spatial`, `temporal`, `extreme`). Agregat polutan hanya memakai nilai **terukur**, sehingga kolom bernilai kosong jika polutan itu tidak diukur (misalnya PM10 di stasiun tanpa sensor PM10, atau NO2 yang tidak terukur sama sekali). Hasilnya ditulis sebagai Parquet ke HDFS, lalu otomatis diekspor ke:
   - `data/processed/air_quality_clean.csv`
   - `data/processed/air_quality_base.csv` (basis fitur multi-horizon untuk evaluasi lokal)
   - `data/processed/eda/eda_{spatial,temporal,extreme}.csv`
   - `data/processed/data_quality_report.csv` (gap jam, cakupan polutan, distribusi label, jumlah baris mentah per parameter)

**Verifikasi hasil ekspor lokal (opsional):**
```powershell
Get-Content data\processed\data_quality_report.csv
Get-Content data\processed\eda\eda_spatial.csv -TotalCount 5
```

---

### Langkah 6: Jalankan Spark MLlib (`LinearSVC`, Perbandingan 4 Model, & MongoDB)
```powershell
# Opsi A — satu perintah untuk seluruh eksperimen (rekomendasi)
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/mllib_pipeline.py --save-mongo --compare --horizons 1 3 6 24

# Opsi B — bertahap
# 1. Uji Skalabilitas LinearSVC (25%, 50%, 100%) + simpan 100 sampel prediksi ke MongoDB
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/mllib_pipeline.py --save-mongo

# 2. Perbandingan 4 Algoritma Spark MLlib (LinearSVC, LogisticRegression, RandomForest, GBTClassifier)
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/mllib_pipeline.py --compare --skip-scalability

# 3. Uji Multi-Horizon Prediksi (t+1, t+3, t+6, t+24 jam)
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/mllib_pipeline.py --horizons 1 3 6 24 --skip-scalability
```

**Catatan metodologi pada tahap ini:**
- **Warm-up JVM** dijalankan otomatis sebelum pengukuran waktu (bisa dilewati dengan `--no-warmup`), sehingga anomali "25% lebih lambat dari 100%" akibat *startup* tidak lagi membingungkan.
- **Seleksi fitur transparan**: fitur polutan hanya dipakai jika cakupan observasi minimal **10%**. Hasil audit tersimpan di `data/processed/feature_quality.csv`.
- **Split kronologis 80:20** dilakukan sekali pada data penuh; sampel 25%/50% diambil dari train/test yang sama agar perbandingan skala adil.
- **Multi-horizon** memakai validasi jarak jam eksak (bukan sekadar `lead` baris).

Hasil otomatis tersimpan ke HDFS (`/user/kelompok8/air_quality/results/`) **dan** lokal:
* [data/processed/scalability_metrics.csv](data/processed/scalability_metrics.csv)
* [data/processed/model_comparison.csv](data/processed/model_comparison.csv)
* [data/processed/horizon_metrics.csv](data/processed/horizon_metrics.csv)
* [data/processed/feature_quality.csv](data/processed/feature_quality.csv)

**Verifikasi data di MongoDB:**
```powershell
docker exec -it kelompok8-mongo mongosh --eval "use kelompok8_air_quality; db.predictions.find().limit(5).pretty()"
```

---

### Langkah 6b: Evaluasi Lanjutan (Baseline, Confusion Matrix, AUC, Feature Importance, Skalabilitas Berulang)
Skrip [src/evaluation/evaluate_models.py](src/evaluation/evaluate_models.py) melengkapi `mllib_pipeline.py` tanpa mengubahnya. Split waktu 80:20, fitur, dan hyperparameter yang dipakai sama persis, jadi angkanya sebanding dengan tabel di bawah. Label $t+3$, $t+6$, dan $t+24$ wajib dibentuk dari basis fitur (`air_quality_base`). Jika basis fitur tidak ditemukan, skrip berhenti dengan pesan error, tidak lagi diam-diam memakai dataset bersih $t+1$. Kolom `sumber_data` di `evaluation_detailed.csv` mencatat asal label tiap baris.

```powershell
# Evaluasi 4 model + 2 baseline di semua horizon, plus uji skala LinearSVC diulang 5x (warm-up JVM dijalankan sekali sebelum pengukuran)
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/evaluation/evaluate_models.py --horizons 1 3 6 24 --scalability-repeats 5

# Alternatif tanpa HDFS: baca CSV bersih lokal dengan Spark mode lokal di dalam container.
# Basis fitur otomatis dibaca dari data/processed/air_quality_base.csv (hasil Langkah 5).
docker compose run --rm --no-deps kelompok8-spark-master /opt/spark/bin/spark-submit --master "local[4]" --driver-memory 2g /app/src/evaluation/evaluate_models.py --local --input-csv /app/data/processed/air_quality_clean.csv --horizons 1 3 6 24 --scalability-repeats 5
```

Output di `data/processed/evaluation/` (dan `/user/kelompok8/air_quality/results/evaluation/` di HDFS):
* `evaluation_detailed.csv`: confusion matrix (TN/FP/FN/TP), accuracy, metrik weighted & macro, precision/recall/F1 kelas *Tidak Sehat*, ROC-AUC, PR-AUC, serta selisih terhadap baseline. Tersedia per horizon untuk 4 model dan 2 baseline (**persistence**: status jam depan = status jam sekarang; **kelas mayoritas**).
* `feature_importance.csv`: feature importance (RF, GBT) dan koefisien terstandar (LinearSVC, LR) pada horizon `t+1`.
* `evaluation_by_region.csv`: confusion matrix dan metrik per region untuk tiap horizon dan metode, termasuk selisih accuracy terhadap persistence di region yang sama.
* `scalability_runs.csv` & `scalability_summary.csv`: waktu eksekusi tiap ulangan beserta rata-rata ± standar deviasi per skala.

Semua hasil ini otomatis tampil di bagian **"3. Evaluasi Mendalam"** pada dashboard.

---

### Langkah 7: Generate Grafik 300 DPI & Jalankan Notebook
```powershell
# Buat ulang 6 grafik PNG resolusi tinggi di reports/figures/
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

## Ringkasan Hasil Eksperimen Aktual (165.667 Baris Bersih, *Time-Based Split* 80:20)

### A. Uji Skalabilitas `LinearSVC` (5 Fitur Aktif)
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

### C. Uji Multi-Horizon 4 Model (`t+1`, `t+3`, `t+6`, `t+24` Jam)
| Horizon | `LinearSVC` (Acc / F1) | `LogisticRegression` (Acc / F1) | `RandomForest` (Acc / F1) | `GBTClassifier` (Acc / F1) |
| :---: | :---: | :---: | :---: | :---: |
| **$t+1$ jam** | 0.8946 / 0.8929 | 0.8966 / 0.8958 | **0.9026 / 0.9023** | 0.9020 / 0.9014 |
| **$t+3$ jam** | 0.8134 / 0.8092 | 0.8130 / 0.8105 | **0.8409 / 0.8375** | 0.8405 / 0.8342 |
| **$t+6$ jam** | 0.7777 / 0.7604 | 0.7739 / 0.7635 | **0.8113 / 0.8025** | 0.8077 / 0.7909 |
| **$t+24$ jam (besok)** | 0.8208 / 0.8099 | **0.8244 / 0.8174** | 0.8212 / 0.8086 | 0.8077 / 0.7861 |

Jumlah baris valid per horizon: **t+1 = 165.667**, **t+3 = 164.644**, **t+6 = 163.701**, **t+24 = 160.716**.

### D. Catatan Metodologi & Keterbatasan
* **Validasi jarak jam eksak.** `pm25_lag1` dan label $t+h$ hanya dipakai jika pasangan waktunya tepat $h$ jam. Dari 170.052 transisi jam, **98,49%** tepat 1 jam dan **1,51%** melompati *gap* sehingga dibuang dari pasangan lag/label. Tidak ada label yang sebenarnya berasal dari $t+2$ atau lebih. Rincian ada di `data/processed/data_quality_report.csv`.
* **Cakupan polutan rendah.** Pada data OpenAQ Indonesia periode ini, PM2.5 terukur pada **100%** baris bersih, sedangkan PM10 hanya **0,41%** dan O3 **0,52%**; sisanya hasil imputasi median. PM10 dan O3 dieksklusi dari fitur model (ambang cakupan 10%); keputusan ini transparan di `data/processed/feature_quality.csv`.
* **Akurasi tinggi perlu dibaca hati-hati.** Target $t+1$ sangat berkorelasi dengan kondisi $t$, sehingga skor sekitar 0,90 sebagian besar mencerminkan *persistence* PM2.5, bukan bukti kausalitas atau kemampuan prediksi jangka panjang.
* **Multi-horizon memakai basis fitur penuh.** Label $t+3$, $t+6$, dan $t+24$ dihitung dari seluruh 170.128 baris bersih (`air_quality_base.parquet`), bukan dari subset yang sudah difilter label $t+1$. Untuk $t+1$, hasilnya tetap sama dengan eksperimen utama (165.667 baris); jumlah baris valid tiap horizon dicatat di `data/processed/horizon_metrics.csv`. Kolom waktu pada uji ini tidak dipakai untuk klaim skalabilitas karena model pertama tiap horizon memuat overhead *first-fit*. Angka $t+1$ berasal dari run terpisah sehingga dapat berbeda pada digit terakhir.
* **Waktu eksekusi bukan *speedup* ideal.** Cluster hanya memakai satu worker (2 core, 2 GB), sehingga metrik waktu lebih tepat diposisikan sebagai *wall-clock* pipeline pada lingkungan terbatas, bukan uji skalabilitas *strong scaling*.
* **Imputasi tetap keterbatasan.** Median per stasiun menjaga kelengkapan data, tetapi dapat meredam variasi ekstrem. Nilai hasil imputasi tidak dipakai untuk membentuk label.
* **Embargo pada batas split.** Label baris jam $t$ berasal dari jam $t+h$, sehingga baris latih dalam $h$ jam terakhir sebelum batas split sebenarnya berlabel status di periode uji (0,04% data latih untuk $t+1$, 0,92% untuk $t+24$). Baris tersebut kini dibuang dari data latih (`time_based_split(..., horizon_hours=h)`). Tabel di atas masih berasal dari run sebelum embargo dan akan sedikit berubah setelah pipeline dijalankan ulang.
* **Komposisi data uji.** Split kronologis menempatkan sekitar 4 November–2 Desember 2026 sebagai data uji. Sekitar 86% baris ujinya berasal dari stasiun Bali, Jabodetabek dan Sumatera masing-masing di bawah 6%, dan DIY & Jateng tidak ada sama sekali. Proporsi *Tidak Sehat* di data uji sekitar 27%, sedangkan di data latih 44%. Metrik gabungan karena itu lebih mencerminkan Bali pada bulan November; rincian per region ada di `data/processed/evaluation/evaluation_by_region.csv`.
* **Batas split deterministik.** Cutoff 80% dihitung dengan kuantil eksak (`approxQuantile(..., 0.0)`). Sebelumnya toleransi 0,001 membuat cutoff bergeser hingga ±3 jam antar-run, sehingga `model_comparison.csv` (132.473 baris latih) dan `evaluation_detailed.csv` (132.422) memakai split yang sedikit berbeda.
* **Ambang label.** 35,4 µg/m³ untuk PM2.5 adalah batas atas kategori *Moderate* US EPA, sedangkan 50 µg/m³ untuk PM10 adalah batas kategori *Baik* ISPU (padanan EPA-nya 154 µg/m³). Keduanya standar rata-rata 24 jam yang di sini diterapkan pada data per jam. Karena PM10 hanya terukur pada 0,41% baris, label praktis ditentukan oleh PM2.5.
* **Stempel waktu.** Kolom `timestamp` berasal dari `period.datetimeTo` OpenAQ (akhir periode), sehingga rata-rata jam 00:00–01:00 tercatat sebagai pukul 01:00. Pola diurnal perlu dibaca dengan pergeseran ini.
* **Nilai ekstrem tidak difilter.** Contohnya USU (680–767 µg/m³) dan lonjakan di stasiun Palembang pada September 2026 (hingga ~595 µg/m³). Nilai ini diperlakukan sebagai pengukuran valid karena tidak ada dasar untuk membedakan kejadian nyata (mis. asap kebakaran) dari galat sensor.
* **Fitur efektif.** NO2, SO2, dan CO tidak tersedia, sedangkan PM10 dan O3 terukur di bawah 1% baris. Model karena itu hanya memakai PM2.5 (nilai, lag, selisih) dan fitur waktu, sehingga klasifikasinya pada praktiknya univariat. `hour_utc` dan `month_utc` dipakai sebagai angka linear (bukan siklik).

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
