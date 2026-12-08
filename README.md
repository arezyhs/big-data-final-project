# Pipeline Prediksi Kualitas Udara dengan Hadoop dan Spark

**Proyek Akhir Big Data - Kelompok 3, Program Studi Informatika, Universitas Negeri Surabaya**

## Fokus penelitian

**Fokus eksperimen:** prediksi konsentrasi PM2.5 terukur satu jam ke depan, dibanding persistence, pada split temporal dan stasiun tertahan. Target hanya memakai pengukuran aktual dengan jarak tepat satu jam. Hasil regresi akan disimpan ke `data/processed/pm25_regression_metrics.csv`.

## Hasil klasifikasi terdahulu (eksplorasi)

Klasifikasi LinearSVC vs persistence yang dilaporkan di bawah adalah **eksperimen terdahulu/eksplorasi**, bukan pertanyaan utama. Laporkan hasil regresi setelah skrip berhasil dijalankan dan hasilnya diverifikasi.

Hadoop dan Spark digunakan untuk memenuhi kebutuhan implementasi Big Data dalam panduan. Dataset sekitar 182 ribu baris bukan dasar untuk mengklaim volume big data atau speedup.

## Data dan definisi target

- Sumber: OpenAQ API v3, pengukuran per jam di Indonesia, 2025-2026.
- Data mentah: 182.546 baris long-format dari 83 stasiun.
- Setelah cleaning: 170.128 baris basis; 160.327 baris berlabel t+1.
- ISPU dihitung dari rerata bergerak 24 jam yang berakhir pada waktu target, minimal 18 pengukuran aktual. Nilai imputasi tidak dipakai untuk membentuk label.
- Kelas 0: ISPU <=100; kelas 1: ISPU >=101.
- Fitur model hanya menggunakan waktu t atau sebelumnya. `status_at_t` hanya untuk persistence.
- PM2.5 terukur penuh; parameter lain sangat jarang/tidak tersedia. Model terutama mengandalkan PM2.5 dan waktu.

## Replikasi di Windows PowerShell

### 1. Persiapan dan akuisisi

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Isi `OPENAQ_API_KEY` di `.env`. Jika data mentah belum tersedia:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python src/ingestion/01_ingest_openaq.py
```

### 2. HDFS dan preprocessing Spark

```powershell
docker compose up -d --build
docker exec kelompok8-namenode bash -c "hdfs dfsadmin -safemode wait && hdfs dfs -mkdir -p /user/kelompok8/air_quality/raw && hdfs dfs -put -f /app/data/raw/openaq_raw.csv /user/kelompok8/air_quality/raw/"
docker exec kelompok8-namenode hdfs dfs -ls -h /user/kelompok8/air_quality/raw
docker exec -u root kelompok8-spark-master chmod -R 777 /app/data/processed
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/02_preprocessing_eda.py
```

Spark membaca data mentah dari HDFS, mem-pivot dan membersihkan data, membentuk label, dan menjalankan minimal tiga analisis Spark SQL/DataFrame:

1. Statistik/agregasi kualitas udara per stasiun.
2. Pola temporal/diurnal.
3. Distribusi kategori dan frekuensi kejadian ISPU.

Hasil disimpan ke HDFS dan salinan CSV lokal di `data/processed/`.

### 3. Eksperimen regresi PM2.5

```powershell
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/03_pm25_regression.py
```

Skrip menggunakan target PM2.5 yang benar-benar terukur tepat satu jam setelah waktu asal, membandingkan Linear Regression dan Random Forest Regressor dengan persistence, lalu menyimpan MAE/RMSE dan skill score ke `data/processed/pm25_regression_metrics.csv`. Split stasiun tertahan menguji stasiun yang tidak dipakai untuk pelatihan pada periode uji mendatang.

### 4. Eksperimen klasifikasi terdahulu

```powershell
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/04_mllib_pipeline.py --compare --skip-scalability
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/evaluation/05_evaluate_models.py --horizons 1 --skip-warmup
```

Perintah pertama melatih LinearSVC MLlib. Perintah kedua menghitung perbandingan pada split kronologis 80:20 ber-embargo, termasuk persistence, confusion matrix, accuracy, precision, recall, F1, ROC-AUC, dan PR-AUC. Karena kelas positif minoritas, jangan menafsirkan accuracy saja.

### 5. Visualisasi dan demonstrasi

```powershell
$env:PYTHONPATH = (Get-Location).Path
python src/visualization/06_generate_charts.py
streamlit run src/dashboard/07_dashboard.py
```

Spark Master UI: `http://localhost:28080`; HDFS NameNode UI: `http://localhost:29870`. MongoDB bersifat opsional menurut panduan mata kuliah.

## Hasil evaluasi t+1

Data uji memiliki 32.029 baris, dengan 1.645 kelas positif (5,14%).

| Metode | Accuracy | Recall ISPU >=101 | F1 ISPU >=101 |
|---|---:|---:|---:|
| Persistence | **0,9971** | **0,9726** | **0,9721** |
| LinearSVC | 0,9716 | 0,4790 | 0,6340 |

Persistence mengungguli LinearSVC pada evaluasi ini. Dua jendela rerata 24 jam yang berurutan berbagi banyak observasi, sehingga kategori saat ini sangat prediktif untuk satu jam berikutnya. Kesimpulan berlaku hanya untuk dataset, target, dan split ini; bukan berarti persistence selalu cukup untuk sistem peringatan operasional.

## Keterbatasan

Distribusi stasiun dan kelas tidak seimbang; PM10/O3 dan gas lain tidak tersedia secara memadai; data tidak mencantumkan koordinat untuk menggabungkan cuaca secara sah. Volume dataset relatif kecil untuk klaim big data. Tidak ada klaim speedup, generalisasi spasial, atau hubungan kausal.

## Berkas utama

- `src/ingestion/01_ingest_openaq.py` - pengambilan data OpenAQ.
- `src/spark/02_preprocessing_eda.py` - HDFS, cleaning, label, dan tiga analisis Spark.
- `src/spark/03_pm25_regression.py` - prediksi PM2.5 t+1 dan evaluasi terhadap persistence.
- `src/spark/feature_engineering.py` - fitur waktu dan target ISPU.
- `src/spark/04_mllib_pipeline.py` - LinearSVC untuk eksperimen terdahulu.
- `src/evaluation/05_evaluate_models.py` - evaluasi klasifikasi terdahulu.
- `src/visualization/06_generate_charts.py` - pembuatan grafik.
- `src/dashboard/07_dashboard.py` - demo Streamlit.
- `notebooks/AirQuality_BigData_Pipeline.ipynb` - ringkasan analisis.
- `docs/Catatan.md` - metode dan pembahasan hasil.

Nama container dan path internal `kelompok8-*` dipertahankan agar konfigurasi Docker/HDFS yang sudah ada tetap kompatibel; identitas kelompok pada luaran adalah Kelompok 3.
