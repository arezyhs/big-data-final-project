# Prediksi PM2.5 dengan Hadoop dan Spark

Proyek akhir Big Data Kelompok 3, Program Studi Informatika, Universitas Negeri Surabaya.

## Judul penelitian

**Prediksi PM2.5 Berbasis Riwayat Sensor di Indonesia: Perbandingan Persistence dan Generalisasi Antarstasiun pada Berbagai Horizon**

## Latar belakang dan masalah

Konsentrasi PM2.5 pada jam berdekatan sering berubah secara bertahap. Karena itu, model dengan galat rendah belum tentu memberi manfaat lebih dibanding cara sederhana: menggunakan pengukuran terakhir sebagai ramalan satu jam berikutnya (*persistence*). Selain itu, performa pada stasiun yang ikut dalam pelatihan belum menjawab apakah model dapat bekerja pada stasiun lain.

Penelitian ini menguji apakah regresi PM2.5 memberi galat lebih rendah daripada persistence, yaitu memakai pengukuran terakhir sebagai ramalan. Pengujian dilakukan pada beberapa jarak ramalan: satu, tiga, enam, dan 24 jam. Untuk menilai penggunaan pada lokasi baru, sebagian stasiun tidak disertakan sama sekali saat model dilatih. Model kemudian diuji pada pengukuran di stasiun tersebut setelah batas waktu pelatihan. Dengan cara ini, eksperimen menjawab apakah model hanya cocok untuk data yang pernah dilihat atau juga memberi manfaat di lokasi pemantauan lain. Target dibentuk dari pengukuran aktual dengan selang waktu tepat sesuai horizon.

## Rumusan masalah dan tujuan

1. Apakah model regresi mengurangi MAE dan RMSE dibanding persistence, dan bagaimana perbedaannya saat jarak ramalan bertambah dari satu hingga 24 jam?
2. Apakah perbaikan tersebut juga muncul pada lokasi pemantauan yang tidak digunakan selama pelatihan?
3. Apakah kinerja antarstasiun cukup konsisten atau hanya didorong oleh beberapa lokasi?

Tujuannya adalah membandingkan Linear Regression dan Random Forest Spark MLlib dengan persistence pada empat horizon, menguji model pada periode mendatang dan lokasi yang tidak digunakan saat pelatihan, serta memeriksa apakah hasilnya konsisten antarstasiun. Fokus penelitian adalah perubahan nilai tambah model menurut jarak ramalan dan lokasi, bukan pengembangan algoritma baru.

## Data dan metode

Data berasal dari OpenAQ API v3. Snapshot yang digunakan mencakup sekitar 182 ribu baris mentah long-format dari 83 stasiun. Untuk tiap horizon, eksperimen hanya memakai pasangan PM2.5 yang terukur pada waktu asal dan waktu target, dengan jarak tepat satu, tiga, enam, atau 24 jam. Nilai imputasi tidak dipakai sebagai target atau ramalan persistence. Fitur berasal dari waktu asal atau sebelumnya. Model dilatih pada 80% periode awal dan diuji pada bagian waktu berikutnya; data latih yang targetnya dapat melewati batas waktu dikeluarkan sepanjang horizon terkait. Untuk uji lokasi baru, sekitar 20% stasiun dikeluarkan seluruhnya dari pelatihan. Pembagian ini diulang memakai tiga seed (42, 7, 21), dan setiap pengujian memakai data setelah cutoff waktu. Ukuran dataset ini tidak digunakan untuk mengklaim skala big data atau keunggulan kecepatan Spark.

## Hasil eksperimen

MAE, RMSE, skill score, jumlah data uji, dan interval antarstasiun disimpan per horizon dan per pembagian lokasi di `data/processed/pm25_regression_metrics.csv`. Hasil ringkas antar-seed berada di `data/processed/pm25_regression_station_seed_summary.csv`.

Pada pembagian waktu, Random Forest memberi skill MAE 3,6%, 14,9%, 24,1%, dan 6,9% untuk horizon 1, 3, 6, dan 24 jam. Pada tiga pembagian lokasi baru, rata-rata skill MAE Random Forest masing-masing 2,0%, 13,6%, 22,2%, dan 5,0%. Interval bootstrap antarstasiun positif pada ketiga pembagian untuk horizon 3 dan 6 jam, tetapi tidak pada horizon 1 jam. Pada 24 jam, interval hanya positif pada satu dari tiga pembagian. Hasil ini menunjukkan model paling konsisten memberi nilai tambah pada horizon 3–6 jam dalam data yang diuji, bukan pada semua jarak ramalan.

Tiga seed menguji kepekaan terhadap pemilihan lokasi; hasilnya bukan tiga eksperimen independen. Pengujian lokasi baru mencakup 8–14 stasiun dengan pasangan data valid per pembagian. Karena jumlah dan komposisi lokasinya terbatas, temuan ini belum dapat digeneralisasi ke seluruh stasiun di Indonesia.

## Menjalankan pipeline

Perintah berikut dijalankan dari root repository di Windows PowerShell. Docker menyediakan Hadoop dan Spark; `OPENAQ_API_KEY` diperlukan hanya jika data mentah perlu diambil ulang.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Ambil data jika belum tersedia:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python src/ingestion/01_ingest_openaq.py
```

Nyalakan layanan, unggah data mentah ke HDFS, lalu jalankan preprocessing:

```powershell
docker compose up -d --build
docker exec kelompok8-namenode bash -c "hdfs dfsadmin -safemode wait && hdfs dfs -mkdir -p /user/kelompok8/air_quality/raw && hdfs dfs -put -f /app/data/raw/openaq_raw.csv /user/kelompok8/air_quality/raw/"
docker exec -u root kelompok8-spark-master chmod -R 777 /app/data/processed
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/02_preprocessing_eda.py
```

Jalankan eksperimen regresi:

```powershell
docker exec kelompok8-spark-master /opt/spark/bin/spark-submit --master spark://kelompok8-spark-master:7077 /app/src/spark/03_pm25_regression.py
```

Hasil metrik tiap horizon dan pembagian lokasi tersimpan di `data/processed/pm25_regression_metrics.csv`. Ringkasan antar-seed disimpan di `data/processed/pm25_regression_station_seed_summary.csv`; daftar lokasi yang dipilih dan lokasi yang memiliki data uji valid dicatat di `data/processed/pm25_regression_split.json`. Grafik dapat dibuat dengan `python src/visualization/06_generate_charts.py`, sedangkan dashboard dijalankan dengan `streamlit run src/dashboard/07_dashboard.py`.

Pipeline proyek memakai Docker Compose untuk menjalankan Hadoop dan Spark. HDFS menyimpan input mentah; Spark mengubah, membersihkan, dan menganalisis data lalu melatih model melalui MLlib. Teknologi tersebut mendukung alur pemrosesan dan replikasi proyek, tetapi tidak menjadi novelty dengan sendirinya. Kami tidak mengklaim dataset telah berskala big data atau Spark lebih cepat tanpa pengujian khusus.

Klasifikasi ISPU LinearSVC pada skrip 04 dan 05 merupakan eksperimen terdahulu dan bukan hasil utama penelitian ini.

## Susunan berkas

- `src/ingestion/01_ingest_openaq.py` - pengambilan data OpenAQ.
- `src/spark/02_preprocessing_eda.py` - preprocessing, pembentukan data analisis, dan EDA dengan Spark.
- `src/spark/03_pm25_regression.py` - prediksi PM2.5, persistence, dan evaluasi dua skenario.
- `src/spark/feature_engineering.py`, `src/spark/utils.py` - modul pendukung pipeline.
- `src/spark/04_mllib_pipeline.py`, `src/evaluation/05_evaluate_models.py` - eksperimen klasifikasi terdahulu.
- `src/visualization/06_generate_charts.py`, `src/dashboard/07_dashboard.py` - grafik dan dashboard.
- `notebooks/AirQuality_BigData_Pipeline.ipynb` - ringkasan pipeline dan hasil.

Nama internal container masih memakai awalan `kelompok8-` demi kompatibilitas konfigurasi Docker yang sudah ada; identitas kelompok pada laporan adalah Kelompok 3.
