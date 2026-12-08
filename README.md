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

Data berasal dari OpenAQ API v3. Snapshot yang digunakan mencakup sekitar 182 ribu baris mentah long-format dari 83 stasiun. Untuk tiap horizon, eksperimen hanya memakai pasangan PM2.5 yang terukur pada waktu asal dan waktu target, dengan jarak tepat satu, tiga, enam, atau 24 jam. Nilai imputasi tidak dipakai sebagai target atau ramalan persistence. Fitur lag dan rolling dihitung dari waktu asal atau riwayat sebelumnya; tidak ada jendela fitur yang mengambil pengamatan setelah waktu prediksi. Model dilatih pada 80% periode awal dan diuji pada bagian waktu berikutnya; data latih yang targetnya dapat melewati batas waktu dikeluarkan sepanjang horizon terkait. Untuk uji lokasi baru, stasiun dengan pasangan uji pada periode mendatang dibagi menjadi lima fold; setiap fold dikeluarkan seluruhnya dari pelatihan saat diuji. Ukuran dataset ini tidak digunakan untuk mengklaim skala big data atau keunggulan kecepatan Spark.

## Hasil eksperimen

MAE, RMSE, skill score, jumlah data uji, dan interval antarstasiun disimpan per horizon dan fold lokasi di `data/processed/pm25_regression_metrics.csv`. Ringkasan fold lokasi berada di `data/processed/pm25_regression_station_fold_summary.csv` dan `data/processed/pm25_regression_diurnal_fold_summary.csv`.

Hasil perbandingan persistence dan diurnal persistence disimpan per fold di `data/processed/pm25_regression_metrics.csv`. Diurnal persistence dihitung hanya pada subset uji yang memiliki pengukuran tepat 24 jam sebelum waktu asal. Interval bootstrap 95% membandingkan gain galat per stasiun dengan stasiun sebagai unit resampling; interval merangkum variasi antarstasiun dalam fold tersebut dan bukan ketidakpastian seluruh stasiun di Indonesia. `data/processed/pm25_regression_split.json` mencatat daftar stasiun setiap fold, cakupan eligible, aturan cutoff, dan hasil pemeriksaan overlap.

Analisis pengaruh lokasi memakai `data/processed/pm25_regression_station_metrics.csv`, yang mencatat MAE model, dua baseline, dan jumlah pasangan uji pada setiap stasiun-fold. Jalankan `python -m src.analysis.08_station_robustness` untuk menghasilkan ringkasan berbobot maupun setara per stasiun, kontribusi lima gain positif terbesar, serta rentang analisis leave-one-station-out di `data/processed/pm25_station_robustness_summary.csv`.

Pada pemeriksaan leave-one-station-out atas lima fold gabungan, gain MAE berbobot jumlah pasangan uji Random Forest terhadap persistence tetap positif pada keempat horizon: **0,20; 1,56; 3,21; dan 0,69 µg/m³** untuk 1, 3, 6, dan 24 jam. Rentang setelah satu stasiun dikeluarkan berturut-turut **0,18–0,24; 1,50–1,65; 3,11–3,36; dan 0,63–0,82 µg/m³**. Lima kontribusi positif terbesar mencakup sekitar **20–34%** dari total kontribusi gain positif berbobot; hasil agregat tidak tampak bergantung pada satu stasiun saja, walaupun pemeriksaan ini bukan validasi independen dan tidak mengukur kestabilan di luar 55 stasiun yang diuji.

Pada lima fold lokasi, Random Forest memberi skill MAE rata-rata terhadap persistence sebesar **3,2%, 14,1%, 23,3%, dan 6,2%** pada horizon 1, 3, 6, dan 24 jam. Batas bawah interval gain MAE per stasiun positif pada 3/5 fold untuk horizon 1 jam, 4/5 untuk 3 jam, 4/5 untuk 6 jam, dan 2/5 untuk 24 jam. Terhadap diurnal persistence, skill MAE rata-ratanya **45,8%, 15,6%, 6,5%, dan 6,2%** pada subset berpasangan; interval antarstasiun positif pada 5/5 fold untuk horizon 1 jam, 4/5 untuk 3 jam, 3/5 untuk 6 jam, dan 3/5 untuk 24 jam. Jadi hasil terkuat dan paling konsisten relatif terhadap persistence biasa berada pada 3–6 jam; hasil diurnal perlu dibaca bersama cakupan subset dan variasi antar-fold.

Lima fold mencakup seluruh 55 stasiun yang memiliki pasangan uji valid untuk setiap horizon: setiap stasiun masuk tepat satu fold sebagai lokasi uji dan tidak digunakan saat melatih model fold tersebut. Evaluasi temporal memberi Random Forest skill MAE 3,6%, 14,9%, 24,1%, dan 6,9% terhadap persistence pada horizon 1, 3, 6, dan 24 jam. Fold bukan replikasi independen, sehingga hasil tetap terbatas pada snapshot dan stasiun yang tersedia.

## Posisi terhadap penelitian terdahulu

Penelitian PM2.5 di Indonesia sudah mencakup beberapa pendekatan dan skala. Safira, Kuswanto, dan Ahsan membandingkan SETAR-Tree dengan LSTM menggunakan data harian dari satu stasiun DKI4 di Jakarta; data November 2023 dipakai sebagai periode uji. Jaya dan Folmer mengembangkan pendekatan spasiotemporal dua tahap untuk menangani data hilang dan menghasilkan prediksi harian pada 13 stasiun Jakarta, termasuk estimasi untuk unit spasial yang tidak tersampel. Febrian dan Permai menguji CNN-LSTM untuk prediksi PM2.5 harian di Jakarta Pusat dengan konfigurasi data polutan saja maupun polutan dan meteorologi, untuk kebutuhan prediksi tujuh hari.

| Studi | Data dan sasaran | Perbedaan dengan eksperimen ini |
|---|---|---|
| Safira et al. (2025) | PM2.5 harian, satu stasiun DKI4; SETAR-Tree dibanding LSTM | Bukan evaluasi lintas stasiun; fokusnya membandingkan dua model pada satu lokasi. |
| Jaya & Folmer (2024) | PM2.5 harian, 13 stasiun Jakarta; prakiraan spasiotemporal dan prediksi unit yang tidak tersampel | Fokus pada model spasial resolusi tinggi dan penanganan observasi hilang, bukan perbandingan model jam-jaman terhadap persistence. |
| Febrian & Permai (2025) | PM2.5 harian Jakarta Pusat; CNN-LSTM, dua konfigurasi prediktor, horizon sampai tujuh hari | Berbeda pada frekuensi, model, dan desain validasi yang dilaporkan; bukan uji pemisahan stasiun dari pelatihan seperti di sini. |
| Khati & Khati (2026, preprint belum ditelaah sejawat) | Data PM2.5 per jam dari dua sensor OpenAQ di Kathmandu; horizon 1–24 jam, persistence dan diurnal persistence | Sangat dekat pada penggunaan OpenAQ dan persistence. Berbeda pada wilayah, dua sensor saja, serta fokusnya pada prakiraan perubahan dan SHAP; bukan pembagian stasiun-uji dari model latih. Studi ini juga menunjukkan baseline diurnal dapat menjadi pembanding kuat pada horizon tertentu. |
| Shukla & Goel (2026) | Data per jam dari 12 stasiun Beijing; 1–24 jam; persistence, LSTM dan graph model; lima seed | Sudah menggabungkan multi-horizon, persistence, banyak stasiun, dan variasi seed. Karena itu kombinasi desain tersebut sendiri bukan kebaruan. Fokus artikel ini perlu dibatasi pada evaluasi komparatif data OpenAQ Indonesia dan pengujian lokasi baru. |

Dengan demikian, celah yang layak diuji bukan klaim bahwa prediksi PM2.5, penggunaan OpenAQ, baseline persistence, multi-horizon, atau evaluasi multi-stasiun belum pernah dilakukan. Fokus pembeda sementara adalah evaluasi data OpenAQ Indonesia dengan pengujian stasiun terpisah dan perbandingan skill menurut horizon. Hasil lima-fold memberi bukti awal yang lebih lengkap, tetapi tidak memperkenalkan metode baru dan belum membenarkan generalisasi luas di luar lokasi yang diuji.

**Sumber utama**

- Safira, D. A., Kuswanto, H., & Ahsan, M. (2025). “Improving the Forecast Accuracy of PM2.5 Using SETAR-Tree Method: Case Study in Jakarta, Indonesia.” *Atmosphere*, 16(1), 23. [https://doi.org/10.3390/atmos16010023](https://doi.org/10.3390/atmos16010023)
- Jaya, I. G. N. M., & Folmer, H. (2024). “High-Resolution Spatiotemporal Forecasting with Missing Observations Including an Application to Daily Particulate Matter 2.5 Concentrations in Jakarta Province, Indonesia.” *Mathematics*, 12(18), 2899. [https://doi.org/10.3390/math12182899](https://doi.org/10.3390/math12182899)
- Febrian, S., & Permai, S. D. (2025). “PM2.5 Index Prediction in Central Jakarta Using Pollution and Meteorological Data With CNN-LSTM.” *E3S Web of Conferences*, 680, 00067. [https://doi.org/10.1051/e3sconf/202568000067](https://doi.org/10.1051/e3sconf/202568000067)
- Khati, K., & Khati, D. (2026). “Forecasting Hourly PM₂.₅ Changes at Two Monitoring Stations in Kathmandu with Open Data: Explainable Machine Learning Benchmarked Against Persistence.” EarthArXiv preprint, belum ditelaah sejawat. [https://doi.org/10.31223/X58811](https://doi.org/10.31223/X58811)
- Shukla, S., & Goel, G. (2026). “Does a Station Graph Help? Multi-Horizon PM2.5 Forecasting at Twelve Beijing Monitoring Stations.” *International Journal of Computer Sciences and Engineering*, 14(11), 27–37. [https://doi.org/10.26438/ijcse.v14i11.7606](https://doi.org/10.26438/ijcse.v14i11.7606)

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

Hasil metrik tiap horizon dan fold lokasi tersimpan di `data/processed/pm25_regression_metrics.csv`. Ringkasan fold disimpan di `data/processed/pm25_regression_station_fold_summary.csv` dan `data/processed/pm25_regression_diurnal_fold_summary.csv`; cakupan stasiun tiap fold dicatat di `data/processed/pm25_regression_split.json`. File ringkasan `*_seed_summary.csv` berasal dari eksperimen lama tiga-seed dan bukan ringkasan hasil final lima-fold. Grafik dapat dibuat dengan `python src/visualization/06_generate_charts.py`, sedangkan dashboard dijalankan dengan `streamlit run src/dashboard/07_dashboard.py`.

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
