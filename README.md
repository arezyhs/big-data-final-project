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

Data berasal dari snapshot OpenAQ API v3, endpoint per jam `/v3/sensors/{sensor_id}/hours`, yang memberikan nilai rata-rata jam dari sensor. File mentah berisi 182.546 baris long-format, 83 `location_id`, rentang 1 Januari 2025–2 Desember 2026 UTC; 175.586 baris adalah PM2.5. Timestamp yang dipakai adalah `period.datetimeTo.utc` (fallback ke `datetimeFrom.utc`). Field unit PM2.5/PM10 pada byte mentah merepresentasikan simbol µg/m³, tetapi sebagian karakter unit tidak terbaca konsisten oleh decoder CSV; karena itu unit tersebut perlu diverifikasi terhadap metadata OpenAQ dan tidak dijadikan dasar konversi tambahan. API mengambil data sampai 31 Desember 2026 sesuai konfigurasi, tetapi snapshot aktual berhenti pada 2 Desember, sehingga itulah batas data yang dianalisis. Replikasi yang persis memerlukan snapshot dan tanggal pengambilan yang sama; file data tidak disertakan dalam Git. Manifest snapshot lokal (jumlah baris, lokasi, rentang, parameter, hash SHA-256, dan kesenjangan metadata) ada di `docs/openaq_snapshot_manifest.json`; buat ulang dengan `python -m src.analysis.09_create_data_manifest`.

Preprocessing memfilter nilai null/negatif, mem-pivot ke satu baris per stasiun dan timestamp, lalu memberi flag observed sebelum imputasi. Pipeline bersih memiliki 76 stasiun, dan laporan kualitas menunjukkan PM2.5 terukur pada 100% baris tersebut; imputation train-only terutama untuk polutan lain dan nilai imputasi tidak dipakai untuk target atau baseline PM2.5. Target untuk horizon *h* adalah pengukuran aktual tepat *h* jam setelah waktu asal; pasangan yang tidak memiliki target terukur tepat pada waktu itu tidak digunakan. Fitur historis PM2.5 dan waktu siklik (jam/bulan UTC) diambil dari baris waktu asal. Lag dan rolling memakai jendela timestamp, bukan indeks baris; fitur yang tidak tersedia kemudian diisi dengan nilai PM2.5 saat asal atau konstanta yang disebutkan dalam kode. Karena itu, kinerja yang diukur adalah ramalan bersyarat pada adanya pengukuran PM2.5 di waktu asal dan target, bukan cakupan semua jam kalender.

Cutoff temporal dihitung pada persentil ke-80 waktu asal yang valid untuk setiap horizon. Pelatihan memakai waktu asal hingga cutoff dikurangi horizon (*embargo*); pengujian temporal memakai waktu asal setelah cutoff. Dalam validasi spasial lima-fold, stasiun yang memiliki pasangan uji sesudah cutoff dibagi menjadi fold yang saling lepas; seluruh data stasiun fold uji dikeluarkan dari pelatihan, dan uji hanya dinilai sesudah cutoff. Estimator yang dibandingkan adalah Spark MLlib Linear Regression (`maxIter=50`, `regParam=0.1`) dan Random Forest (`80` pohon, kedalaman maksimum `8`, subsampling `0.8`, seed `42`), menggunakan 13 fitur numerik PM2.5 historis dan siklik. Metrik utama MAE dan RMSE; skill MAE didefinisikan `1 − MAE_model / MAE_baseline`. Bootstrap berpasangan memakai stasiun sebagai unit resampling (2.000 replikasi), bukan jam individual. Lima fold adalah partisi cakupan stasiun, bukan lima replikasi independen.

## Hasil eksperimen

MAE, RMSE, skill score, jumlah data uji, dan interval antarstasiun disimpan per horizon dan fold lokasi di `data/processed/pm25_regression_metrics.csv`. Ringkasan fold lokasi berada di `data/processed/pm25_regression_station_fold_summary.csv` dan `data/processed/pm25_regression_diurnal_fold_summary.csv`.

Hasil perbandingan persistence dan diurnal persistence disimpan per fold di `data/processed/pm25_regression_metrics.csv`. Diurnal persistence dihitung hanya pada subset uji yang memiliki pengukuran tepat 24 jam sebelum waktu asal. Interval bootstrap 95% membandingkan gain galat per stasiun dengan stasiun sebagai unit resampling; interval merangkum variasi antarstasiun dalam fold tersebut dan bukan ketidakpastian seluruh stasiun di Indonesia. `data/processed/pm25_regression_split.json` mencatat daftar stasiun setiap fold, cakupan eligible, aturan cutoff, dan hasil pemeriksaan overlap.

Analisis pengaruh lokasi memakai `data/processed/pm25_regression_station_metrics.csv`, yang mencatat MAE model, dua baseline, dan jumlah pasangan uji pada setiap stasiun-fold. Jalankan `python -m src.analysis.08_station_robustness` untuk menghasilkan ringkasan berbobot maupun setara per stasiun, kontribusi lima gain positif terbesar, serta rentang analisis leave-one-station-out di `data/processed/pm25_station_robustness_summary.csv`. Manifest reproducibility data dapat dibuat dengan `python -m src.analysis.09_create_data_manifest`.

Pada pemeriksaan leave-one-station-out atas lima fold gabungan, gain MAE berbobot jumlah pasangan uji Random Forest terhadap persistence tetap positif pada keempat horizon: **0,20; 1,56; 3,21; dan 0,69 µg/m³** untuk 1, 3, 6, dan 24 jam. Rentang setelah satu stasiun dikeluarkan berturut-turut **0,18–0,24; 1,50–1,65; 3,11–3,36; dan 0,63–0,82 µg/m³**. Lima kontribusi positif terbesar mencakup sekitar **20–34%** dari total kontribusi gain positif berbobot; hasil agregat tidak tampak bergantung pada satu stasiun saja, walaupun pemeriksaan ini bukan validasi independen dan tidak mengukur kestabilan di luar 55 stasiun yang diuji.

Pada lima fold lokasi, Random Forest memberi skill MAE rata-rata terhadap persistence sebesar **3,2%, 14,1%, 23,3%, dan 6,2%** pada horizon 1, 3, 6, dan 24 jam. Batas bawah interval gain MAE per stasiun positif pada 3/5 fold untuk horizon 1 jam, 4/5 untuk 3 jam, 4/5 untuk 6 jam, dan 2/5 untuk 24 jam. Terhadap diurnal persistence, skill MAE rata-ratanya **45,8%, 15,6%, 6,5%, dan 6,2%** pada subset berpasangan; interval antarstasiun positif pada 5/5 fold untuk horizon 1 jam, 4/5 untuk 3 jam, 3/5 untuk 6 jam, dan 3/5 untuk 24 jam. Jadi hasil terkuat dan paling konsisten relatif terhadap persistence biasa berada pada 3–6 jam; hasil diurnal perlu dibaca bersama cakupan subset dan variasi antar-fold.

Lima fold mencakup seluruh 55 stasiun yang memiliki pasangan uji valid untuk setiap horizon: setiap stasiun masuk tepat satu fold sebagai lokasi uji dan tidak digunakan saat melatih model fold tersebut. Evaluasi temporal memberi Random Forest skill MAE 3,6%, 14,9%, 24,1%, dan 6,9% terhadap persistence pada horizon 1, 3, 6, dan 24 jam. Fold bukan replikasi independen, sehingga hasil tetap terbatas pada snapshot dan stasiun yang tersedia.

## Posisi terhadap penelitian terdahulu

Penelitian PM2.5 di Indonesia sudah mencakup beberapa pendekatan dan skala. Safira, Kuswanto, dan Ahsan membandingkan SETAR-Tree dengan LSTM menggunakan data harian dari satu stasiun DKI4 di Jakarta; Jaya dan Folmer mengembangkan pendekatan spasiotemporal untuk prediksi harian di 13 stasiun Jakarta dengan observasi hilang; Febrian dan Permai menguji CNN-LSTM untuk prediksi PM2.5 harian Jakarta Pusat dengan data polutan dan meteorologi. Ketiganya membahas tujuan dan skala berbeda dari evaluasi per jam berbasis OpenAQ ini. Studi terdekat secara desain adalah Khati & Khati karena menggunakan OpenAQ per jam dan baseline persistence; studi Beijing oleh Shukla & Goel juga relevan untuk multi-horizon, banyak stasiun dan pembandingan persistence. Kedua studi tersebut membatasi klaim kebaruan: kombinasi multi-horizon, persistence, data multi-stasiun bukan novelty yang dapat diklaim di sini.

| Studi | Data dan sasaran | Perbedaan dengan eksperimen ini |
|---|---|---|
| Safira et al. (2025) | PM2.5 harian, satu stasiun DKI4; SETAR-Tree dibanding LSTM | Bukan evaluasi lintas stasiun; fokusnya membandingkan dua model pada satu lokasi. |
| Jaya & Folmer (2024) | PM2.5 harian, 13 stasiun Jakarta; prakiraan spasiotemporal dan prediksi unit yang tidak tersampel | Fokus pada model spasial resolusi tinggi dan penanganan observasi hilang, bukan perbandingan model jam-jaman terhadap persistence. |
| Febrian & Permai (2025) | PM2.5 harian Jakarta Pusat; CNN-LSTM, dua konfigurasi prediktor, horizon sampai tujuh hari | Berbeda pada frekuensi, model, dan desain validasi yang dilaporkan; bukan uji pemisahan stasiun dari pelatihan seperti di sini. |
| Khati & Khati (2026, preprint belum ditelaah sejawat) | Data PM2.5 per jam dari dua sensor OpenAQ di Kathmandu; horizon 1–24 jam, persistence dan diurnal persistence | Sangat dekat pada penggunaan OpenAQ dan persistence. Berbeda pada wilayah, dua sensor saja, serta fokusnya pada prakiraan perubahan dan SHAP; bukan pembagian stasiun-uji dari model latih. Studi ini juga menunjukkan baseline diurnal dapat menjadi pembanding kuat pada horizon tertentu. |
| Shukla & Goel (2026) | Data per jam dari 12 stasiun Beijing; 1–24 jam; persistence, LSTM dan graph model; lima seed | Sudah menggabungkan multi-horizon, persistence, banyak stasiun, dan variasi seed. Karena itu kombinasi desain tersebut sendiri bukan kebaruan. Fokus artikel ini perlu dibatasi pada evaluasi komparatif data OpenAQ Indonesia dan pengujian lokasi baru. |

Dengan demikian, celah yang layak diuji bukan klaim bahwa prediksi PM2.5, penggunaan OpenAQ, baseline persistence, multi-horizon, atau evaluasi multi-stasiun belum pernah dilakukan. Fokus pembeda sementara adalah evaluasi data OpenAQ Indonesia dengan pengujian stasiun terpisah dan perbandingan skill menurut horizon. Hasil lima-fold memberi bukti awal yang lebih lengkap, tetapi tidak memperkenalkan metode baru dan belum membenarkan generalisasi luas di luar lokasi yang diuji.

Telaah di atas adalah pemetaan awal, bukan systematic review: strategi pencarian dan seleksi studi belum mengikuti protokol PRISMA, dan belum mencakup seluruh literatur Indonesia/Asia. Untuk naskah jurnal, pencarian perlu diulang dengan rentang tahun, basis data, kata kunci, dan kriteria inklusi yang dicatat; terutama untuk mencari studi OpenAQ multi-lokasi atau transfer lintas stasiun lain. Ringkasan studi ditautkan ke halaman penerbit atau repositori preprint dan tidak dimaksudkan sebagai perbandingan skor langsung karena dataset, target, metrik, dan skema uji berbeda.

### Keterbatasan pengukuran dan interpretasi

OpenAQ mengagregasi data dari banyak penyedia; platform memuat baik pemantauan referensi maupun sensor berbiaya rendah. Snapshot proyek ini tidak mempertahankan metadata sensor/instrumen, penyedia, pemilik, tipe sensor, metode kalibrasi, atau ketidakpastian pengukuran pada tabel analisis, sehingga kami tidak dapat menyatakan semua nilai berasal dari monitor setara atau tervalidasi sebagai instrumen referensi. Nilai per jam juga merupakan agregat mean yang disediakan API, bukan pengukuran mentah pada frekuensi lebih tinggi. Pipeline menghapus nilai negatif dan null, tetapi tidak melakukan validasi kolokasi terhadap stasiun referensi, kalibrasi sensor, atau koreksi meteorologis. Kesimpulan karenanya menyangkut kemampuan memprediksi rekaman PM2.5 pada snapshot ini, bukan akurasi paparan absolut atau keterwakilan seluruh wilayah Indonesia. Ketidaklengkapan data dan seleksi pasangan tepat pada horizon dapat menimbulkan bias cakupan; hasil harus dibaca sebagai evaluasi bersyarat. Metadata lisensi dan atribusi sumber asli juga tidak ikut tersimpan dalam CSV turunan. Sebelum publikasi atau distribusi ulang dataset, pemilik sumber dan lisensi tiap lokasi perlu ditarik dari API dan atribusi OpenAQ serta sumber asli harus dipenuhi. OpenAQ menyatakan persyaratan lisensi mengikuti sumber asal dan atribusi sumber asli mungkin diwajibkan; kami belum memverifikasi ketentuan per lokasi, jadi dataset belum siap didistribusikan ulang.

Horizon 24 jam berarti nilai satu pengamatan per jam yang tercatat tepat 24 jam kemudian; nilai ini tidak otomatis sama dengan rerata 24 jam yang dipakai pedoman kesehatan. Baseline diurnal adalah pengukuran tepat 24 jam sebelum waktu asal dan hanya dibandingkan pada subset dengan nilai tersebut tersedia. Ia identik dengan persistence untuk horizon target 24 jam. Ambang WHO 24 jam tidak digunakan sebagai label atau klaim risiko dalam eksperimen regresi.

**Sumber utama**

- Safira, D. A., Kuswanto, H., & Ahsan, M. (2025). “Improving the Forecast Accuracy of PM2.5 Using SETAR-Tree Method: Case Study in Jakarta, Indonesia.” *Atmosphere*, 16(1), 23. [https://doi.org/10.3390/atmos16010023](https://doi.org/10.3390/atmos16010023)
- Jaya, I. G. N. M., & Folmer, H. (2024). “High-Resolution Spatiotemporal Forecasting with Missing Observations Including an Application to Daily Particulate Matter 2.5 Concentrations in Jakarta Province, Indonesia.” *Mathematics*, 12(18), 2899. [https://doi.org/10.3390/math12182899](https://doi.org/10.3390/math12182899)
- Febrian, S., & Permai, S. D. (2025). “PM2.5 Index Prediction in Central Jakarta Using Pollution and Meteorological Data With CNN-LSTM.” *E3S Web of Conferences*, 680, 00067. [https://doi.org/10.1051/e3sconf/202568000067](https://doi.org/10.1051/e3sconf/202568000067)
- Khati, K., & Khati, D. (2026). “Forecasting Hourly PM₂.₅ Changes at Two Monitoring Stations in Kathmandu with Open Data: Explainable Machine Learning Benchmarked Against Persistence.” EarthArXiv preprint, belum ditelaah sejawat. [https://doi.org/10.31223/X58811](https://doi.org/10.31223/X58811)
- Shukla, S., & Goel, G. (2026). “Does a Station Graph Help? Multi-Horizon PM2.5 Forecasting at Twelve Beijing Monitoring Stations.” *International Journal of Computer Sciences and Engineering*, 14(11), 27–37. [https://doi.org/10.26438/ijcse.v14i11.7606](https://doi.org/10.26438/ijcse.v14i11.7606)
- World Health Organization. (2021). *WHO global air quality guidelines: particulate matter (PM2.5 and PM10), ozone, nitrogen dioxide, sulfur dioxide and carbon monoxide*. [https://www.who.int/publications/i/item/9789240034228](https://www.who.int/publications/i/item/9789240034228)
- OpenAQ. *API v3 Measurements resource* (definisi `/hours` sebagai rerata per jam) dan *Frequently Asked Questions* (keragaman sumber dan perizinan data). [Measurements](https://docs.openaq.org/resources/measurements); [FAQ](https://docs.openaq.org/about/faq); [Data policy](https://docs.openaq.org/docs/data-policy). Diakses 9 Desember 2026.

## Penilaian kesiapan naskah (sementara)

**Status: belum siap dikirim sebagai artikel SINTA 3; untuk SINTA 4 juga masih perlu revisi substansial.** Kekuatan yang sudah ada ialah pertanyaan empiris terukur, baseline persistence, temporal cutoff dengan embargo, pemisahan stasiun uji, cakupan seluruh 55 stasiun eligible, uji leave-one-station-out, dan batas klaim yang hati-hati. Namun skill MAE Random Forest terhadap persistence hanya 3,2%, 14,1%, 23,3%, dan 6,2% pada horizon 1, 3, 6, dan 24 jam; hasil fold 1-jam bervariasi dan konsistensi 24-jam lebih rendah. Belum ada uji inferensial formal yang menangani dependensi temporal, evaluasi pada periode waktu independen kedua, validasi sensor terhadap monitor referensi, dan arsip data yang benar-benar dapat dibagikan untuk replikasi. Manifest hash sudah dibuat, tetapi snapshot mentah tidak di Git, tanggal unduh tidak diketahui, dan atribusi/lisensi sumber asli belum dipulihkan; jadi arsip data belum lengkap. Telaah pustaka belum sistematis dan belum tersedia naskah penuh (abstrak, pembahasan, tabel karakteristik stasiun, diagram alir, serta kepatuhan template jurnal).

Keputusan realistis: saat ini proyek layak diposisikan sebagai hasil empiris awal, bukan naskah siap submit. Sebelum memilih target, tuntaskan atribusi/lisensi sumber OpenAQ, arsipkan snapshot dan manifest (tanggal unduh, parameter, rentang, hash, versi kode), dokumentasikan metadata sensor/lokasi, pertimbangkan periode uji kedua atau inferensi yang sesuai dependensi serial, lakukan pencarian literatur sistematis, lalu susun naskah penuh. Status akreditasi harus diperiksa langsung di SINTA/ARJUNA pada saat pengiriman; peringkat melekat pada jurnal dan periode akreditasinya, bukan pada artikel.

### Kandidat jurnal untuk ditinjau, bukan rekomendasi submit sekarang

| Prioritas awal | Alasan kecocokan | Hal yang wajib dicek ulang |
|---|---|---|
| [JuTISI](https://sinta.kemdiktisaintek.go.id/journals/profile/3410) — profil SINTA menampilkan SINTA 3 saat diperiksa | Scope resmi mencakup *machine learning*, *data analytics*, dan *data mining*. Pedoman meminta format IMRAD, abstrak Indonesia/Inggris maks. 250 kata, setidaknya 12 referensi dengan 50% artikel jurnal dan publikasi 10 tahun terakhir, serta panjang 3.500–7.500 kata. Ini tampak paling sesuai untuk versi ilmu komputer/informatika bila kontribusi empiris dan metodologi diperkuat. | Peringkat aktif pada saat submit, template/aturan terbaru, jumlah referensi dan APC/biaya. Halaman pedoman menyatakan naskah harus mengikuti template dan double-blind review. |
| [Indonesian Journal of Artificial Intelligence and Data Mining](https://sinta.kemdiktisaintek.go.id/journals/profile/6365) — profil SINTA menampilkan SINTA 3 saat diperiksa | Scope resmi mencakup predictive analytics dan aplikasi lingkungan; topik cocok secara bidang. | Jurnal secara khusus mendorong metodologi inovatif/model komputasi cerdas. Karena studi ini tidak mengusulkan model baru, kecocokan aktual lebih lemah daripada JuTISI kecuali kontribusi analisis/reproducibility ditingkatkan. Pedoman, status saat submit, serta persyaratan gambar/biografi penulis juga perlu diperiksa. |
| [JIKO (Jurnal Informatika dan Komputer)](https://sinta.kemdiktisaintek.go.id/journals/profile/103) — profil SINTA menampilkan SINTA 4 saat diperiksa | Alternatif lebih rendah peringkat dengan artikel machine learning/regresi pada daftar terbitan terkini. | Scope dan pedoman resmi terkini, status SINTA, kualitas kebaruan yang diminta, serta biaya dan jadwal. |

Peringkat di atas adalah hasil pengecekan profil SINTA yang tersedia pada **9 Desember 2026**, bukan jaminan bahwa status atau periode akreditasi tetap sama ketika naskah dikirim. Ini juga bukan penilaian peluang diterima. JuTISI merupakan kandidat target SINTA 3 yang paling jelas dari sisi scope yang berhasil diverifikasi; namun artikel ini masih perlu diperkuat sebelum layak dipertimbangkan untuk jurnal tersebut.

Rujukan pemeriksaan target: [profil JuTISI di SINTA](https://sinta.kemdiktisaintek.go.id/journals/profile/3410), [scope JuTISI](https://journal.maranatha.edu/index.php/jutisi/focusandscope), [pedoman JuTISI](https://journal.maranatha.edu/index.php/jutisi/panduan_penulisan), [profil IJAIDM di SINTA](https://sinta.kemdiktisaintek.go.id/journals/profile/6365), [scope IJAIDM](https://ejournal.uin-suska.ac.id/index.php/IJAIDM/focus-and-scope), [pedoman IJAIDM](https://ejournal.uin-suska.ac.id/index.php/IJAIDM/guideline-author), dan [profil JIKO di SINTA](https://sinta.kemdiktisaintek.go.id/journals/profile/103). Diakses 9 Desember 2026.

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
