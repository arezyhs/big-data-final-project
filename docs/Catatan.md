# Evaluasi Klasifikasi ISPU t+1 Menggunakan Spark MLlib

**Proyek Akhir Mata Kuliah Big Data - Kelompok 3, Program Studi Informatika, Universitas Negeri Surabaya**

## Fokus dan pertanyaan penelitian

Label kualitas udara yang berasal dari rerata bergerak 24 jam mungkin sangat persisten antarjam. Karena itu, proyek ini menguji satu masalah utama: **apakah LinearSVC pada Spark MLlib memberi prediksi kelas ISPU t+1 yang lebih baik daripada baseline persistence (kelas saat ini diteruskan ke jam berikutnya)?**

Pada evaluasi yang tersedia, persistence memperoleh accuracy 0,9971 dan recall kelas positif 0,9726; LinearSVC memperoleh accuracy 0,9716 dan recall positif 0,4790. ML tidak mengungguli baseline pada eksperimen ini. Temuan ini memperlihatkan pentingnya pembanding sederhana dan keterbatasan formulasi target rolling 24 jam.

## Dataset dan label

Sumber data adalah OpenAQ API v3, pengukuran per jam di Indonesia, 2025?2026. Terdapat 182.546 baris mentah long-format dari 83 stasiun. Setelah pivot dan pembersihan tersisa 170.128 baris basis dan 160.327 baris berlabel.

Sub-indeks PM2.5 dan PM10 dihitung dari rerata bergerak 24 jam yang berakhir pada waktu target; minimum 18 pengukuran aktual. Imputasi tidak digunakan untuk membentuk label. Kelas 0 adalah ISPU ?100 (Baik/Sedang); kelas 1 adalah ISPU ?101 (Tidak Sehat atau lebih buruk). Label pembanding seperti EPA/WHO tidak dicampur ke definisi utama.

PM2.5 terukur penuh, sementara PM10 sekitar 0,36%, O3 sekitar 0,52%, dan gas lain sangat jarang/tidak tersedia. Model karenanya terutama memakai riwayat PM2.5 dan fitur waktu. `status_at_t` adalah data baseline persistence dan bukan fitur model. Target pasangan waktu hanya diterima jika t dan t+1 terpisah tepat satu jam.

## Metode dan implementasi sesuai panduan

1. **Akuisisi:** data pengukuran dikumpulkan melalui OpenAQ API v3; sumber dan lisensi dicatat.
2. **HDFS:** CSV mentah disimpan di HDFS dan dibaca langsung oleh Spark.
3. **Preprocessing Spark:** inspeksi skema/jumlah, pivot long-to-wide, validasi nilai, deduplikasi, imputasi fitur, dan konstruksi label.
4. **Tiga analisis Spark SQL/DataFrame:** statistik/agregasi per stasiun; pola temporal; distribusi/frekuensi kategori ISPU.
5. **MLlib:** LinearSVC, sesuai algoritma yang direkomendasikan untuk kelompok topik kualitas udara.
6. **Evaluasi:** split kronologis 80:20 dengan embargo satu jam; baseline persistence dan mayoritas; accuracy, precision, recall, F1, ROC-AUC, PR-AUC, dan confusion matrix.
7. **Penyajian:** dashboard Streamlit, notebook ringkasan, laporan dan bahan demo.

Data uji berisi 32.029 observasi, dengan 1.645 kelas positif (5,14%). Karena ketidakseimbangan kelas, accuracy dibaca bersama recall dan F1 kelas positif. MongoDB bersifat opsional sesuai panduan dan bukan fokus penelitian.

## Hasil dan pembahasan

| Metode | Accuracy | F1 weighted | Recall ISPU ?101 | F1 ISPU ?101 |
|---|---:|---:|---:|---:|
| Persistence | **0,9971** | **0,9971** | **0,9726** | **0,9721** |
| LinearSVC | 0,9716 | 0,9672 | 0,4790 | 0,6340 |

Persistence mengungguli LinearSVC pada metrik tersebut. Rerata 24 jam pada dua timestamp berurutan berbagi banyak observasi, sehingga status saat ini sangat informatif untuk target satu jam berikutnya. Accuracy tinggi tidak dapat ditafsirkan sebagai nilai tambah ML ketika baseline yang relevan memberikan hasil lebih baik.

Kesimpulan dibatasi pada sumber data, definisi target, periode, lokasi, dan split ini. Persistence tidak serta-merta cukup untuk peringatan operasional atau target lain. Untuk studi lanjutan, target kejadian yang lebih relevan terhadap kebutuhan pengguna perlu dirumuskan sebelum menambah kompleksitas model.

## Keterbatasan dan batas klaim

Distribusi kelas dan lokasi tidak merata; cakupan polutan selain PM2.5 rendah; data tidak memuat koordinat yang memadai untuk pencocokan cuaca. Ukuran dataset sekitar 182 ribu baris tidak mendukung klaim big data berdasarkan volume. Hadoop dan Spark ditunjukkan sebagai arsitektur pengolahan sesuai tugas, bukan sebagai bukti speedup. Tidak ada klaim generalisasi spasial, kausalitas, atau crossover runtime.

## Replikasi

Lihat langkah per langkah dan perintah Windows PowerShell pada `README.md`. Alur inti: ingestion OpenAQ ? upload HDFS ? `src/spark/preprocessing_eda.py` ? `src/spark/mllib_pipeline.py --compare --skip-scalability` ? `src/evaluation/evaluate_models.py --horizons 1` ? grafik/dashboard.

Artefak inti: `data/processed/data_quality_report.csv`, tiga CSV EDA, `data/processed/model_comparison.csv`, dan `data/processed/evaluation/evaluation_detailed.csv`.

## Kesimpulan

Pada klasifikasi ISPU t+1 dengan label rerata bergerak 24 jam, LinearSVC belum mengungguli persistence. Proyek memenuhi rangkaian HDFS, Spark, tiga analisis Spark, MLlib, evaluasi, dan demonstrasi sesuai panduan, sekaligus menunjukkan bahwa baseline yang sesuai menentukan interpretasi performa model.

## Referensi

1. Kementerian Lingkungan Hidup dan Kehutanan Republik Indonesia. Peraturan Menteri LHK No. 14 Tahun 2020 tentang Indeks Standar Pencemar Udara.
2. Shih et al. (2021). ?Design of a Spark Big Data Framework for PM2.5 Air Pollution Forecasting.? *International Journal of Environmental Research and Public Health*. DOI: `10.3390/ijerph18137087`.
3. OpenAQ API v3. https://api.openaq.org/v3.
4. Dokumentasi Apache Hadoop dan Apache Spark 3.5.6.
