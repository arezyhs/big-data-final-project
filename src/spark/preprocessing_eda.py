"""PySpark Preprocessing, Labeling (t+1), dan Exploratory Data Analysis (Spark SQL)."""

from __future__ import annotations

import argparse
import os
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from src.config import (
    HDFS_BASE_PARQUET,
    HDFS_CLEAN_PARQUET,
    HDFS_EDA_DIR,
    HDFS_QUALITY_DIR,
    HDFS_RAW_CSV,
    ISPU_SEDANG_MIN,
    ISPU_TIDAK_SEHAT_MIN,
    LOCAL_BASE_CSV,
    LOCAL_CLEAN_CSV,
    LOCAL_EDA_DIR,
    LOCAL_PROCESSED_DIR,
    LOCAL_RAW_CSV,
    TARGET_PARAMETERS,
    WHO_PM25_24H,
)
from src.spark.feature_engineering import (
    add_base_features,
    add_observed_flags,
)
from src.spark.utils import create_spark_session


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocessing data OpenAQ (Pivot, Cleaning, Labeling t+1) & Spark SQL EDA."
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Baca/tulis dari direktori lokal data/ alih-alih HDFS.",
    )
    parser.add_argument("--input", default=None, help="Override path input CSV.")
    parser.add_argument("--output", default=None, help="Override path output Parquet bersih.")
    parser.add_argument("--eda-dir", default=None, help="Override direktori output EDA.")
    return parser.parse_args()


def load_and_pivot(df_raw: DataFrame) -> DataFrame:
    """Filter nilai tidak valid lalu pivot dari format long ke wide."""
    df_valid = (
        df_raw.withColumn("value", F.col("value").cast(DoubleType()))
        .withColumn("timestamp", F.to_timestamp("timestamp"))
        .filter(F.col("timestamp").isNotNull())
        .filter(F.col("value").isNotNull() & (F.col("value") >= 0.0))
        .withColumn("parameter", F.lower(F.trim(F.col("parameter"))))
        .filter(F.col("parameter").isin(TARGET_PARAMETERS))
    )

    df_wide = (
        df_valid.groupBy("timestamp", "location_id", "location_name", "city", "country")
        .pivot("parameter", TARGET_PARAMETERS)
        .agg(F.avg("value"))
        .dropDuplicates(["timestamp", "location_id"])
    )

    # Pastikan semua kolom parameter target tersedia meskipun kosong di data
    for param in TARGET_PARAMETERS:
        if param not in df_wide.columns:
            df_wide = df_wide.withColumn(param, F.lit(None).cast(DoubleType()))

    return df_wide


def clean_and_impute(
    df_wide: DataFrame, impute_scope: str = "train", train_ratio: float = 0.8
) -> DataFrame:
    """Bersihkan anomali stasiun, filter stasiun <100 jam, dan imputasi median.

    Median dihitung dari periode latih saja (``impute_scope="train"``) agar
    statistik periode uji tidak bocor ke data latih. Untuk PM2.5 yang terukur
    100%, imputasi tidak mengubah nilai; aturan ini terutama menjaga kolom
    polutan lain yang jarang terukur.
    """
    non_null_count = sum(
        F.when(F.col(param).isNotNull(), 1).otherwise(0) for param in TARGET_PARAMETERS
    )
    # Buang stasiun salah tag non-Indonesia (aksara Kiril) dan pastikan >= 1 polutan aktif
    df_filtered = df_wide.filter(non_null_count >= 1).filter(
        ~F.col("location_name").rlike("[\u0400-\u04FF]")
    )

    # Buang stasiun berdurasi sangat pendek (< 100 jam) agar tidak bias sampel kecil
    valid_stations = (
        df_filtered.groupBy("location_id")
        .count()
        .filter(F.col("count") >= 100)
        .select("location_id")
    )
    df_filtered = df_filtered.join(valid_stations, on="location_id", how="inner")

    if impute_scope != "train":
        raise ValueError("impute_scope harus 'train'; statistik full-period dilarang.")
    df_filtered = df_filtered.withColumn("_ts_epoch", F.unix_timestamp("timestamp"))
    cutoff = df_filtered.approxQuantile("_ts_epoch", [train_ratio], 0.0)[0]
    med_source = df_filtered.filter(F.col("_ts_epoch") <= cutoff)

    # Hitung median per stasiun serta median global (dari periode latih) sebagai fallback
    station_medians = med_source.groupBy("location_id").agg(
        *[
            F.expr(f"percentile_approx({p}, 0.5)").alias(f"{p}_st_med")
            for p in TARGET_PARAMETERS
        ]
    )
    global_row = med_source.agg(
        *[
            F.expr(f"percentile_approx({p}, 0.5)").alias(f"{p}_gl_med")
            for p in TARGET_PARAMETERS
        ]
    ).collect()[0]

    df_joined = df_filtered.join(station_medians, on="location_id", how="left")
    for p in TARGET_PARAMETERS:
        gl_val = global_row[f"{p}_gl_med"]
        gl_lit = float(gl_val) if gl_val is not None else 0.0
        # Kolom yang sama sekali tidak terukur tetap NULL (bukan nol palsu).
        if gl_val is not None:
            df_joined = df_joined.withColumn(
                p, F.coalesce(F.col(p), F.col(f"{p}_st_med"), F.lit(gl_lit))
            )
        df_joined = df_joined.drop(f"{p}_st_med")

    return df_joined.drop("_ts_epoch")


def run_eda_queries(
    spark, df_labeled: DataFrame, eda_dir: str, local_eda_dir: str = LOCAL_EDA_DIR
) -> None:
    """Jalankan minimal 3 skenario analisis eksploratif menggunakan Spark SQL.

    Agregat polutan hanya memakai nilai yang benar-benar terukur (``*_observed = 1``).
    Nilai hasil imputasi median tidak boleh ikut dirata-rata: tanpa filter ini stasiun
    tanpa sensor PM10 tampil dengan PM10 = median global, dan NO2 (tidak terukur sama
    sekali) tampil 0,0. Hasilnya NULL bila tidak ada pengukuran.
    """
    df_labeled.createOrReplaceTempView("air_quality_all")
    observed = ",\n            ".join(
        f"CASE WHEN {p}_observed = 1.0 THEN {p} END AS {p}" for p in TARGET_PARAMETERS
    )
    spark.sql(
        f"""
        SELECT
            country, city, location_id, location_name, timestamp, is_unhealthy_t,
            {observed}
        FROM air_quality_all
        """
    ).createOrReplaceTempView("air_quality")

    # 1. Agregasi Spasial per Stasiun / Kota
    q_spatial = spark.sql(
        """
        SELECT
            country,
            city,
            location_id,
            location_name,
            COUNT(*) AS total_hours,
            ROUND(AVG(pm25), 2) AS avg_pm25,
            ROUND(STDDEV(pm25), 2) AS std_pm25,
            ROUND(MAX(pm25), 2) AS max_pm25,
            COUNT(pm10) AS pm10_hours,
            ROUND(AVG(pm10), 2) AS avg_pm10,
            ROUND(MAX(pm10), 2) AS max_pm10
        FROM air_quality
        GROUP BY country, city, location_id, location_name
        ORDER BY avg_pm25 DESC
        """
    )

    # 2. Analisis Pola Diurnal & Temporal (per Jam & Bulan)
    q_temporal = spark.sql(
        """
        SELECT
            MONTH(timestamp) AS month_utc,
            HOUR(timestamp) AS hour_utc,
            COUNT(*) AS sample_count,
            ROUND(AVG(pm25), 2) AS avg_pm25,
            ROUND(AVG(pm10), 2) AS avg_pm10,
            ROUND(AVG(no2), 2) AS avg_no2,
            ROUND(AVG(o3), 4) AS avg_o3
        FROM air_quality
        GROUP BY MONTH(timestamp), HOUR(timestamp)
        ORDER BY month_utc, hour_utc
        """
    )

    # 3. Distribusi Kejadian Ekstrem (Tidak Sehat) per Lokasi
    q_extreme = spark.sql(
        """
        SELECT
            country,
            location_id,
            location_name,
            COUNT(*) AS total_hours,
            SUM(CAST(is_unhealthy_t AS INT)) AS unhealthy_hours,
            ROUND(100.0 * SUM(is_unhealthy_t) / COUNT(*), 2) AS unhealthy_pct
        FROM air_quality
        GROUP BY country, location_id, location_name
        ORDER BY unhealthy_pct DESC
        """
    )

    print("\n=== EDA 1: Agregasi Spasial (Top 10) ===")
    q_spatial.show(10, truncate=False)

    print("\n=== EDA 2: Pola Diurnal & Temporal (Sample 12 Baris) ===")
    q_temporal.show(12, truncate=False)

    print("\n=== EDA 3: Distribusi Kejadian Ekstrem (Top 10) ===")
    q_extreme.show(10, truncate=False)

    q_spatial.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{eda_dir}/spatial")
    q_temporal.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{eda_dir}/temporal")
    q_extreme.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{eda_dir}/extreme")

    # Cadangan lokal agar notebook/dashboard/grafik tetap reproducible tanpa HDFS.
    os.makedirs(local_eda_dir, exist_ok=True)
    q_spatial.toPandas().to_csv(
        os.path.join(local_eda_dir, "eda_spatial.csv"), index=False
    )
    q_temporal.toPandas().to_csv(
        os.path.join(local_eda_dir, "eda_temporal.csv"), index=False
    )
    q_extreme.toPandas().to_csv(
        os.path.join(local_eda_dir, "eda_extreme.csv"), index=False
    )
    print(f"EDA lokal tersimpan di: {local_eda_dir}")


def build_data_quality_report(df_raw: DataFrame, df_clean: DataFrame, df_labeled: DataFrame) -> list[dict]:
    """Hitung statistik kualitas data yang dipakai di dokumentasi & artikel."""
    raw_rows = df_raw.count()
    raw_stations = df_raw.select("location_id").distinct().count()
    clean_rows = df_clean.count()
    clean_stations = df_clean.select("location_id").distinct().count()
    labeled_rows = df_labeled.count()

    label_counts = {int(row["label"]): row["count"] for row in df_labeled.groupBy("label").count().collect()}
    moderate_counts = {
        int(row["label_moderate"]): row["count"]
        for row in df_labeled.groupBy("label_moderate").count().collect()
    }
    epa_counts = {
        int(row["label_moderate_epa"]): row["count"]
        for row in df_labeled.groupBy("label_moderate_epa").count().collect()
    }
    threshold15_counts = {
        int(row["label_threshold_15_5"]): row["count"]
        for row in df_labeled.groupBy("label_threshold_15_5").count().collect()
    }
    threshold55_counts = {
        int(row["label_threshold_55_5"]): row["count"]
        for row in df_labeled.groupBy("label_threshold_55_5").count().collect()
    }
    who_counts = {
        int(row["label_who"]): row["count"]
        for row in df_labeled.groupBy("label_who").count().collect()
    }
    ispu_category_counts = {
        row["ispu_category_t"]: row["count"]
        for row in df_labeled.groupBy("ispu_category_t").count().collect()
        if row["ispu_category_t"]
    }

    # Jumlah baris mentah per parameter: dipakai Gambar 1 & notebook bila openaq_raw.csv
    # (di-gitignore) tidak tersedia di clone.
    raw_param_counts = {
        row["parameter"]: row["count"]
        for row in df_raw.groupBy(F.lower(F.trim(F.col("parameter"))).alias("parameter")).count().collect()
        if row["parameter"]
    }

    # Validasi kontinuitas jam: berapa persen transisi tepat 1 jam?
    window_spec = Window.partitionBy("location_id").orderBy("timestamp")
    gaps = (
        df_clean.withColumn(
            "_gap_hours",
            (F.unix_timestamp("timestamp") - F.unix_timestamp(F.lag("timestamp").over(window_spec)))
            / F.lit(3600.0),
        )
        .filter(F.col("_gap_hours").isNotNull())
    )
    transitions = gaps.count()
    exact_one_hour = gaps.filter(F.col("_gap_hours") == 1.0).count()
    greater_than_one_hour = gaps.filter(F.col("_gap_hours") > 1.0).count()

    # Cakupan dihitung pada dataset final (setelah filter label) agar konsisten
    # dengan audit fitur di mllib_pipeline.py.
    coverage_row = df_labeled.agg(
        *[F.avg(f"{p}_observed").alias(p) for p in TARGET_PARAMETERS]
    ).collect()[0]

    def pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 2) if den else 0.0

    report = [
        {"metric": "raw_rows", "value": raw_rows},
        {"metric": "raw_stations", "value": raw_stations},
        {"metric": "clean_rows_before_label", "value": clean_rows},
        {"metric": "clean_stations", "value": clean_stations},
        {"metric": "labeled_rows", "value": labeled_rows},
        {"metric": "label_0_baik", "value": label_counts.get(0, 0)},
        {"metric": "label_1_tidak_sehat", "value": label_counts.get(1, 0)},
        {"metric": "label_0_pct", "value": pct(label_counts.get(0, 0), labeled_rows)},
        {"metric": "label_1_pct", "value": pct(label_counts.get(1, 0), labeled_rows)},
        {"metric": "label_moderate_0", "value": moderate_counts.get(0, 0)},
        {"metric": "label_moderate_1", "value": moderate_counts.get(1, 0)},
        {"metric": "label_moderate_1_pct", "value": pct(moderate_counts.get(1, 0), labeled_rows)},
        {"metric": "label_us_epa_0", "value": epa_counts.get(0, 0)},
        {"metric": "label_us_epa_1", "value": epa_counts.get(1, 0)},
        {"metric": "label_us_epa_1_pct", "value": pct(epa_counts.get(1, 0), labeled_rows)},
        {"metric": "label_pm25_15_5_1", "value": threshold15_counts.get(1, 0)},
        {"metric": "label_pm25_55_5_1", "value": threshold55_counts.get(1, 0)},
        {"metric": "label_who_0", "value": who_counts.get(0, 0)},
        {"metric": "label_who_1", "value": who_counts.get(1, 0)},
        {"metric": "label_who_1_pct", "value": pct(who_counts.get(1, 0), labeled_rows)},
        {"metric": "ispu_baik", "value": ispu_category_counts.get("Baik", 0)},
        {"metric": "ispu_sedang", "value": ispu_category_counts.get("Sedang", 0)},
        {"metric": "ispu_tidak_sehat", "value": ispu_category_counts.get("Tidak Sehat", 0)},
        {"metric": "ispu_sangat_tidak_sehat", "value": ispu_category_counts.get("Sangat Tidak Sehat", 0)},
        {"metric": "ispu_berbahaya", "value": ispu_category_counts.get("Berbahaya", 0)},
        {"metric": "ispu_tidak_sehat_threshold", "value": ISPU_TIDAK_SEHAT_MIN},
        {"metric": "ispu_sedang_threshold", "value": ISPU_SEDANG_MIN},
        {"metric": "who_pm25_threshold", "value": WHO_PM25_24H},
        {"metric": "impute_train_only", "value": 1.0},
        {"metric": "label_window_hours", "value": 24.0},
        {"metric": "label_window_min_observations", "value": 18.0},
        {"metric": "label_definition_ispu_min", "value": ISPU_TIDAK_SEHAT_MIN},
        {"metric": "hour_transitions", "value": transitions},
        {"metric": "gap_exact_1h", "value": exact_one_hour},
        {"metric": "gap_exact_1h_pct", "value": pct(exact_one_hour, transitions)},
        {"metric": "gap_gt_1h", "value": greater_than_one_hour},
        {"metric": "gap_gt_1h_pct", "value": pct(greater_than_one_hour, transitions)},
    ]
    for param, count in sorted(raw_param_counts.items()):
        report.append({"metric": f"raw_param_{param}", "value": count})
    for param in TARGET_PARAMETERS:
        report.append(
            {
                "metric": f"observed_{param}_pct",
                "value": round(100.0 * float(coverage_row[param] or 0.0), 2),
            }
        )

    # Samakan tipe seluruh nilai agar Spark tidak gagal merge LongType/DoubleType.
    for row in report:
        row["value"] = float(row["value"])
    return report


def main():
    args = parse_args()
    input_path = args.input or (LOCAL_RAW_CSV if args.local else HDFS_RAW_CSV)
    output_path = args.output or (
        os.path.join(LOCAL_PROCESSED_DIR, "air_quality_clean.parquet")
        if args.local
        else HDFS_CLEAN_PARQUET
    )
    eda_dir = args.eda_dir or (
        os.path.join(LOCAL_PROCESSED_DIR, "eda") if args.local else HDFS_EDA_DIR
    )
    base_path = os.path.join(LOCAL_PROCESSED_DIR, "air_quality_base.parquet") if args.local else HDFS_BASE_PARQUET
    local_eda_dir = os.path.join(LOCAL_PROCESSED_DIR, "eda")

    spark = create_spark_session("Kelompok8-AirQuality-Preprocessing-EDA", local_mode=args.local)
    try:
        print(f"Membaca dataset mentah dari: {input_path}")
        df_raw = spark.read.option("header", True).csv(input_path).cache()
        print("Skema dataset mentah:")
        df_raw.printSchema()
        print(f"Jumlah baris mentah (long format): {df_raw.count()}")

        df_wide = add_observed_flags(load_and_pivot(df_raw)).cache()
        df_clean = clean_and_impute(df_wide).cache()

        # Basis fitur pada seluruh baris bersih (label boleh null). Dipakai untuk
        # uji multi-horizon agar t+3/t+6/t+24 tidak bias oleh filter label t+1.
        df_base = add_base_features(df_clean).cache()
        df_labeled = df_base.filter(
            F.col("pm25_lag1").isNotNull()
            & F.col("status_at_t").isNotNull()
            & F.col("label").isNotNull()
            & F.col("is_unhealthy_t").isNotNull()
            & F.col("is_moderate_epa_t").isNotNull()
            & F.col("is_threshold_15_5_t").isNotNull()
            & F.col("is_threshold_55_5_t").isNotNull()
        ).cache()

        total_clean = df_labeled.count()
        print(f"Jumlah baris bersih setelah pivot, cleaning, & labeling t+1: {total_clean}")
        print("Distribusi label utama (ISPU >= 101 = Tidak Sehat):")
        df_labeled.groupBy("label").count().show()
        print("Distribusi kategori ISPU pada waktu t:")
        df_labeled.groupBy("ispu_category_t").count().orderBy("count", ascending=False).show()
        print("Distribusi label pembanding (Moderate EPA / WHO):")
        df_labeled.groupBy("label_moderate", "label_who").count().show()

        run_eda_queries(spark, df_labeled, eda_dir, local_eda_dir)

        print(f"Menyimpan dataset bersih ke: {output_path}")
        df_labeled.write.mode("overwrite").parquet(output_path)

        print(f"Menyimpan basis fitur multi-horizon ke: {base_path}")
        df_base.write.mode("overwrite").parquet(base_path)

        # Ekspor CSV lokal (dashboard, notebook, dan generator grafik).
        os.makedirs(LOCAL_PROCESSED_DIR, exist_ok=True)
        df_labeled.orderBy("location_id", "timestamp").toPandas().to_csv(
            LOCAL_CLEAN_CSV, index=False
        )
        print(f"Dataset bersih lokal tersimpan di: {LOCAL_CLEAN_CSV}")

        # Basis fitur juga diekspor lokal. Tanpa ini evaluasi lokal (--input-csv) tidak
        # menemukan basis multi-horizon dan label t+3/t+6/t+24 terbentuk dari subset t+1.
        df_base.orderBy("location_id", "timestamp").toPandas().to_csv(
            LOCAL_BASE_CSV, index=False
        )
        print(f"Basis fitur multi-horizon lokal tersimpan di: {LOCAL_BASE_CSV}")

        # Laporan kualitas data untuk dokumentasi dan artikel.
        report_rows = build_data_quality_report(df_raw, df_clean, df_labeled)
        report_df = spark.createDataFrame(report_rows)
        report_local_path = os.path.join(LOCAL_PROCESSED_DIR, "data_quality_report.csv")
        report_df.orderBy("metric").toPandas().to_csv(report_local_path, index=False)
        print(f"Laporan kualitas data lokal tersimpan di: {report_local_path}")
        print(report_df.orderBy("metric").toPandas().to_string(index=False))

        if not args.local:
            report_df.coalesce(1).write.mode("overwrite").option("header", True).csv(
                f"{HDFS_QUALITY_DIR}/data_quality_report"
            )
            print(f"Laporan kualitas data HDFS tersimpan di: {HDFS_QUALITY_DIR}/data_quality_report")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
