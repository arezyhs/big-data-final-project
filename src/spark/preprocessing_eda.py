"""PySpark Preprocessing, Labeling (t+1), dan Exploratory Data Analysis (Spark SQL)."""

import argparse
import os
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from src.config import (
    HDFS_CLEAN_PARQUET,
    HDFS_EDA_DIR,
    HDFS_RAW_CSV,
    LOCAL_PROCESSED_DIR,
    LOCAL_RAW_CSV,
    TARGET_PARAMETERS,
    THRESHOLD_PM10,
    THRESHOLD_PM25,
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


def clean_and_impute(df_wide: DataFrame) -> DataFrame:
    """Bersihkan anomali stasiun, filter stasiun <100 jam, dan imputasi median per stasiun."""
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

    # Hitung median per stasiun serta median global sebagai fallback
    station_medians = df_filtered.groupBy("location_id").agg(
        *[
            F.expr(f"percentile_approx({p}, 0.5)").alias(f"{p}_st_med")
            for p in TARGET_PARAMETERS
        ]
    )
    global_row = df_filtered.agg(
        *[
            F.expr(f"percentile_approx({p}, 0.5)").alias(f"{p}_gl_med")
            for p in TARGET_PARAMETERS
        ]
    ).collect()[0]

    df_joined = df_filtered.join(station_medians, on="location_id", how="left")
    for p in TARGET_PARAMETERS:
        gl_val = global_row[f"{p}_gl_med"]
        gl_lit = float(gl_val) if gl_val is not None else 0.0
        df_joined = df_joined.withColumn(
            p,
            F.coalesce(F.col(p), F.col(f"{p}_st_med"), F.lit(gl_lit)),
        ).drop(f"{p}_st_med")

    return df_joined


def add_t_plus_1_label(df_clean: DataFrame) -> DataFrame:
    """Tambah fitur temporal/lag dan konstruksi label biner (0=Baik, 1=Tidak Sehat) untuk t+1."""
    window_spec = Window.partitionBy("location_id").orderBy("timestamp")

    df_feat = (
        df_clean.withColumn("hour_utc", F.hour("timestamp").cast(DoubleType()))
        .withColumn("month_utc", F.month("timestamp").cast(DoubleType()))
        .withColumn("pm25_lag1", F.lag("pm25", 1).over(window_spec))
        .withColumn("pm25_diff1", F.col("pm25") - F.col("pm25_lag1"))
        .withColumn(
            "is_unhealthy_t",
            F.when(
                (F.col("pm25") > THRESHOLD_PM25) | (F.col("pm10") > THRESHOLD_PM10),
                1.0,
            ).otherwise(0.0),
        )
    )

    df_labeled = (
        df_feat.withColumn("label", F.lead("is_unhealthy_t", 1).over(window_spec))
        .filter(F.col("pm25_lag1").isNotNull() & F.col("label").isNotNull())
    )
    return df_labeled


def run_eda_queries(spark, df_labeled: DataFrame, eda_dir: str) -> None:
    """Jalankan minimal 3 skenario analisis eksploratif menggunakan Spark SQL."""
    df_labeled.createOrReplaceTempView("air_quality")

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
            ROUND(AVG(o3), 2) AS avg_o3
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

    spark = create_spark_session("Kelompok8-AirQuality-Preprocessing-EDA", local_mode=args.local)
    try:
        print(f"Membaca dataset mentah dari: {input_path}")
        df_raw = spark.read.option("header", True).csv(input_path)
        print("Skema dataset mentah:")
        df_raw.printSchema()
        print(f"Jumlah baris mentah (long format): {df_raw.count()}")

        df_wide = load_and_pivot(df_raw)
        df_clean = clean_and_impute(df_wide)
        df_labeled = add_t_plus_1_label(df_clean).cache()

        total_clean = df_labeled.count()
        print(f"Jumlah baris bersih setelah pivot, cleaning, & labeling t+1: {total_clean}")
        df_labeled.groupBy("label").count().show()

        run_eda_queries(spark, df_labeled, eda_dir)

        print(f"Menyimpan dataset bersih ke: {output_path}")
        df_labeled.write.mode("overwrite").parquet(output_path)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
