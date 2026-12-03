"""Rekayasa fitur dan konstruksi label dengan validasi jarak waktu eksak.

Modul ini memusatkan logika yang sebelumnya tersebar di ``preprocessing_eda.py``
dan ``mllib_pipeline.py`` agar label t+h selalu dibentuk dari observasi yang
benar-benar berjarak tepat h jam, bukan sekadar baris sebelumnya/berikutnya.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.config import TARGET_PARAMETERS, THRESHOLD_PM10, THRESHOLD_PM25

SECONDS_PER_HOUR = 3600


def add_observed_flags(df: DataFrame) -> DataFrame:
    """Tandai apakah suatu polutan benar-benar terukur sebelum imputasi."""
    for param in TARGET_PARAMETERS:
        if param in df.columns:
            df = df.withColumn(
                f"{param}_observed",
                F.col(param).isNotNull().cast("double"),
            )
    return df


def add_time_features(df: DataFrame) -> DataFrame:
    """Tambahkan fitur temporal dan status baku mutu pada waktu t.

    Status ``is_unhealthy_t`` hanya memakai nilai polutan yang benar-benar
    terukur (flag ``*_observed``). Nilai hasil imputasi tidak boleh menentukan
    label karena dapat menimbulkan bias ke arah kelas "Baik".

    - 1.0 (Tidak Sehat): PM2.5 atau PM10 terukur dan melewati ambang batas.
    - 0.0 (Baik): PM2.5 terukur dan di bawah ambang (PM10 tidak melewati ambang
      atau tidak terukur, karena PM10 hanya tersedia di sebagian kecil stasiun).
    - null: PM2.5 tidak terukur dan tidak ada polutan terukur yang melewati
      ambang, sehingga status jam tersebut tidak diketahui. Baris dengan label
      null dibuang oleh ``add_t_plus_1_label`` / ``run_multi_horizon``.
    """
    df = df.withColumn("hour_utc", F.hour("timestamp").cast("double"))
    df = df.withColumn("month_utc", F.month("timestamp").cast("double"))

    pm25_observed = F.col("pm25_observed") if "pm25_observed" in df.columns else F.lit(1.0)
    pm10_observed = F.col("pm10_observed") if "pm10_observed" in df.columns else F.lit(1.0)

    is_unhealthy = (
        F.when(
            (pm25_observed == 1.0) & (F.col("pm25") > THRESHOLD_PM25),
            1.0,
        )
        .when(
            (pm10_observed == 1.0) & (F.col("pm10") > THRESHOLD_PM10),
            1.0,
        )
        .when(pm25_observed == 1.0, 0.0)
        .otherwise(F.lit(None).cast("double"))
    )
    return df.withColumn("is_unhealthy_t", is_unhealthy)


def add_lag1_features(df: DataFrame) -> DataFrame:
    """Buat ``pm25_lag1`` dan ``pm25_diff1`` hanya jika t-1 tepat 1 jam."""
    window_spec = Window.partitionBy("location_id").orderBy("timestamp")
    prev_ts = F.lag("timestamp", 1).over(window_spec)
    prev_pm25 = F.lag("pm25", 1).over(window_spec)
    exact_previous_hour = F.unix_timestamp(prev_ts) == (
        F.unix_timestamp("timestamp") - F.lit(SECONDS_PER_HOUR)
    )

    df = df.withColumn(
        "pm25_lag1",
        F.when(exact_previous_hour, prev_pm25).otherwise(F.lit(None).cast("double")),
    )
    return df.withColumn("pm25_diff1", F.col("pm25") - F.col("pm25_lag1"))


def add_horizon_label(df: DataFrame, hours: int = 1) -> DataFrame:
    """Bentuk label dari status t+h, hanya jika t+h tepat ``hours`` jam.

    Pencocokan memakai window berbasis rentang timestamp (``rangeBetween``),
    bukan offset baris, sehingga pasangan tepat *h* jam tetap ditemukan meski
    ada jam yang hilang di antaranya. Baris tanpa pasangan eksak bernilai
    ``null`` dan harus difilter oleh pemanggil.
    """
    if hours < 1:
        raise ValueError("hours harus >= 1")

    window_spec = (
        Window.partitionBy("location_id")
        .orderBy(F.unix_timestamp("timestamp"))
        .rangeBetween(hours * SECONDS_PER_HOUR, hours * SECONDS_PER_HOUR)
    )

    return df.withColumn(
        "label",
        F.first("is_unhealthy_t", ignorenulls=False).over(window_spec),
    )


def add_base_features(df: DataFrame) -> DataFrame:
    """Bangun fitur lengkap pada seluruh data bersih, tanpa memfilter label.

    Dataset basis ini dipakai untuk uji multi-horizon: label ``t+3``, ``t+6``,
    dan ``t+24`` harus dihitung dari semua observasi bersih, bukan dari subset
    yang sudah difilter oleh ketersediaan label ``t+1``.
    """
    df = add_time_features(df)
    df = add_lag1_features(df)
    return add_horizon_label(df, hours=1)


def add_t_plus_1_label(df: DataFrame) -> DataFrame:
    """Pipeline lengkap: fitur basis lalu filter label t+1 & lag t-1 eksak.

    Status jam t (``is_unhealthy_t``) juga wajib diketahui, karena dipakai untuk
    EDA kejadian ekstrem dan sebagai baseline persistence pada evaluasi.
    """
    return add_base_features(df).filter(
        F.col("pm25_lag1").isNotNull()
        & F.col("label").isNotNull()
        & F.col("is_unhealthy_t").isNotNull()
    )
