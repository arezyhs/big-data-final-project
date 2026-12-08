"""Rekayasa fitur dan konstruksi label dengan validasi jarak waktu eksak.

Label utama memakai kategori ISPU: kelas 1 = "Tidak Sehat" (ISPU >= 101).
Label pembanding (Moderate EPA dan WHO) disimpan terpisah untuk analisis
sensitivitas, bukan untuk melatih model utama.
"""

from __future__ import annotations

import math

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.air_quality_index import PM10_BREAKPOINTS, PM25_BREAKPOINTS
from src.config import (
    ISPU_SEDANG_MIN,
    ISPU_TIDAK_SEHAT_MIN,
    SENSITIVITY_PM25_15_5,
    SENSITIVITY_PM25_55_5,
    TARGET_PARAMETERS,
    THRESHOLD_PM10,
    THRESHOLD_PM25,
    WHO_PM25_24H,
)

SECONDS_PER_HOUR = 3600
TWO_PI = 2.0 * math.pi


def _ispu_expr(value_col, breakpoints):
    """Ekspresi Spark untuk sub-indeks ISPU (interpolasi linear per segmen)."""
    expr = F.lit(500.0)
    for c_lo, c_hi, i_lo, i_hi in reversed(breakpoints):
        formula = F.lit(i_lo) + (
            F.lit(i_hi - i_lo) * (value_col - F.lit(c_lo)) / F.lit(c_hi - c_lo)
        )
        expr = F.when(value_col <= F.lit(c_hi), formula).otherwise(expr)
    # Nilai negatif dianggap 0; nilai null tetap null.
    expr = F.when(value_col < 0, F.lit(0.0)).otherwise(expr)
    expr = F.when(value_col <= F.lit(breakpoints[0][0]), F.lit(breakpoints[0][2])).otherwise(expr)
    return F.when(value_col.isNull(), F.lit(None).cast("double")).otherwise(expr)


def _ispu_category_expr(index_col):
    return (
        F.when(index_col <= 50.0, "Baik")
        .when(index_col <= 100.0, "Sedang")
        .when(index_col <= 200.0, "Tidak Sehat")
        .when(index_col <= 300.0, "Sangat Tidak Sehat")
        .when(index_col > 300.0, "Berbahaya")
        .otherwise(F.lit(None).cast("string"))
    )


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
    """Tambahkan fitur temporal, fitur siklik, dan label ISPU pada waktu t.

    Label hanya memakai nilai yang benar-benar terukur (flag ``*_observed``).
    Nilai hasil imputasi tidak boleh menentukan label.

    - ``is_unhealthy_t``: 1 jika ISPU >= 101 (Tidak Sehat), 0 jika terukur dan
      di bawah ambang, null jika tidak ada polutan terukur.
    - ``is_moderate_plus_t``: 1 jika ISPU >= 51 (Sedang atau lebih buruk).
    - ``is_who_exceed_t``: 1 jika PM2.5 terukur > 15 ug/m3 (pedoman WHO 24 jam).
    - ``status_t``: status ISPU saat ini untuk persistence baseline; bukan fitur ML.
    """
    df = df.withColumn("hour_utc", F.hour("timestamp").cast("double"))
    df = df.withColumn("month_utc", F.month("timestamp").cast("double"))
    df = df.withColumn(
        "hour_sin", F.sin(F.col("hour_utc") * F.lit(TWO_PI / 24.0))
    ).withColumn(
        "hour_cos", F.cos(F.col("hour_utc") * F.lit(TWO_PI / 24.0))
    )
    df = df.withColumn(
        "month_sin", F.sin((F.col("month_utc") - 1.0) * F.lit(TWO_PI / 12.0))
    ).withColumn(
        "month_cos", F.cos((F.col("month_utc") - 1.0) * F.lit(TWO_PI / 12.0))
    )

    pm25_observed = (
        F.col("pm25_observed") if "pm25_observed" in df.columns else F.lit(1.0)
    )
    pm10_observed = (
        F.col("pm10_observed") if "pm10_observed" in df.columns else F.lit(1.0)
    )

    pm25_ispu = F.when(
        (F.col("pm25_roll24_count") >= 18) & F.col("pm25_roll24_mean").isNotNull(),
        _ispu_expr(F.col("pm25_roll24_mean"), PM25_BREAKPOINTS),
    )
    pm10_ispu = F.when(
        (F.col("pm10_roll24_count") >= 18) & F.col("pm10_roll24_mean").isNotNull(),
        _ispu_expr(F.col("pm10_roll24_mean"), PM10_BREAKPOINTS),
    )

    ispu = (
        F.when(pm25_ispu.isNull(), pm10_ispu)
        .when(pm10_ispu.isNull(), pm25_ispu)
        .when(pm25_ispu >= pm10_ispu, pm25_ispu)
        .otherwise(pm10_ispu)
    )

    df = (
        df.withColumn("ispu_pm25_t", pm25_ispu)
        .withColumn("ispu_pm10_t", pm10_ispu)
        .withColumn("ispu_t", ispu)
        .withColumn("ispu_category_t", _ispu_category_expr(F.col("ispu_t")))
    )

    is_unhealthy = (
        F.when(F.col("ispu_t") >= ISPU_TIDAK_SEHAT_MIN, 1.0)
        .when(F.col("ispu_t").isNotNull(), 0.0)
        .otherwise(F.lit(None).cast("double"))
    )
    is_moderate_plus = (
        F.when(F.col("ispu_t") >= ISPU_SEDANG_MIN, 1.0)
        .when(F.col("ispu_t").isNotNull(), 0.0)
        .otherwise(F.lit(None).cast("double"))
    )
    is_who_exceed = (
        F.when(
            (F.col("pm25_roll24_count") >= 18) & (F.col("pm25_roll24_mean") > WHO_PM25_24H), 1.0
        )
        .when(F.col("pm25_roll24_count") >= 18, 0.0)
        .otherwise(F.lit(None).cast("double"))
    )

    # Sensitivitas PM2.5 US EPA Moderate saja; tidak mencampur breakpoint PM10.
    is_moderate_epa = (
        F.when(
            (F.col("pm25_roll24_count") >= 18) & (F.col("pm25_roll24_mean") > THRESHOLD_PM25), 1.0
        )
        .when(F.col("pm25_roll24_count") >= 18, 0.0)
        .otherwise(F.lit(None).cast("double"))
    )
    is_threshold_15_5 = (
        F.when((F.col("pm25_roll24_count") >= 18) & (F.col("pm25_roll24_mean") > SENSITIVITY_PM25_15_5), 1.0)
        .when(F.col("pm25_roll24_count") >= 18, 0.0)
        .otherwise(F.lit(None).cast("double"))
    )
    is_threshold_55_5 = (
        F.when((F.col("pm25_roll24_count") >= 18) & (F.col("pm25_roll24_mean") >= SENSITIVITY_PM25_55_5), 1.0)
        .when(F.col("pm25_roll24_count") >= 18, 0.0)
        .otherwise(F.lit(None).cast("double"))
    )

    return (
        df.withColumn("is_unhealthy_t", is_unhealthy)
        .withColumn("is_moderate_plus_t", is_moderate_plus)
        .withColumn("is_who_exceed_t", is_who_exceed)
        .withColumn("is_moderate_epa_t", is_moderate_epa)
        .withColumn("is_threshold_15_5_t", is_threshold_15_5)
        .withColumn("is_threshold_55_5_t", is_threshold_55_5)
        .withColumn("status_t", is_unhealthy)
        .withColumn("status_at_t", is_unhealthy)
    )


def add_lag1_features(df: DataFrame) -> DataFrame:
    """Buat fitur lag, selisih, dan rolling PM2.5 dengan validasi jarak eksak.

    - ``pm25_lag1``/``pm25_diff1`` hanya jika t-1 tepat 1 jam.
    - ``pm25_lag24`` hanya jika t-24 tepat 24 jam; jika tidak ada, diisi nilai
      PM2.5 saat ini agar baris tidak terbuang oleh VectorAssembler.
    - Rolling 3/6/24 jam memakai window berbasis timestamp (bukan offset baris),
      sehingga gap tidak mencampur hari yang berbeda.
    """
    epoch_col = F.unix_timestamp("timestamp")
    window_spec = Window.partitionBy("location_id").orderBy(epoch_col)
    prev_ts = F.lag("timestamp", 1).over(window_spec)
    prev_pm25 = F.lag("pm25", 1).over(window_spec)
    exact_previous_hour = F.unix_timestamp(prev_ts) == (
        epoch_col - F.lit(SECONDS_PER_HOUR)
    )

    df = df.withColumn(
        "pm25_lag1",
        F.when(exact_previous_hour, prev_pm25).otherwise(
            F.lit(None).cast("double")
        ),
    )
    df = df.withColumn("pm25_diff1", F.col("pm25") - F.col("pm25_lag1"))
    observed_pm25 = (
        F.when(F.col("pm25_observed") == 1.0, F.col("pm25"))
        if "pm25_observed" in df.columns
        else F.col("pm25")
    )
    df = df.withColumn("pm25_at_t", observed_pm25)

    df = df.withColumn("_ts_epoch", epoch_col)
    range_window = Window.partitionBy("location_id").orderBy("_ts_epoch")

    # Hindari window berbasis rentang jika ada timestamp duplikat: reduce ke
    # satu baris per key/jam (pivot seharusnya sudah menjaminnya).

    df = df.withColumn(
        "pm25_lag24",
        F.first("pm25", ignorenulls=True).over(
            range_window.rangeBetween(-24 * SECONDS_PER_HOUR, -24 * SECONDS_PER_HOUR)
        ),
    )
    for hours in (3, 6, 24):
        lookback = (hours - 1) * SECONDS_PER_HOUR
        w = range_window.rangeBetween(-lookback, 0)
        df = df.withColumn(f"pm25_roll{hours}_mean", F.avg("pm25_at_t").over(w))

    w24 = range_window.rangeBetween(-23 * SECONDS_PER_HOUR, 0)
    prior24 = range_window.rangeBetween(-24 * SECONDS_PER_HOUR, -1)
    df = (
        df.withColumn("pm25_prior24_mean", F.avg("pm25_at_t").over(prior24))
        .withColumn("pm25_prior24_count", F.count("pm25_at_t").over(prior24))
        .withColumn(
            "pm10_prior24_mean",
            F.avg(F.when(F.col("pm10_observed") == 1.0, F.col("pm10"))).over(prior24),
        )
        .withColumn(
            "pm10_prior24_count",
            F.count(F.when(F.col("pm10_observed") == 1.0, F.col("pm10"))).over(prior24),
        )
        .withColumn("pm25_roll24_count", F.count("pm25_at_t").over(w24))
        .withColumn("pm25_roll24_mean", F.avg("pm25_at_t").over(w24))
        .withColumn(
            "pm10_roll24_mean",
            F.avg(
                F.when(
                    F.col("pm10_observed") == 1.0 if "pm10_observed" in df.columns else F.lit(True),
                    F.col("pm10"),
                )
            ).over(w24),
        )
        .withColumn(
            "pm10_roll24_count",
            F.count(
                F.when(
                    F.col("pm10_observed") == 1.0 if "pm10_observed" in df.columns else F.lit(True),
                    F.col("pm10"),
                )
            ).over(w24),
        )
        .withColumn("pm25_roll24_std", F.stddev("pm25_at_t").over(w24))
        .withColumn("pm25_roll24_min", F.min("pm25_at_t").over(w24))
        .withColumn("pm25_roll24_max", F.max("pm25_at_t").over(w24))
    )

    # Isi nilai yang tidak tersedia agar VectorAssembler tidak membuang baris.
    df = (
        df.withColumn(
            "pm25_lag24", F.coalesce(F.col("pm25_lag24"), F.col("pm25"))
        )
        .withColumn(
            "pm25_roll3_mean", F.coalesce(F.col("pm25_roll3_mean"), F.col("pm25"))
        )
        .withColumn(
            "pm25_roll6_mean", F.coalesce(F.col("pm25_roll6_mean"), F.col("pm25"))
        )
        .withColumn(
            "pm25_roll24_std", F.coalesce(F.col("pm25_roll24_std"), F.lit(0.0))
        )
        .withColumn(
            "pm25_roll24_min", F.coalesce(F.col("pm25_roll24_min"), F.col("pm25"))
        )
        .withColumn(
            "pm25_roll24_max", F.coalesce(F.col("pm25_roll24_max"), F.col("pm25"))
        )
        .drop("_ts_epoch")
    )
    return df


def add_horizon_label(
    df: DataFrame,
    hours: int = 1,
    source_col: str = "is_unhealthy_t",
    output_col: str = "label",
) -> DataFrame:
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
        output_col,
        F.first(source_col, ignorenulls=False).over(window_spec),
    )


def add_base_features(df: DataFrame) -> DataFrame:
    """Bangun fitur lengkap pada seluruh data bersih, tanpa memfilter label.

    Dataset basis ini dipakai untuk uji multi-horizon: label ``t+3``, ``t+6``,
    dan ``t+24`` harus dihitung dari semua observasi bersih, bukan dari subset
    yang sudah difilter oleh ketersediaan label ``t+1``.
    """
    df = add_lag1_features(df)
    df = add_time_features(df)
    df = add_horizon_label(df, hours=1, source_col="is_unhealthy_t", output_col="label")
    df = add_horizon_label(
        df, hours=1, source_col="is_moderate_plus_t", output_col="label_moderate"
    )
    df = add_horizon_label(
        df, hours=1, source_col="is_who_exceed_t", output_col="label_who"
    )
    df = add_horizon_label(
        df, hours=1, source_col="is_moderate_epa_t", output_col="label_moderate_epa"
    )
    df = add_horizon_label(df, hours=1, source_col="is_threshold_15_5_t", output_col="label_threshold_15_5")
    df = add_horizon_label(df, hours=1, source_col="is_threshold_55_5_t", output_col="label_threshold_55_5")
    return df


def add_t_plus_1_label(df: DataFrame) -> DataFrame:
    """Pipeline lengkap: fitur basis lalu filter label t+1 & lag t-1 eksak."""
    return add_base_features(df).filter(
        F.col("pm25_lag1").isNotNull()
        & F.col("status_at_t").isNotNull()
        & F.col("label").isNotNull()
        & F.col("is_unhealthy_t").isNotNull()
        & F.col("label_moderate_epa").isNotNull()
        & F.col("label_threshold_15_5").isNotNull()
        & F.col("label_threshold_55_5").isNotNull()
    )
