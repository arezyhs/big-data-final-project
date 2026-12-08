"""[03] Forecast measured PM2.5 one hour ahead and compare with persistence."""

from __future__ import annotations

import argparse
import os

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.sql import Window, functions as F

from src.config import LOCAL_CLEAN_CSV, LOCAL_PROCESSED_DIR, HDFS_CLEAN_PARQUET
from src.spark.utils import create_spark_session

FEATURES = [
    "pm25", "pm25_lag1", "pm25_diff1", "pm25_lag24", "pm25_roll3_mean",
    "pm25_roll6_mean", "pm25_roll24_std", "pm25_roll24_min", "pm25_roll24_max",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
]


def build_pairs(df):
    """Align t features to the next exact hourly, actually observed PM2.5 value."""
    w = Window.partitionBy("location_id").orderBy("timestamp")
    return (
        df.withColumn("target", F.lead("pm25", 1).over(w))
        .withColumn("target_time", F.lead("timestamp", 1).over(w))
        .withColumn("target_observed", F.lead("pm25_observed", 1).over(w))
        .filter(
            F.col("target").isNotNull()
            & (F.col("target_observed") == 1)
            & (F.unix_timestamp("target_time") - F.unix_timestamp("timestamp") == 3600)
            & F.col("pm25").isNotNull()
        )
        .withColumnRenamed("timestamp", "origin_time")
        .withColumn("persistence", F.col("pm25"))
        .withColumn("pm25_lag1", F.coalesce(F.col("pm25_lag1"), F.col("pm25")))
        .withColumn("pm25_diff1", F.coalesce(F.col("pm25_diff1"), F.lit(0.0)))
        .withColumn("pm25_lag24", F.coalesce(F.col("pm25_lag24"), F.col("pm25")))
        .withColumn("pm25_roll3_mean", F.coalesce(F.col("pm25_roll3_mean"), F.col("pm25")))
        .withColumn("pm25_roll6_mean", F.coalesce(F.col("pm25_roll6_mean"), F.col("pm25")))
        .withColumn("pm25_roll24_std", F.coalesce(F.col("pm25_roll24_std"), F.lit(0.0)))
        .withColumn("pm25_roll24_min", F.coalesce(F.col("pm25_roll24_min"), F.col("pm25")))
        .withColumn("pm25_roll24_max", F.coalesce(F.col("pm25_roll24_max"), F.col("pm25")))
        .filter(F.greatest(*[F.col(c).isNull().cast("int") for c in FEATURES]) == 0)
        .select("location_id", "origin_time", "target", "persistence", *FEATURES)
    )


def score(predictions, prediction_col):
    out = {}
    for metric in ("mae", "rmse"):
        out[metric] = float(RegressionEvaluator(
            labelCol="target", predictionCol=prediction_col, metricName=metric
        ).evaluate(predictions))
    return out


def evaluate_split(train, test, split_name):
    rows = []
    baseline = score(test.withColumn("prediction", F.col("persistence")), "prediction")
    rows.append({"split": split_name, "model": "Persistence", **baseline, "skill_mae": 0.0, "skill_rmse": 0.0})
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features", handleInvalid="skip")
    models = [
        ("LinearRegression", LinearRegression(featuresCol="features", labelCol="target", maxIter=50, regParam=0.1)),
        ("RandomForestRegressor", RandomForestRegressor(featuresCol="features", labelCol="target", numTrees=80, maxDepth=8, seed=42, subsamplingRate=0.8)),
    ]
    for name, estimator in models:
        pipeline = Pipeline(stages=[assembler, estimator])
        fitted = pipeline.fit(train)
        predictions = fitted.transform(test).cache()
        metrics = score(predictions, "prediction")
        rows.append({
            "split": split_name, "model": name, **metrics,
            "skill_mae": 1 - metrics["mae"] / baseline["mae"] if baseline["mae"] else None,
            "skill_rmse": 1 - metrics["rmse"] / baseline["rmse"] if baseline["rmse"] else None,
        })
        predictions.unpersist()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Read local processed CSV rather than HDFS Parquet.")
    parser.add_argument("--input", help="Override input file/path.")
    parser.add_argument("--results-dir", default=LOCAL_PROCESSED_DIR)
    args = parser.parse_args()
    spark = create_spark_session("PM25-Regression-Evaluation", local_mode=args.local)
    try:
        path = args.input or (LOCAL_CLEAN_CSV if args.local else HDFS_CLEAN_PARQUET)
        if args.local or path.lower().endswith(".csv"):
            source = spark.read.option("header", True).option("inferSchema", True).csv(path)
        else:
            source = spark.read.parquet(path)
        source = source.withColumn("timestamp", F.to_timestamp("timestamp"))
        needed = [c for c in set(FEATURES + ["location_id", "timestamp", "pm25_observed"]) if c in source.columns]
        source = source.select(*needed)
        available = [c for c in FEATURES if c in source.columns]
        missing = sorted(set(FEATURES) - set(available))
        if missing:
            raise ValueError(f"Kolom fitur tidak tersedia: {missing}")
        pairs = build_pairs(source).withColumn("_origin_epoch", F.unix_timestamp("origin_time")).cache()
        cutoff_values = pairs.approxQuantile("_origin_epoch", [0.8], 0.001)
        if not cutoff_values:
            raise ValueError("Tidak ditemukan pasangan PM2.5 terukur berjarak tepat satu jam.")
        cutoff = cutoff_values[0]
        # Temporal holdout: no observations after cutoff are used for fitting.
        temporal_train = pairs.filter(F.col("_origin_epoch") <= F.lit(cutoff))
        temporal_test = pairs.filter(F.col("_origin_epoch") > F.lit(cutoff))
        rows = evaluate_split(temporal_train, temporal_test, "temporal_80_20")

        # Spatial holdout uses a deterministic station hash; assess future rows at unseen sites.
        station_ids = [r[0] for r in pairs.select("location_id").distinct().orderBy("location_id").collect()]
        heldout = set(station_ids[::5])
        if not heldout or len(heldout) == len(station_ids):
            raise ValueError("Jumlah stasiun tidak memadai untuk split stasiun tertahan.")
        hold_expr = F.col("location_id").isin(list(heldout))
        spatial_train = pairs.filter(~hold_expr & (F.col("_origin_epoch") <= F.lit(cutoff)))
        spatial_test = pairs.filter(hold_expr & (F.col("_origin_epoch") > F.lit(cutoff)))
        rows.extend(evaluate_split(spatial_train, spatial_test, "heldout_stations_future"))
        os.makedirs(args.results_dir, exist_ok=True)
        output = os.path.join(args.results_dir, "pm25_regression_metrics.csv")
        pd.DataFrame(rows).to_csv(output, index=False)
        print(f"Valid pasangan jam-ke-jam: {pairs.count():,}; cutoff UTC epoch: {cutoff}")
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"Hasil tersimpan: {output}")
        pairs.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
