"""[03] Forecast measured PM2.5 one hour ahead and compare with persistence."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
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


def build_pairs(df, horizon_hours: int = 1):
    """Pair observed PM2.5 at origin t with an exact, observed target at t+h."""
    if horizon_hours < 1:
        raise ValueError("horizon_hours harus >= 1")
    epoch = F.unix_timestamp("timestamp")
    w = Window.partitionBy("location_id").orderBy(epoch).rangeBetween(
        horizon_hours * 3600, horizon_hours * 3600
    )
    return (
        df.withColumn("target", F.first("pm25", ignorenulls=False).over(w))
        .withColumn("target_time", F.first("timestamp", ignorenulls=False).over(w))
        .withColumn("target_observed", F.first("pm25_observed", ignorenulls=False).over(w))
        .filter(
            F.col("target").isNotNull()
            & (F.col("target_observed") == 1)
            & (F.unix_timestamp("target_time") - F.unix_timestamp("timestamp") == horizon_hours * 3600)
            & F.col("pm25").isNotNull()
            & (F.col("pm25_observed") == 1)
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


def evaluate_split(train, test, split_name, horizon_hours):
    rows = []
    baseline = score(test.withColumn("prediction", F.col("persistence")), "prediction")
    rows.append({
        "split": split_name, "horizon_hours": horizon_hours, "model": "Persistence", **baseline,
        "skill_mae": 0.0, "skill_rmse": 0.0,
        "test_rows": int(test.count()),
        "test_stations": int(test.select("location_id").distinct().count()),
        "train_rows": int(train.count()),
    })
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
            "split": split_name, "horizon_hours": horizon_hours, "model": name, **metrics,
            "train_rows": int(train.count()),
            "skill_mae": 1 - metrics["mae"] / baseline["mae"] if baseline["mae"] else None,
            "skill_rmse": 1 - metrics["rmse"] / baseline["rmse"] if baseline["rmse"] else None,
        })
        # Paired, station-level uncertainty interval: resample stations, not hourly
        # rows, so serially correlated observations are not treated as independent.
        station = (
            predictions.withColumn("abs_error_model", F.abs(F.col("target") - F.col("prediction")))
            .withColumn("sq_error_model", F.pow(F.col("target") - F.col("prediction"), 2))
            .withColumn("abs_error_persistence", F.abs(F.col("target") - F.col("persistence")))
            .withColumn("sq_error_persistence", F.pow(F.col("target") - F.col("persistence"), 2))
            .groupBy("location_id")
            .agg(
                F.avg("abs_error_persistence").alias("mae_persistence"),
                F.sqrt(F.avg("sq_error_persistence")).alias("rmse_persistence"),
                F.avg("abs_error_model").alias("mae_model"),
                F.sqrt(F.avg("sq_error_model")).alias("rmse_model"),
                F.count("target").alias("n_test"),
            )
            .toPandas()
        )
        if len(station) >= 2:
            mae_gain = station["mae_persistence"].to_numpy() - station["mae_model"].to_numpy()
            rmse_gain = station["rmse_persistence"].to_numpy() - station["rmse_model"].to_numpy()
            rng = np.random.default_rng(42)
            indices = rng.integers(0, len(station), size=(2000, len(station)))
            mae_boot = mae_gain[indices].mean(axis=1)
            rmse_boot = rmse_gain[indices].mean(axis=1)
            rows[-1].update({
                "test_rows": int(station["n_test"].sum()),
                "test_stations": int(len(station)),
                "station_mean_mae_gain": float(mae_gain.mean()),
                "station_mae_gain_ci95_low": float(np.quantile(mae_boot, 0.025)),
                "station_mae_gain_ci95_high": float(np.quantile(mae_boot, 0.975)),
                "station_mean_rmse_gain": float(rmse_gain.mean()),
                "station_rmse_gain_ci95_low": float(np.quantile(rmse_boot, 0.025)),
                "station_rmse_gain_ci95_high": float(np.quantile(rmse_boot, 0.975)),
            })
        predictions.unpersist()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Read local processed CSV rather than HDFS Parquet.")
    parser.add_argument("--input", help="Override input file/path.")
    parser.add_argument("--results-dir", default=LOCAL_PROCESSED_DIR)
    parser.add_argument(
        "--horizons", nargs="+", type=int, default=[1, 3, 6, 24],
        help="Horizon jam ke depan yang diuji (default: 1 3 6 24).",
    )
    parser.add_argument(
        "--station-seeds", nargs="+", type=int, default=[42, 7, 21],
        help="Seed pembagian lokasi untuk uji lokasi berulang.",
    )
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
        station_ids = [r[0] for r in source.select("location_id").distinct().orderBy("location_id").collect()]
        rows = []
        station_split_metadata = {}
        for horizon in args.horizons:
            pairs = build_pairs(source, horizon_hours=horizon).withColumn(
                "_origin_epoch", F.unix_timestamp("origin_time")
            ).cache()
            cutoff_values = pairs.approxQuantile("_origin_epoch", [0.8], 0.001)
            if not cutoff_values:
                print(f"Lewati horizon {horizon}: tidak ada pasangan pengamatan yang valid.")
                pairs.unpersist()
                continue
            cutoff = cutoff_values[0]
            # Embargo the full forecast horizon at the temporal boundary so no
            # training target can reach into the test period.
            temporal_train = pairs.filter(F.col("_origin_epoch") <= F.lit(cutoff - horizon * 3600))
            temporal_test = pairs.filter(F.col("_origin_epoch") > F.lit(cutoff))
            rows.extend(evaluate_split(temporal_train, temporal_test, "temporal_80_20", horizon))
            temporal_split_key = f"h{horizon}_temporal"
            station_split_metadata[temporal_split_key] = {
                "cutoff_utc_epoch": float(cutoff),
                "train_rows": int(temporal_train.count()),
                "test_rows": int(temporal_test.count()),
                "test_station_ids": [int(r[0]) for r in temporal_test.select("location_id").distinct().collect()],
            }

            for seed in args.station_seeds:
                rng = np.random.default_rng(seed)
                shuffled_ids = rng.permutation(station_ids).tolist()
                heldout_count = max(1, round(0.2 * len(shuffled_ids)))
                heldout = set(shuffled_ids[:heldout_count])
                hold_expr = F.col("location_id").isin(list(heldout))
                spatial_train = pairs.filter(~hold_expr & (F.col("_origin_epoch") <= F.lit(cutoff - horizon * 3600)))
                spatial_test = pairs.filter(hold_expr & (F.col("_origin_epoch") > F.lit(cutoff)))
                split_name = f"unseen_stations_seed_{seed}"
                rows.extend(evaluate_split(spatial_train, spatial_test, split_name, horizon))
                effective_test_ids = [int(r[0]) for r in spatial_test.select("location_id").distinct().collect()]
                station_split_metadata[f"h{horizon}_seed{seed}"] = {
                    "selected_station_ids": sorted(int(x) for x in heldout),
                    "stations_with_valid_test_pairs": sorted(effective_test_ids),
                    "cutoff_utc_epoch": float(cutoff),
                }
            print(f"Horizon {horizon} jam: {pairs.count():,} pasangan valid; cutoff UTC epoch {cutoff}")
            pairs.unpersist()
        if not rows:
            raise ValueError("Tidak ada horizon yang menghasilkan pasangan data valid.")
        os.makedirs(args.results_dir, exist_ok=True)
        output = os.path.join(args.results_dir, "pm25_regression_metrics.csv")
        results = pd.DataFrame(rows)
        results.to_csv(output, index=False)
        model_results = results[results["model"] != "Persistence"]
        seed_results = model_results[model_results["split"].str.startswith("unseen_stations_seed_")]
        aggregate = (
            seed_results.groupby(["horizon_hours", "model"], as_index=False)
            .agg(
                seed_count=("split", "nunique"),
                skill_mae_mean=("skill_mae", "mean"),
                skill_mae_sd=("skill_mae", "std"),
                skill_mae_min=("skill_mae", "min"),
                skill_mae_max=("skill_mae", "max"),
                mae_mean=("mae", "mean"),
                rmse_mean=("rmse", "mean"),
                positive_station_ci_count=("station_mae_gain_ci95_low", lambda s: int((s > 0).sum())),
            )
        )
        aggregate.to_csv(os.path.join(args.results_dir, "pm25_regression_station_seed_summary.csv"), index=False)
        with open(os.path.join(args.results_dir, "pm25_regression_split.json"), "w", encoding="utf-8") as f:
            json.dump({
                "station_split_seeds": args.station_seeds,
                "station_splits": station_split_metadata,
                "cutoff_rule": "80th percentile of valid forecast origins, recomputed per horizon",
                "embargo_rule": "training origins end horizon_hours before the cutoff",
                "horizons_hours": args.horizons,
                "station_split_metadata": station_split_metadata,
            }, f, ensure_ascii=False, indent=2)
        print(results.to_string(index=False))
        print("\nRingkasan antar-seed:")
        print(aggregate.to_string(index=False))
        print(f"Hasil tersimpan: {output}")
        pairs.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
