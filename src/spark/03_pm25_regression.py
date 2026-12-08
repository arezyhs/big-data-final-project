"""Forecast measured PM2.5 at multiple horizons against persistence."""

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
    """Pair observed target at t+h and build an exact same-hour-yesterday baseline."""
    if horizon_hours < 1:
        raise ValueError("horizon_hours harus >= 1")
    epoch = F.unix_timestamp("timestamp")
    w = Window.partitionBy("location_id").orderBy(epoch).rangeBetween(
        horizon_hours * 3600, horizon_hours * 3600
    )
    diurnal_offset = (horizon_hours - 24) * 3600
    diurnal_window = Window.partitionBy("location_id").orderBy(epoch).rangeBetween(
        diurnal_offset, diurnal_offset
    )
    return (
        df.withColumn("target", F.first("pm25", ignorenulls=False).over(w))
        .withColumn("target_time", F.first("timestamp", ignorenulls=False).over(w))
        .withColumn("target_observed", F.first("pm25_observed", ignorenulls=False).over(w))
        .withColumn("diurnal_persistence", F.first("pm25", ignorenulls=False).over(diurnal_window))
        .withColumn("diurnal_observed", F.first("pm25_observed", ignorenulls=False).over(diurnal_window))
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
        .select(
            "location_id", "origin_time", "target", "persistence",
            "diurnal_persistence", "diurnal_observed", *FEATURES
        )
    )


def score(predictions, prediction_col):
    out = {}
    for metric in ("mae", "rmse"):
        out[metric] = float(RegressionEvaluator(
            labelCol="target", predictionCol=prediction_col, metricName=metric
        ).evaluate(predictions))
    return out


def evaluate_split(
    train, test, split_name, horizon_hours,
    station_metric_rows=None, station_day_metric_rows=None,
):
    rows = []
    baseline = score(test.withColumn("prediction", F.col("persistence")), "prediction")
    diurnal_test = test.filter(
        (F.col("diurnal_observed") == 1) & F.col("diurnal_persistence").isNotNull()
    )
    diurnal_rows = int(diurnal_test.count())
    diurnal_metrics = (
        score(diurnal_test.withColumn("prediction", F.col("diurnal_persistence")), "prediction")
        if diurnal_rows else {"mae": None, "rmse": None}
    )
    diurnal_persistence_metrics = score(
        diurnal_test.withColumn("prediction", F.col("persistence")), "prediction"
    ) if diurnal_rows else {"mae": None, "rmse": None}
    diurnal_skill_mae = (
        1 - diurnal_metrics["mae"] / diurnal_persistence_metrics["mae"]
        if diurnal_rows and diurnal_persistence_metrics["mae"] else None
    )
    diurnal_skill_rmse = (
        1 - diurnal_metrics["rmse"] / diurnal_persistence_metrics["rmse"]
        if diurnal_rows and diurnal_persistence_metrics["rmse"] else None
    )
    rows.append({
        "split": split_name, "horizon_hours": horizon_hours, "model": "Persistence", **baseline,
        "skill_mae": 0.0, "skill_rmse": 0.0,
        "diurnal_persistence_mae": diurnal_metrics["mae"],
        "diurnal_persistence_rmse": diurnal_metrics["rmse"],
        "diurnal_persistence_skill_mae": diurnal_skill_mae,
        "diurnal_persistence_skill_rmse": diurnal_skill_rmse,
        "diurnal_test_rows": diurnal_rows,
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
        model_diurnal_predictions = predictions.filter(
            (F.col("diurnal_observed") == 1) & F.col("diurnal_persistence").isNotNull()
        )
        model_diurnal_metrics = (
            score(model_diurnal_predictions, "prediction")
            if model_diurnal_predictions.limit(1).count()
            else {"mae": None, "rmse": None}
        )
        rows.append({
            "split": split_name, "horizon_hours": horizon_hours, "model": name, **metrics,
            "train_rows": int(train.count()),
            "skill_mae": 1 - metrics["mae"] / baseline["mae"] if baseline["mae"] else None,
            "skill_rmse": 1 - metrics["rmse"] / baseline["rmse"] if baseline["rmse"] else None,
            "diurnal_test_rows": diurnal_rows,
            "diurnal_persistence_mae": diurnal_metrics["mae"],
            "diurnal_persistence_rmse": diurnal_metrics["rmse"],
            "model_mae_on_diurnal_subset": model_diurnal_metrics["mae"],
            "model_rmse_on_diurnal_subset": model_diurnal_metrics["rmse"],
            "skill_mae_vs_diurnal": (
                1 - model_diurnal_metrics["mae"] / diurnal_metrics["mae"]
                if diurnal_rows and diurnal_metrics["mae"] else None
            ),
            "skill_rmse_vs_diurnal": (
                1 - model_diurnal_metrics["rmse"] / diurnal_metrics["rmse"]
                if diurnal_rows and diurnal_metrics["rmse"] else None
            ),
        })
        # Paired, station-level uncertainty interval: resample stations, not hourly
        # rows, so serially correlated observations are not treated as independent.
        station = (
            predictions.withColumn("abs_error_model", F.abs(F.col("target") - F.col("prediction")))
            .withColumn("sq_error_model", F.pow(F.col("target") - F.col("prediction"), 2))
            .withColumn("abs_error_persistence", F.abs(F.col("target") - F.col("persistence")))
            .withColumn("sq_error_persistence", F.pow(F.col("target") - F.col("persistence"), 2))
            .withColumn("abs_error_diurnal", F.abs(F.col("target") - F.col("diurnal_persistence")))
            .withColumn("sq_error_diurnal", F.pow(F.col("target") - F.col("diurnal_persistence"), 2))
            .groupBy("location_id")
            .agg(
                F.avg("abs_error_persistence").alias("mae_persistence"),
                F.sqrt(F.avg("sq_error_persistence")).alias("rmse_persistence"),
                F.avg("abs_error_model").alias("mae_model"),
                F.sqrt(F.avg("sq_error_model")).alias("rmse_model"),
                F.avg(F.when(F.col("diurnal_observed") == 1, F.col("abs_error_diurnal"))).alias("mae_diurnal"),
                F.sqrt(F.avg(F.when(F.col("diurnal_observed") == 1, F.col("sq_error_diurnal")))).alias("rmse_diurnal"),
                F.avg(F.when(F.col("diurnal_observed") == 1, F.col("abs_error_model"))).alias("mae_model_diurnal_subset"),
                F.sqrt(F.avg(F.when(F.col("diurnal_observed") == 1, F.col("sq_error_model")))).alias("rmse_model_diurnal_subset"),
                F.count("target").alias("n_test"),
                F.sum(F.when(F.col("diurnal_observed") == 1, 1).otherwise(0)).alias("n_diurnal_test"),
            )
            .toPandas()
        )
        if len(station) >= 2:
            mae_gain = station["mae_persistence"].to_numpy() - station["mae_model"].to_numpy()
            rmse_gain = station["rmse_persistence"].to_numpy() - station["rmse_model"].to_numpy()
            diurnal_station = station.dropna(
                subset=["mae_diurnal", "rmse_diurnal", "mae_model_diurnal_subset", "rmse_model_diurnal_subset"]
            )
            diurnal_mae_gain = (
                diurnal_station["mae_diurnal"] - diurnal_station["mae_model_diurnal_subset"]
            ).to_numpy()
            diurnal_rmse_gain = (
                diurnal_station["rmse_diurnal"] - diurnal_station["rmse_model_diurnal_subset"]
            ).to_numpy()
            rng = np.random.default_rng(42)
            indices = rng.integers(0, len(station), size=(2000, len(station)))
            mae_boot = mae_gain[indices].mean(axis=1)
            rmse_boot = rmse_gain[indices].mean(axis=1)
            station_result = {
                "test_rows": int(station["n_test"].sum()),
                "test_stations": int(len(station)),
                "station_mean_mae_gain": float(mae_gain.mean()),
                "station_mae_gain_ci95_low": float(np.quantile(mae_boot, 0.025)),
                "station_mae_gain_ci95_high": float(np.quantile(mae_boot, 0.975)),
                "station_mean_rmse_gain": float(rmse_gain.mean()),
                "station_rmse_gain_ci95_low": float(np.quantile(rmse_boot, 0.025)),
                "station_rmse_gain_ci95_high": float(np.quantile(rmse_boot, 0.975)),
                "diurnal_test_stations": int(len(diurnal_station)),
                "diurnal_test_rows_station_sum": int(diurnal_station["n_diurnal_test"].sum()),
            }
            if len(diurnal_station) >= 2:
                diurnal_indices = rng.integers(
                    0, len(diurnal_station), size=(2000, len(diurnal_station))
                )
                diurnal_mae_boot = diurnal_mae_gain[diurnal_indices].mean(axis=1)
                diurnal_rmse_boot = diurnal_rmse_gain[diurnal_indices].mean(axis=1)
                station_result.update({
                    "station_mean_diurnal_mae_gain": float(diurnal_mae_gain.mean()),
                    "station_diurnal_mae_gain_ci95_low": float(np.quantile(diurnal_mae_boot, 0.025)),
                    "station_diurnal_mae_gain_ci95_high": float(np.quantile(diurnal_mae_boot, 0.975)),
                    "station_mean_diurnal_rmse_gain": float(diurnal_rmse_gain.mean()),
                    "station_diurnal_rmse_gain_ci95_low": float(np.quantile(diurnal_rmse_boot, 0.025)),
                    "station_diurnal_rmse_gain_ci95_high": float(np.quantile(diurnal_rmse_boot, 0.975)),
                })
            rows[-1].update(station_result)
            if station_metric_rows is not None:
                for record in station.to_dict(orient="records"):
                    station_metric_rows.append({
                        "split": split_name,
                        "horizon_hours": int(horizon_hours),
                        "model": name,
                        "location_id": int(record["location_id"]),
                        "test_rows": int(record["n_test"]),
                        "diurnal_test_rows": int(record["n_diurnal_test"]),
                        "mae_model": float(record["mae_model"]),
                        "mae_persistence": float(record["mae_persistence"]),
                        "mae_diurnal": (
                            float(record["mae_diurnal"])
                            if pd.notna(record["mae_diurnal"]) else None
                        ),
                        "mae_gain_vs_persistence": float(record["mae_persistence"] - record["mae_model"]),
                        "mae_gain_vs_diurnal": (
                            float(record["mae_diurnal"] - record["mae_model_diurnal_subset"])
                            if pd.notna(record["mae_model_diurnal_subset"])
                            and pd.notna(record["mae_diurnal"]) else None
                        ),
                    })
            if station_day_metric_rows is not None:
                daily = (
                    predictions.withColumn("test_date", F.to_date("origin_time"))
                    .groupBy("location_id", "test_date")
                    .agg(
                        F.count("target").alias("test_rows"),
                        F.sum(F.abs(F.col("target") - F.col("prediction"))).alias("model_abs_error_sum"),
                        F.sum(F.abs(F.col("target") - F.col("persistence"))).alias("persistence_abs_error_sum"),
                        F.sum(F.when(
                            (F.col("diurnal_observed") == 1) & F.col("diurnal_persistence").isNotNull(), 1
                        ).otherwise(0)).alias("diurnal_test_rows"),
                        F.sum(F.when(
                            (F.col("diurnal_observed") == 1) & F.col("diurnal_persistence").isNotNull(),
                            F.abs(F.col("target") - F.col("prediction")),
                        ).otherwise(0.0)).alias("model_diurnal_abs_error_sum"),
                        F.sum(F.when(
                            (F.col("diurnal_observed") == 1) & F.col("diurnal_persistence").isNotNull(),
                            F.abs(F.col("target") - F.col("diurnal_persistence")),
                        ).otherwise(0.0)).alias("diurnal_abs_error_sum"),
                    ).toPandas()
                )
                for record in daily.to_dict(orient="records"):
                    station_day_metric_rows.append({
                        "split": split_name,
                        "horizon_hours": int(horizon_hours),
                        "model": name,
                        "location_id": int(record["location_id"]),
                        "test_date": record["test_date"].isoformat(),
                        "test_rows": int(record["test_rows"]),
                        "model_abs_error_sum": float(record["model_abs_error_sum"]),
                        "persistence_abs_error_sum": float(record["persistence_abs_error_sum"]),
                        "diurnal_test_rows": int(record["diurnal_test_rows"]),
                        "model_diurnal_abs_error_sum": float(record["model_diurnal_abs_error_sum"]),
                        "diurnal_abs_error_sum": float(record["diurnal_abs_error_sum"]),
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
        "--station-folds", type=int, default=5,
        help="Jumlah fold validasi lintas stasiun (default: 5).",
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
        rows = []
        station_split_metadata = {}
        station_metric_rows = []
        station_day_metric_rows = []
        for horizon in args.horizons:
            pairs = build_pairs(source, horizon_hours=horizon).withColumn(
                "_origin_epoch", F.unix_timestamp("origin_time")
            ).cache()
            cutoff_values = pairs.approxQuantile("_origin_epoch", [0.6, 0.8], 0.001)
            if len(cutoff_values) != 2:
                print(f"Lewati horizon {horizon}: tidak ada pasangan pengamatan yang valid.")
                pairs.unpersist()
                continue
            temporal_mid_cutoff, cutoff = cutoff_values
            # Embargo the full forecast horizon at the temporal boundary so no
            # training target can reach into the test period.
            temporal_train = pairs.filter(F.col("_origin_epoch") <= F.lit(cutoff - horizon * 3600))
            temporal_test = pairs.filter(F.col("_origin_epoch") > F.lit(cutoff))
            rows.extend(evaluate_split(
                temporal_train, temporal_test, "temporal_80_20", horizon,
                station_metric_rows, station_day_metric_rows,
            ))
            temporal_split_key = f"h{horizon}_temporal"
            station_split_metadata[temporal_split_key] = {
                "cutoff_utc_epoch": float(cutoff),
                "train_rows": int(temporal_train.count()),
                "test_rows": int(temporal_test.count()),
                "test_station_ids": [int(r[0]) for r in temporal_test.select("location_id").distinct().collect()],
            }

            if temporal_mid_cutoff >= cutoff:
                raise ValueError(
                    f"Horizon {horizon}: temporal cutoffs 60th/80th percentile are not distinct."
                )
            temporal_mid_train = pairs.filter(
                F.col("_origin_epoch") <= F.lit(temporal_mid_cutoff - horizon * 3600)
            )
            temporal_mid_test = pairs.filter(
                (F.col("_origin_epoch") > F.lit(temporal_mid_cutoff))
                & (F.col("_origin_epoch") <= F.lit(cutoff))
            )
            rows.extend(evaluate_split(
                temporal_mid_train, temporal_mid_test, "temporal_60_20", horizon,
                station_metric_rows, station_day_metric_rows,
            ))
            station_split_metadata[f"h{horizon}_temporal_60_20"] = {
                "cutoff_utc_epoch": float(temporal_mid_cutoff),
                "test_end_cutoff_utc_epoch": float(cutoff),
                "train_rows": int(temporal_mid_train.count()),
                "test_rows": int(temporal_mid_test.count()),
                "test_station_ids": [
                    int(r[0]) for r in temporal_mid_test.select("location_id").distinct().collect()
                ],
            }

            if args.station_folds < 2:
                raise ValueError("station-folds harus >= 2")
            eligible_test_ids = [
                int(r[0]) for r in temporal_test.select("location_id").distinct().collect()
            ]
            if len(eligible_test_ids) < 2:
                raise ValueError(
                    f"Horizon {horizon}: perlu minimal dua stasiun dengan pasangan uji, "
                    f"hanya ditemukan {len(eligible_test_ids)}."
                )
            shuffled_test_ids = np.random.default_rng(42).permutation(eligible_test_ids)
            station_folds = [
                sorted(int(x) for x in fold)
                for fold in np.array_split(shuffled_test_ids, min(args.station_folds, len(shuffled_test_ids)))
                if len(fold)
            ]
            assigned_test_ids = [station_id for fold in station_folds for station_id in fold]
            if len(assigned_test_ids) != len(set(assigned_test_ids)):
                raise RuntimeError(f"Horizon {horizon}: stasiun terduplikasi pada penugasan fold.")
            if set(assigned_test_ids) != set(eligible_test_ids):
                raise RuntimeError(f"Horizon {horizon}: penugasan fold tidak sama dengan stasiun uji eligible.")
            covered_test_ids = set()
            for fold_index, heldout_ids in enumerate(station_folds, start=1):
                heldout = set(heldout_ids)
                hold_expr = F.col("location_id").isin(list(heldout))
                spatial_train = pairs.filter(~hold_expr & (F.col("_origin_epoch") <= F.lit(cutoff - horizon * 3600)))
                spatial_test = pairs.filter(hold_expr & (F.col("_origin_epoch") > F.lit(cutoff)))
                split_name = f"unseen_stations_fold_{fold_index}"
                training_station_overlap = spatial_train.filter(hold_expr).limit(1).count()
                if training_station_overlap:
                    raise RuntimeError(
                        f"Horizon {horizon}, fold {fold_index}: stasiun uji ditemukan di pelatihan."
                    )
                rows.extend(evaluate_split(
                    spatial_train, spatial_test, split_name, horizon,
                    station_metric_rows, station_day_metric_rows,
                ))
                effective_test_ids = [int(r[0]) for r in spatial_test.select("location_id").distinct().collect()]
                covered_test_ids.update(effective_test_ids)
                station_split_metadata[f"h{horizon}_fold{fold_index}"] = {
                    "selected_station_ids": sorted(heldout_ids),
                    "stations_with_valid_test_pairs": sorted(effective_test_ids),
                    "training_station_overlap_count": int(training_station_overlap),
                    "cutoff_utc_epoch": float(cutoff),
                }
            station_split_metadata[f"h{horizon}_station_fold_coverage"] = {
                "eligible_test_station_ids": sorted(eligible_test_ids),
                "covered_test_station_ids": sorted(covered_test_ids),
                "uncovered_test_station_ids": sorted(set(eligible_test_ids) - covered_test_ids),
                "fold_count": len(station_folds),
                "fold_assignment_seed": 42,
                "coverage_verified": set(covered_test_ids) == set(eligible_test_ids),
                "folds_disjoint": len(assigned_test_ids) == len(set(assigned_test_ids)),
            }
            print(f"Horizon {horizon} jam: {pairs.count():,} pasangan valid; cutoff UTC epoch {cutoff}")
            pairs.unpersist()
        if not rows:
            raise ValueError("Tidak ada horizon yang menghasilkan pasangan data valid.")
        os.makedirs(args.results_dir, exist_ok=True)
        output = os.path.join(args.results_dir, "pm25_regression_metrics.csv")
        results = pd.DataFrame(rows)
        results.to_csv(output, index=False)
        station_detail_output = os.path.join(args.results_dir, "pm25_regression_station_metrics.csv")
        pd.DataFrame(station_metric_rows).to_csv(station_detail_output, index=False)
        station_day_output = os.path.join(args.results_dir, "pm25_regression_station_day_metrics.csv")
        pd.DataFrame(station_day_metric_rows).to_csv(station_day_output, index=False)
        model_results = results[results["model"] != "Persistence"]
        seed_results = model_results[model_results["split"].str.startswith("unseen_stations_fold_")]
        diurnal_summary = (
            seed_results.groupby(["horizon_hours", "model"], as_index=False)
            .agg(
                fold_count=("split", "nunique"),
                skill_mae_vs_diurnal_mean=("skill_mae_vs_diurnal", "mean"),
                skill_mae_vs_diurnal_sd=("skill_mae_vs_diurnal", "std"),
                skill_mae_vs_diurnal_min=("skill_mae_vs_diurnal", "min"),
                skill_mae_vs_diurnal_max=("skill_mae_vs_diurnal", "max"),
                diurnal_test_rows_min=("diurnal_test_rows", "min"),
                diurnal_test_rows_max=("diurnal_test_rows", "max"),
                diurnal_station_count_min=("diurnal_test_stations", "min"),
                diurnal_mean_station_mae_gain=("station_mean_diurnal_mae_gain", "mean"),
                diurnal_station_mae_gain_ci95_low_mean=("station_diurnal_mae_gain_ci95_low", "mean"),
                diurnal_station_mae_gain_ci95_high_mean=("station_diurnal_mae_gain_ci95_high", "mean"),
                diurnal_positive_station_ci_count=(
                    "station_diurnal_mae_gain_ci95_low", lambda s: int((s > 0).sum())
                ),
            )
        )
        diurnal_summary.to_csv(
            os.path.join(args.results_dir, "pm25_regression_diurnal_fold_summary.csv"), index=False
        )
        aggregate = (
            seed_results.groupby(["horizon_hours", "model"], as_index=False)
            .agg(
                fold_count=("split", "nunique"),
                skill_mae_mean=("skill_mae", "mean"),
                skill_mae_sd=("skill_mae", "std"),
                skill_mae_min=("skill_mae", "min"),
                skill_mae_max=("skill_mae", "max"),
                mae_mean=("mae", "mean"),
                rmse_mean=("rmse", "mean"),
                positive_station_ci_count=("station_mae_gain_ci95_low", lambda s: int((s > 0).sum())),
            )
        )
        aggregate.to_csv(os.path.join(args.results_dir, "pm25_regression_station_fold_summary.csv"), index=False)
        with open(os.path.join(args.results_dir, "pm25_regression_split.json"), "w", encoding="utf-8") as f:
            json.dump({
                "station_fold_count": args.station_folds,
                "station_fold_assignment_seed": 42,
                "station_splits": station_split_metadata,
                "cutoff_rule": "60th and 80th percentiles of valid forecast origins, recomputed per horizon",
                "temporal_robustness_rule": "train through 60th percentile with horizon embargo; test origins in (60th, 80th] percentile block",
                "embargo_rule": "training origins end horizon_hours before the cutoff",
                "horizons_hours": args.horizons,
            }, f, ensure_ascii=False, indent=2)
        missing_spatial_ids = {
            key: value["uncovered_test_station_ids"]
            for key, value in station_split_metadata.items()
            if key.endswith("_station_fold_coverage") and value["uncovered_test_station_ids"]
        }
        if missing_spatial_ids:
            raise RuntimeError(f"Fold stasiun tidak mencakup semua stasiun uji: {missing_spatial_ids}")
        print(results.to_string(index=False))
        print("\nRingkasan fold lokasi:")
        print(aggregate.to_string(index=False))
        print("\nSkill terhadap diurnal persistence pada subset yang sama:")
        print(diurnal_summary.to_string(index=False))
        print(f"Hasil tersimpan: {output}")
        print(f"Metrik per stasiun tersimpan: {station_detail_output}")
        print(f"Metrik per stasiun-hari tersimpan: {station_day_output}")
        pairs.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
