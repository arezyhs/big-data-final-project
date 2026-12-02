"""Spark MLlib Pipeline: VectorAssembler, StandardScaler, LinearSVC, & Uji Skalabilitas."""

from __future__ import annotations

import argparse
import os
import time
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LinearSVC,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import Window
from pyspark.sql import functions as F

from src.config import (
    HDFS_CLEAN_PARQUET,
    HDFS_RESULTS_DIR,
    LOCAL_PROCESSED_DIR,
    TARGET_PARAMETERS,
)
from src.spark.utils import create_spark_session


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pelatihan & uji skalabilitas LinearSVC (25%, 50%, 100%) di Spark MLlib."
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Baca/tulis dari direktori lokal data/processed alih-alih HDFS.",
    )
    parser.add_argument("--input", default=None, help="Override path Parquet bersih.")
    parser.add_argument("--results-dir", default=None, help="Override direktori hasil evaluasi.")
    parser.add_argument(
        "--fractions",
        nargs="+",
        type=float,
        default=[0.25, 0.50, 1.00],
        help="Proporsi sampel uji skalabilitas (default: 0.25 0.50 1.00).",
    )
    parser.add_argument(
        "--save-mongo",
        action="store_true",
        help="Simpan sampel hasil prediksi skenario 100%% ke MongoDB.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Bandingkan LinearSVC dengan LogisticRegression, RandomForest, dan GBTClassifier.",
    )
    parser.add_argument(
        "--skip-scalability",
        action="store_true",
        help="Lewati uji skala 25/50/100%% (berguna saat hanya menjalankan --compare).",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[],
        help="Uji multi-horizon (jam ke depan), misal: --horizons 1 3 6 24",
    )
    return parser.parse_args()


def evaluate_predictions(predictions) -> dict:
    """Hitung Accuracy, Precision, Recall, dan F1-Score."""
    metrics = {}
    metric_map = {
        "accuracy": "accuracy",
        "precision": "weightedPrecision",
        "recall": "weightedRecall",
        "f1_score": "f1",
    }
    for key, spark_metric in metric_map.items():
        evaluator = MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName=spark_metric
        )
        metrics[key] = round(float(evaluator.evaluate(predictions)), 4)
    return metrics


def get_active_feature_cols(df_clean) -> list[str]:
    """Pilih kolom fitur yang tersedia dan memiliki varians > 0 agar StandardScaler aman."""
    candidate_cols = TARGET_PARAMETERS + ["pm25_lag1", "pm25_diff1", "hour_utc", "month_utc"]
    present_cols = [c for c in candidate_cols if c in df_clean.columns]
    stats = df_clean.agg(*[F.stddev(c).alias(c) for c in present_cols]).collect()[0]
    active = [c for c in present_cols if stats[c] is not None and float(stats[c]) > 0.0]
    return active


def time_based_split(df, train_ratio: float = 0.8):
    """Bagi data secara kronologis berdasarkan timestamp (mencegah kebocoran masa depan)."""
    df_ts = df.withColumn("_ts_epoch", F.unix_timestamp("timestamp"))
    cutoff = df_ts.approxQuantile("_ts_epoch", [train_ratio], 0.001)[0]
    train_df = df_ts.filter(F.col("_ts_epoch") <= cutoff).drop("_ts_epoch")
    test_df = df_ts.filter(F.col("_ts_epoch") > cutoff).drop("_ts_epoch")
    return train_df, test_df


def run_experiment(df_clean, feature_cols: list[str], fraction: float):
    """Jalankan pipeline VectorAssembler -> StandardScaler -> LinearSVC untuk proporsi tertentu."""
    df_sample = (
        df_clean
        if fraction >= 1.0
        else df_clean.sample(withReplacement=False, fraction=fraction, seed=42)
    )
    row_count = df_sample.count()
    train_df, test_df = time_based_split(df_sample, train_ratio=0.8)

    assembler = VectorAssembler(
        inputCols=feature_cols, outputCol="raw_features", handleInvalid="skip"
    )
    scaler = StandardScaler(
        inputCol="raw_features", outputCol="scaled_features", withMean=True, withStd=True
    )
    lsvc = LinearSVC(
        featuresCol="scaled_features", labelCol="label", maxIter=100, regParam=0.1
    )
    pipeline = Pipeline(stages=[assembler, scaler, lsvc])

    start_time = time.perf_counter()
    model = pipeline.fit(train_df)
    predictions = model.transform(test_df).cache()
    _ = predictions.count()
    elapsed_sec = round(time.perf_counter() - start_time, 3)

    metrics = evaluate_predictions(predictions)
    result = {
        "scale_pct": int(fraction * 100),
        "rows": row_count,
        "train_rows": train_df.count(),
        "test_rows": test_df.count(),
        "execution_time_s": elapsed_sec,
        **metrics,
    }
    return result, predictions


def run_model_comparison(df_clean, feature_cols: list[str]) -> list[dict]:
    """Bandingkan LinearSVC vs LogisticRegression, RandomForest, dan GBTClassifier (100% data)."""
    train_df, test_df = time_based_split(df_clean, train_ratio=0.8)
    train_df = train_df.cache()
    test_df = test_df.cache()
    train_rows = train_df.count()
    test_rows = test_df.count()

    assembler = VectorAssembler(
        inputCols=feature_cols, outputCol="raw_features", handleInvalid="skip"
    )
    scaler = StandardScaler(
        inputCol="raw_features", outputCol="scaled_features", withMean=True, withStd=True
    )

    classifiers = [
        ("LinearSVC", LinearSVC(featuresCol="scaled_features", labelCol="label", maxIter=100, regParam=0.1)),
        ("LogisticRegression", LogisticRegression(featuresCol="scaled_features", labelCol="label", maxIter=100, regParam=0.01)),
        ("RandomForest", RandomForestClassifier(featuresCol="scaled_features", labelCol="label", numTrees=50, maxDepth=8, seed=42)),
        ("GBTClassifier", GBTClassifier(featuresCol="scaled_features", labelCol="label", maxIter=30, maxDepth=5, seed=42)),
    ]

    results = []
    for name, clf in classifiers:
        print(f"\n--- Melatih & Evaluasi Model: {name} ---")
        pipeline = Pipeline(stages=[assembler, scaler, clf])
        start_time = time.perf_counter()
        model = pipeline.fit(train_df)
        preds = model.transform(test_df).cache()
        _ = preds.count()
        elapsed_sec = round(time.perf_counter() - start_time, 3)

        metrics = evaluate_predictions(preds)
        row = {
            "model": name,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "execution_time_s": elapsed_sec,
            **metrics,
        }
        results.append(row)
        print(row)
        preds.unpersist()

    train_df.unpersist()
    test_df.unpersist()
    return results


def run_multi_horizon(df_clean, feature_cols: list[str], horizons: list[int]) -> list[dict]:
    """Uji degradasi performa 4 model MLlib pada berbagai horizon (t+1, t+3, t+6, t+24)."""
    window_spec = Window.partitionBy("location_id").orderBy("timestamp")
    assembler = VectorAssembler(
        inputCols=feature_cols, outputCol="raw_features", handleInvalid="skip"
    )
    scaler = StandardScaler(
        inputCol="raw_features", outputCol="scaled_features", withMean=True, withStd=True
    )

    results = []
    for h in sorted(horizons):
        df_h = (
            df_clean.withColumn("label", F.lead("is_unhealthy_t", h).over(window_spec))
            .filter(F.col("label").isNotNull())
            .cache()
        )
        row_count = df_h.count()
        train_df, test_df = time_based_split(df_h, train_ratio=0.8)
        train_df = train_df.cache()
        test_df = test_df.cache()

        models = [
            ("LinearSVC", LinearSVC(featuresCol="scaled_features", labelCol="label", maxIter=100, regParam=0.1)),
            ("LogisticRegression", LogisticRegression(featuresCol="scaled_features", labelCol="label", maxIter=100, regParam=0.01)),
            ("RandomForest", RandomForestClassifier(featuresCol="scaled_features", labelCol="label", numTrees=50, maxDepth=8, seed=42)),
            ("GBTClassifier", GBTClassifier(featuresCol="scaled_features", labelCol="label", maxIter=30, maxDepth=5, seed=42)),
        ]
        for name, clf in models:
            print(f"\n--- Multi-Horizon t+{h} jam | Model: {name} ---")
            pipeline = Pipeline(stages=[assembler, scaler, clf])
            start_time = time.perf_counter()
            model = pipeline.fit(train_df)
            preds = model.transform(test_df).cache()
            _ = preds.count()
            elapsed_sec = round(time.perf_counter() - start_time, 3)

            metrics = evaluate_predictions(preds)
            row = {
                "horizon_hours": h,
                "model": name,
                "rows": row_count,
                "execution_time_s": elapsed_sec,
                **metrics,
            }
            results.append(row)
            print(row)
            preds.unpersist()

        train_df.unpersist()
        test_df.unpersist()
        df_h.unpersist()
    return results


def main():
    args = parse_args()
    input_path = args.input or (
        os.path.join(LOCAL_PROCESSED_DIR, "air_quality_clean.parquet")
        if args.local
        else HDFS_CLEAN_PARQUET
    )
    results_dir = args.results_dir or (
        LOCAL_PROCESSED_DIR if args.local else HDFS_RESULTS_DIR
    )

    spark = create_spark_session("Kelompok8-AirQuality-MLlib-LinearSVC", local_mode=args.local)
    try:
        print(f"Membaca dataset bersih dari: {input_path}")
        df_clean = spark.read.parquet(input_path).cache()
        feature_cols = get_active_feature_cols(df_clean)
        print(f"Fitur aktif untuk LinearSVC ({len(feature_cols)}): {feature_cols}")

        experiment_rows = []
        last_predictions = None
        if not args.skip_scalability:
            for frac in sorted(args.fractions):
                print(f"\n--- Menjalankan Uji Skalabilitas: {int(frac * 100)}% ---")
                res, preds = run_experiment(df_clean, feature_cols, frac)
                experiment_rows.append(res)
                last_predictions = preds
                print(res)

            df_summary = pd.DataFrame(experiment_rows)
            print("\n=== RINGKASAN HASIL EKSPERIMEN SKALABILITAS ===")
            print(df_summary.to_string(index=False))

            os.makedirs(LOCAL_PROCESSED_DIR, exist_ok=True)
            local_summary_path = os.path.join(LOCAL_PROCESSED_DIR, "scalability_metrics.csv")
            df_summary.to_csv(local_summary_path, index=False)
            print(f"Ringkasan lokal tersimpan di: {local_summary_path}")

            if not args.local:
                spark.createDataFrame(experiment_rows).coalesce(1).write.mode("overwrite").option(
                    "header", True
                ).csv(f"{results_dir}/scalability_metrics")

        if args.compare:
            comp_rows = run_model_comparison(df_clean, feature_cols)
            df_comp = pd.DataFrame(comp_rows)
            print("\n=== RINGKASAN PERBANDINGAN ALGORITMA (SPARK MLLIB) ===")
            print(df_comp.to_string(index=False))

            os.makedirs(LOCAL_PROCESSED_DIR, exist_ok=True)
            local_comp_path = os.path.join(LOCAL_PROCESSED_DIR, "model_comparison.csv")
            df_comp.to_csv(local_comp_path, index=False)
            print(f"Perbandingan model lokal tersimpan di: {local_comp_path}")

            if not args.local:
                spark.createDataFrame(comp_rows).coalesce(1).write.mode("overwrite").option(
                    "header", True
                ).csv(f"{results_dir}/model_comparison")

        if args.horizons:
            h_rows = run_multi_horizon(df_clean, feature_cols, args.horizons)
            df_h = pd.DataFrame(h_rows)
            print("\n=== RINGKASAN UJI MULTI-HORIZON (t+h JAM) ===")
            print(df_h.to_string(index=False))

            os.makedirs(LOCAL_PROCESSED_DIR, exist_ok=True)
            local_h_path = os.path.join(LOCAL_PROCESSED_DIR, "horizon_metrics.csv")
            df_h.to_csv(local_h_path, index=False)
            print(f"Hasil multi-horizon tersimpan di: {local_h_path}")

            if not args.local:
                spark.createDataFrame(h_rows).coalesce(1).write.mode("overwrite").option(
                    "header", True
                ).csv(f"{results_dir}/horizon_metrics")

        if args.save_mongo and last_predictions is not None:
            from src.storage.mongo_sink import read_sample_predictions, save_predictions_to_mongo

            sample_docs = [
                {
                    "timestamp": str(r["timestamp"]),
                    "location_id": int(r["location_id"]),
                    "location_name": r["location_name"],
                    "label_actual": int(r["label"]),
                    "label_predicted": int(r["prediction"]),
                    "kategori_prediksi": "Tidak Sehat" if int(r["prediction"]) == 1 else "Baik",
                    "model": "LinearSVC",
                    "sumber": "Spark MLlib",
                }
                for r in last_predictions.select(
                    "timestamp", "location_id", "location_name", "label", "prediction"
                )
                .limit(100)
                .collect()
            ]
            inserted = save_predictions_to_mongo(sample_docs, clear_existing=True)
            print(f"\n[MongoDB] Berhasil menyimpan {inserted} dokumen prediksi.")
            print("[MongoDB] Contoh pembacaan kembali:", read_sample_predictions(limit=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
