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
from pyspark.sql import functions as F

from src.config import (
    HDFS_BASE_PARQUET,
    HDFS_CLEAN_PARQUET,
    HDFS_RESULTS_DIR,
    LOCAL_BASE_PARQUET,
    LOCAL_PROCESSED_DIR,
    MIN_OBSERVED_COVERAGE,
    TARGET_PARAMETERS,
)
from src.spark.feature_engineering import add_horizon_label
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
    parser.add_argument(
        "--base-input",
        default=None,
        help="Override path Parquet basis fitur (untuk multi-horizon).",
    )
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
    parser.add_argument(
        "--allow-clean-fallback",
        action="store_true",
        help="Izinkan multi-horizon memakai dataset bersih t+1 bila basis fitur tidak ada "
        "(jumlah baris lebih kecil & tidak sebanding).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Lewati warm-up JVM (tidak disarankan jika metrik waktu ingin dibandingkan).",
    )
    args = parser.parse_args()
    # Prediksi untuk MongoDB berasal dari uji skala atau --compare; tanpa keduanya tidak ada
    # yang bisa disimpan (sebelumnya dilewati tanpa pesan).
    if args.save_mongo and args.skip_scalability and not args.compare:
        parser.error("--save-mongo membutuhkan uji skalabilitas atau --compare")
    return args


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


def get_feature_quality(df_clean) -> tuple[list[str], list[dict]]:
    """Pilih fitur yang tersedia, bervarians, dan punya cakupan observasi cukup.

    Fitur polutan yang hampir seluruhnya hasil imputasi (mis. PM10/O3 pada data
    Indonesia) tidak dimasukkan ke model. Keputusan ini dicatat ke
    ``feature_quality.csv`` agar transparan di artikel.
    """
    candidate_cols = TARGET_PARAMETERS + [
        "pm25_lag1",
        "pm25_diff1",
        "hour_utc",
        "month_utc",
    ]
    present_cols = [c for c in candidate_cols if c in df_clean.columns]

    stats = df_clean.agg(*[F.stddev(c).alias(c) for c in present_cols]).collect()[0]
    observed_cols = [
        f"{p}_observed" for p in TARGET_PARAMETERS if f"{p}_observed" in df_clean.columns
    ]
    coverage = {}
    if observed_cols:
        coverage_row = df_clean.agg(
            *[F.avg(c).alias(c) for c in observed_cols]
        ).collect()[0]
        coverage = {
            p: float(coverage_row[f"{p}_observed"] or 0.0) for p in TARGET_PARAMETERS
        }

    active: list[str] = []
    quality_rows: list[dict] = []
    for col in candidate_cols:
        if col not in present_cols:
            quality_rows.append(
                {
                    "feature": col,
                    "present": False,
                    "observed_coverage_pct": 0.0,
                    "std_after_impute": None,
                    "selected": False,
                    "reason": "tidak tersedia",
                }
            )
            continue

        std_val = stats[col]
        std_float = float(std_val) if std_val is not None else 0.0
        is_pollutant = col in TARGET_PARAMETERS
        cov = coverage.get(col, 1.0) if is_pollutant else 1.0
        has_variance = std_val is not None and std_float > 0.0
        enough_coverage = (not is_pollutant) or cov >= MIN_OBSERVED_COVERAGE
        selected = bool(has_variance and enough_coverage)

        if selected:
            reason = "ok"
            active.append(col)
        elif not has_variance:
            reason = "std = 0 setelah imputasi"
        else:
            reason = f"cakupan observasi {cov * 100:.2f}% < {MIN_OBSERVED_COVERAGE * 100:.0f}%"

        quality_rows.append(
            {
                "feature": col,
                "present": True,
                "observed_coverage_pct": round(100.0 * cov, 2),
                "std_after_impute": round(std_float, 6),
                "selected": selected,
                "reason": reason,
            }
        )
    return active, quality_rows


def write_feature_quality(spark, quality_rows: list[dict], results_dir: str, local_mode: bool) -> None:
    """Simpan laporan kualitas fitur ke lokal dan (jika ada) HDFS."""
    os.makedirs(LOCAL_PROCESSED_DIR, exist_ok=True)
    local_path = os.path.join(LOCAL_PROCESSED_DIR, "feature_quality.csv")
    df_quality = pd.DataFrame(quality_rows)
    df_quality.to_csv(local_path, index=False)
    print(f"Kualitas fitur lokal tersimpan di: {local_path}")
    print(df_quality.to_string(index=False))

    if not local_mode:
        spark.createDataFrame(quality_rows).coalesce(1).write.mode("overwrite").option(
            "header", True
        ).csv(f"{results_dir}/feature_quality")


def build_classifier(name: str):
    """Factory classifier agar setiap pipeline memakai objek stage yang bersih."""
    if name == "LinearSVC":
        return LinearSVC(
            featuresCol="scaled_features", labelCol="label", maxIter=100, regParam=0.1
        )
    if name == "LogisticRegression":
        return LogisticRegression(
            featuresCol="scaled_features", labelCol="label", maxIter=100, regParam=0.01
        )
    if name == "RandomForest":
        return RandomForestClassifier(
            featuresCol="scaled_features",
            labelCol="label",
            numTrees=50,
            maxDepth=8,
            seed=42,
        )
    if name == "GBTClassifier":
        return GBTClassifier(
            featuresCol="scaled_features",
            labelCol="label",
            maxIter=30,
            maxDepth=5,
            seed=42,
        )
    raise ValueError(f"Model tidak dikenal: {name}")


def build_pipeline(model_name: str, feature_cols: list[str]) -> Pipeline:
    """Bangun pipeline VectorAssembler -> StandardScaler -> classifier."""
    assembler = VectorAssembler(
        inputCols=feature_cols, outputCol="raw_features", handleInvalid="skip"
    )
    scaler = StandardScaler(
        inputCol="raw_features", outputCol="scaled_features", withMean=True, withStd=True
    )
    return Pipeline(stages=[assembler, scaler, build_classifier(model_name)])


def time_based_split(df, train_ratio: float = 0.8, horizon_hours: int = 1):
    """Bagi data secara kronologis berdasarkan timestamp (mencegah kebocoran masa depan).

    Label baris pada jam t berasal dari jam t+h. Baris latih dalam h jam terakhir
    sebelum cutoff akan berlabel status di periode uji, jadi baris itu dibuang
    (embargo h jam) agar tidak ada informasi periode uji yang masuk ke data latih.
    """
    df_ts = df.withColumn("_ts_epoch", F.unix_timestamp("timestamp"))
    # relativeError=0 -> kuantil eksak. Dengan toleransi 0.001 cutoff bisa bergeser
    # +-3 jam antar-run (tergantung partisi), sehingga tiap skrip memakai split berbeda.
    cutoff = df_ts.approxQuantile("_ts_epoch", [train_ratio], 0.0)[0]
    train_end = cutoff - horizon_hours * 3600
    train_df = df_ts.filter(F.col("_ts_epoch") <= train_end).drop("_ts_epoch")
    test_df = df_ts.filter(F.col("_ts_epoch") > cutoff).drop("_ts_epoch")
    return train_df, test_df


def warm_up(df_clean, feature_cols: list[str], sample_rows: int = 3000) -> None:
    """Latih pipeline kecil sekali agar waktu eksekusi tidak didominasi startup JVM."""
    print("\n[Warm-up] Melatih pipeline LinearSVC pada sampel kecil...")
    tiny = df_clean.limit(sample_rows).cache()
    train_df, test_df = time_based_split(tiny, train_ratio=0.8)
    try:
        if train_df.count() > 0 and test_df.count() > 0:
            model = build_pipeline("LinearSVC", feature_cols).fit(train_df)
            model.transform(test_df).count()
        print("[Warm-up] Selesai.")
    finally:
        tiny.unpersist()


def run_experiment(train_full, test_full, feature_cols: list[str], fraction: float):
    """Jalankan pipeline LinearSVC pada proporsi data yang sama secara kronologis."""
    sampled = fraction < 1.0
    if sampled:
        train_df = train_full.sample(withReplacement=False, fraction=fraction, seed=42).cache()
        test_df = test_full.sample(withReplacement=False, fraction=fraction, seed=42).cache()
    else:
        train_df, test_df = train_full, test_full

    train_rows = train_df.count()
    test_rows = test_df.count()
    row_count = train_rows + test_rows

    pipeline = build_pipeline("LinearSVC", feature_cols)
    start_time = time.perf_counter()
    model = pipeline.fit(train_df)
    predictions = model.transform(test_df).cache()
    _ = predictions.count()
    elapsed_sec = round(time.perf_counter() - start_time, 3)

    metrics = evaluate_predictions(predictions)
    result = {
        "scale_pct": int(round(fraction * 100)),
        "rows": row_count,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "execution_time_s": elapsed_sec,
        **metrics,
    }
    if sampled:
        train_df.unpersist()
        test_df.unpersist()
    return result, predictions


def run_model_comparison(train_df, test_df, feature_cols: list[str]):
    """Bandingkan LinearSVC vs LogisticRegression, RandomForest, dan GBTClassifier."""
    train_df = train_df.cache()
    test_df = test_df.cache()
    train_rows = train_df.count()
    test_rows = test_df.count()

    model_names = ["LinearSVC", "LogisticRegression", "RandomForest", "GBTClassifier"]
    results = []
    linear_predictions = None
    for name in model_names:
        print(f"\n--- Melatih & Evaluasi Model: {name} ---")
        pipeline = build_pipeline(name, feature_cols)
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

        if name == "LinearSVC":
            linear_predictions = preds
        else:
            preds.unpersist()

    train_df.unpersist()
    test_df.unpersist()
    return results, linear_predictions


def run_multi_horizon(df_base, feature_cols: list[str], horizons: list[int]) -> list[dict]:
    """Uji degradasi performa 4 model MLlib pada berbagai horizon eksak t+h.

    ``df_base`` adalah basis fitur pada seluruh baris bersih (belum difilter
    label t+1), sehingga label t+3/t+6/t+24 tidak bias oleh filter tersebut.
    """
    results = []
    for h in sorted(horizons):
        df_h = (
            add_horizon_label(df_base, hours=h)
            .filter(
                F.col("label").isNotNull()
                & F.col("pm25_lag1").isNotNull()
                & F.col("is_unhealthy_t").isNotNull()
            )
            .cache()
        )
        row_count = df_h.count()
        train_df, test_df = time_based_split(df_h, train_ratio=0.8, horizon_hours=h)
        train_df = train_df.cache()
        test_df = test_df.cache()

        for name in ["LinearSVC", "LogisticRegression", "RandomForest", "GBTClassifier"]:
            print(f"\n--- Multi-Horizon t+{h} jam | Model: {name} ---")
            pipeline = build_pipeline(name, feature_cols)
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
    df_clean = None
    df_base = None
    try:
        print(f"Membaca dataset bersih dari: {input_path}")
        df_clean = spark.read.parquet(input_path).cache()
        feature_cols, quality_rows = get_feature_quality(df_clean)
        print(f"Fitur aktif untuk model ({len(feature_cols)}): {feature_cols}")
        write_feature_quality(spark, quality_rows, results_dir, local_mode=args.local)

        base_path = args.base_input or (
            LOCAL_BASE_PARQUET if args.local else HDFS_BASE_PARQUET
        )

        if not args.no_warmup:
            warm_up(df_clean, feature_cols)

        train_full = test_full = None
        if not args.skip_scalability or args.compare:
            train_full, test_full = time_based_split(df_clean, train_ratio=0.8)
            train_full = train_full.cache()
            test_full = test_full.cache()

        experiment_rows = []
        last_predictions = None
        if not args.skip_scalability:
            for frac in sorted(args.fractions):
                print(f"\n--- Menjalankan Uji Skalabilitas: {int(frac * 100)}% ---")
                res, preds = run_experiment(train_full, test_full, feature_cols, frac)
                if last_predictions is not None:
                    last_predictions.unpersist()
                last_predictions = preds
                experiment_rows.append(res)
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
            comp_rows, comp_preds = run_model_comparison(train_full, test_full, feature_cols)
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

            if last_predictions is None:
                last_predictions = comp_preds
            elif comp_preds is not None:
                comp_preds.unpersist()

        if args.horizons:
            print(f"Membaca basis fitur multi-horizon dari: {base_path}")
            try:
                df_base = spark.read.parquet(base_path).cache()
                print(f"Jumlah baris basis fitur (sebelum filter label t+1): {df_base.count()}")
            except Exception as exc:  # pragma: no cover - fallback operasional
                msg = (
                    f"basis fitur {base_path} tidak dapat dibaca ({type(exc).__name__}: {exc}). "
                    "Jalankan ulang src/spark/preprocessing_eda.py untuk membuatnya."
                )
                if not args.allow_clean_fallback:
                    raise SystemExit(
                        f"ERROR: {msg} Atau tambahkan --allow-clean-fallback (hasil tidak sebanding)."
                    )
                print(f"PERINGATAN: {msg} Multi-horizon memakai dataset bersih t+1 (jumlah baris lebih kecil).")
                df_base = df_clean
            h_rows = run_multi_horizon(df_base, feature_cols, args.horizons)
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

        if last_predictions is not None:
            last_predictions.unpersist()
        if train_full is not None:
            train_full.unpersist()
        if test_full is not None:
            test_full.unpersist()
    finally:
        if df_base is not None:
            df_base.unpersist()
        if df_clean is not None:
            df_clean.unpersist()
        spark.stop()


if __name__ == "__main__":
    main()
