"""Evaluasi LinearSVC Spark MLlib melawan baseline persistence untuk ISPU t+1.

Melengkapi src/spark/mllib_pipeline.py tanpa mengubahnya. Split waktu, pemilihan fitur
(get_feature_quality), pipeline & hyperparameter (build_pipeline), warm-up, uji skala
(run_experiment), dan label horizon eksak (add_horizon_label) dipakai langsung dari
pipeline utama agar angka bisa dibandingkan.

Contoh pemakaian (di cluster Docker Kelompok 8):
    docker exec kelompok8-spark-master /opt/spark/bin/spark-submit \
        --master spark://kelompok8-spark-master:7077 \
        /app/src/evaluation/05_evaluate_models.py --horizons 1

Tanpa HDFS (membaca CSV bersih lokal):
    spark-submit src/evaluation/05_evaluate_models.py --local --input-csv data/processed/air_quality_clean.csv

Output (data/processed/evaluation/):
    evaluation_detailed.csv   metrik lengkap per horizon & metode (termasuk 2 baseline)
    evaluation_by_region.csv  confusion matrix & metrik per region (data uji didominasi Bali)
    feature_importance.csv    kontribusi fitur per model (horizon t+1)
    scalability_runs.csv      setiap ulangan uji skala LinearSVC
    scalability_summary.csv   rata-rata & standar deviasi per skala
"""

from __future__ import annotations

import argparse
import os
import time

import pandas as pd
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from src.config import (
    HDFS_BASE_PARQUET,
    HDFS_CLEAN_PARQUET,
    HDFS_RESULTS_DIR,
    LOCAL_BASE_CSV,
    LOCAL_BASE_PARQUET,
    LOCAL_PROCESSED_DIR,
)
from src.spark.feature_engineering import add_horizon_label
from src.spark.mllib_pipeline import (
    build_pipeline,
    get_feature_quality,
    run_experiment,
    time_based_split,
    warm_up,
)
from src.regions import assign_region
from src.spark.utils import create_spark_session

EVAL_DIR = os.path.join(LOCAL_PROCESSED_DIR, "evaluation")
MODEL_NAMES = ["LinearSVC"]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluasi LinearSVC vs baseline persistence untuk ISPU t+1.")
    parser.add_argument("--local", action="store_true", help="Jalankan Spark lokal & simpan hasil hanya ke folder lokal.")
    parser.add_argument("--input", default=None, help="Override path Parquet bersih.")
    parser.add_argument("--input-csv", default=None, help="Baca CSV bersih (mis. data/processed/air_quality_clean.csv).")
    parser.add_argument("--base-input", default=None, help="Override path Parquet basis fitur (multi-horizon).")
    parser.add_argument(
        "--base-input-csv",
        default=None,
        help="Baca basis fitur dari CSV. Default bila --input-csv dipakai: data/processed/air_quality_base.csv.",
    )
    parser.add_argument(
        "--allow-clean-fallback",
        action="store_true",
        help="Izinkan multi-horizon memakai dataset bersih t+1 bila basis fitur tidak ada "
        "(jumlah baris lebih kecil & TIDAK sebanding dengan horizon_metrics.csv).",
    )
    parser.add_argument("--horizons", nargs="+", type=int, default=[1], help="Hanya horizon t+1 didukung.")
    parser.add_argument("--skip-models", action="store_true", help="Lewati evaluasi model & baseline.")
    parser.add_argument("--scalability-repeats", type=int, default=0, help="Jumlah ulangan uji skala (0 = lewati).")
    parser.add_argument("--skip-warmup", action="store_true", help="Lewati warm-up untuk menghemat waktu saat evaluasi tambahan.")
    parser.add_argument("--output-dir", default=EVAL_DIR, help="Folder output CSV lokal (default: data/processed/evaluation).")
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.50, 1.00])
    args = parser.parse_args()
    if set(args.horizons) != {1}:
        parser.error("Alur evaluasi utama hanya mendukung --horizons 1")
    return args


def metrics_from_confusion(tn: int, fp: int, fn: int, tp: int) -> dict:
    """Hitung metrik dari confusion matrix. Kelas positif = 1 (Tidak Sehat).

    Metrik 'weighted' dihitung sama seperti MulticlassClassificationEvaluator Spark
    (rata-rata per kelas dibobot jumlah sampel), sehingga cocok dengan angka pipeline utama.
    Catatan: weighted recall selalu sama dengan accuracy secara matematis, karena itu
    yang dilaporkan di sini adalah recall per kelas.
    """
    n = tn + fp + fn + tp

    def safe(a, b):
        return a / b if b else 0.0

    p1, r1 = safe(tp, tp + fp), safe(tp, tp + fn)
    p0, r0 = safe(tn, tn + fn), safe(tn, tn + fp)
    f1_1, f1_0 = safe(2 * p1 * r1, p1 + r1), safe(2 * p0 * r0, p0 + r0)
    w1, w0 = safe(tp + fn, n), safe(tn + fp, n)
    return {
        "accuracy": safe(tp + tn, n),
        "precision_weighted": w0 * p0 + w1 * p1,
        "f1_weighted": w0 * f1_0 + w1 * f1_1,
        "f1_macro": (f1_0 + f1_1) / 2,
        "precision_tidak_sehat": p1,
        "recall_tidak_sehat": r1,
        "f1_tidak_sehat": f1_1,
        "specificity_baik": r0,
    }


def evaluate(preds, score_col: str) -> dict:
    """Confusion matrix + metrik turunan + ROC-AUC & PR-AUC."""
    counts = {
        (int(r["label"]), int(r["prediction"])): r["count"]
        for r in preds.groupBy("label", "prediction").count().collect()
    }
    tn, fp = counts.get((0, 0), 0), counts.get((0, 1), 0)
    fn, tp = counts.get((1, 0), 0), counts.get((1, 1), 0)
    row = {"tn": tn, "fp": fp, "fn": fn, "tp": tp, **metrics_from_confusion(tn, fp, fn, tp)}
    for metric, key in [("areaUnderROC", "roc_auc"), ("areaUnderPR", "pr_auc")]:
        ev = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol=score_col, metricName=metric)
        row[key] = float(ev.evaluate(preds))
    return row


def make_horizon_df(df_clean, df_base, h: int):
    """t+1 memakai dataset bersih (sama dengan model_comparison.csv); horizon lain dibentuk
    dari basis fitur dengan label eksak t+h, persis seperti run_multi_horizon()."""
    if h == 1:
        return df_clean
    return add_horizon_label(df_base, hours=h).filter(
        F.col("label").isNotNull()
        & F.col("pm25_lag1").isNotNull()
        & F.col("status_at_t").isNotNull()
        & F.col("is_unhealthy_t").isNotNull()
    )


def extract_importance(name: str, model, feature_cols: list[str]) -> list[dict]:
    """Feature importance (pohon) atau koefisien (model linear, fitur sudah distandardisasi)."""
    clf = model.stages[-1]
    if hasattr(clf, "featureImportances"):
        values = clf.featureImportances.toArray().tolist()
        kind = "feature_importance"
    else:
        values = clf.coefficients.toArray().tolist()
        kind = "koefisien_terstandar"
    total = sum(abs(v) for v in values) or 1.0
    return [
        {"model": name, "jenis": kind, "feature": f, "nilai": v, "kontribusi_relatif": abs(v) / total}
        for f, v in zip(feature_cols, values)
    ]


def add_region(df):
    """Tambah kolom region (dari nama stasiun, lihat src/regions.py) lewat broadcast join."""
    names = [r["location_name"] for r in df.select("location_name").distinct().collect()]
    mapping = df.sparkSession.createDataFrame(
        [(n, assign_region(n)) for n in names], "location_name string, region string"
    )
    return df.join(F.broadcast(mapping), on="location_name", how="left")


def evaluate_by_region(preds) -> list[dict]:
    """Confusion matrix & metrik per region. Data uji didominasi satu region, sehingga
    metrik gabungan bisa menyembunyikan performa yang jauh berbeda di region lain."""
    counts: dict[str, dict] = {}
    for r in preds.groupBy("region", "label", "prediction").count().collect():
        counts.setdefault(r["region"], {})[(int(r["label"]), int(r["prediction"]))] = r["count"]
    rows = []
    for region, c in sorted(counts.items()):
        tn, fp = c.get((0, 0), 0), c.get((0, 1), 0)
        fn, tp = c.get((1, 0), 0), c.get((1, 1), 0)
        n = tn + fp + fn + tp
        rows.append({
            "region": region,
            "test_rows": n,
            "test_rasio_tidak_sehat": (fn + tp) / n if n else 0.0,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            **metrics_from_confusion(tn, fp, fn, tp),
        })
    return rows


def run_model_evaluation(df_clean, df_base, feature_cols: list[str], horizons: list[int],
                         base_source: str = "basis fitur"):
    rows, importance_rows, region_rows = [], [], []
    for h in [1]:
        df_h = make_horizon_df(df_clean, df_base, h).cache()
        train_df, test_df = time_based_split(df_h, train_ratio=0.8, horizon_hours=h)
        train_df, test_df = train_df.cache(), add_region(test_df).cache()
        model_features = [f for f in feature_cols if f != "pm25_roll24_mean"]
        n_train, n_test = train_df.count(), test_df.count()
        common = {
            "horizon_hours": h,
            # Asal label: t+1 selalu dari dataset bersih; horizon lain harus dari basis fitur.
            "sumber_data": "dataset bersih t+1" if h == 1 else base_source,
            "train_rows": n_train,
            "test_rows": n_test,
            "train_rasio_tidak_sehat": train_df.agg(F.avg("label")).first()[0],
            "test_rasio_tidak_sehat": test_df.agg(F.avg("label")).first()[0],
        }

        # Baseline 1 — Persistence: status jam depan = status jam sekarang (tanpa ML).
        persist = test_df.withColumn("prediction", F.col("status_at_t").cast("double"))
        persist = persist.withColumn("score", F.col("is_unhealthy_t").cast("double"))
        rows.append({**common, "method": "Baseline: Persistence", "jenis": "baseline", "execution_time_s": 0.0,
                     **evaluate(persist, "prediction")})
        region_rows += [{"horizon_hours": h, "method": "Baseline: Persistence", **r}
                        for r in evaluate_by_region(persist)]

        # Baseline 2 — Mayoritas: selalu tebak kelas terbanyak di data latih.
        majority = float(common["train_rasio_tidak_sehat"] >= 0.5)
        major = test_df.withColumn("prediction", F.lit(majority)).withColumn("score", F.lit(majority))
        rows.append({**common, "method": "Baseline: Kelas Mayoritas", "jenis": "baseline", "execution_time_s": 0.0,
                     **evaluate(major, "prediction")})

        for name in MODEL_NAMES:
            print(f"--- Evaluasi t+{h} jam | {name} ---")
            start = time.perf_counter()
            model = build_pipeline(name, model_features).fit(train_df)
            preds = model.transform(test_df).cache()
            preds.count()
            elapsed = round(time.perf_counter() - start, 3)
            # Skor kontinu untuk AUC: probabilitas kelas 1 jika ada, selain itu margin rawPrediction.
            score_src = "probability" if "probability" in preds.columns else "rawPrediction"
            preds = preds.withColumn("score", vector_to_array(score_src)[1])
            row = {**common, "method": name, "jenis": "model", "execution_time_s": elapsed, **evaluate(preds, "score")}
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
            region_rows += [{"horizon_hours": h, "method": name, **r} for r in evaluate_by_region(preds)]
            if h == 1:
                importance_rows += extract_importance(name, model, feature_cols)
            preds.unpersist()

        train_df.unpersist()
        test_df.unpersist()
        df_h.unpersist()

    df_rows = pd.DataFrame(rows)
    # Selisih terhadap baseline persistence pada horizon yang sama: inti pertanyaan "apakah ML membantu?"
    base = df_rows[df_rows["method"] == "Baseline: Persistence"].set_index("horizon_hours")
    for col in ["accuracy", "f1_weighted", "recall_tidak_sehat"]:
        df_rows[f"delta_{col}_vs_persistence"] = df_rows[col] - df_rows["horizon_hours"].map(base[col])

    df_region = pd.DataFrame(region_rows)
    if not df_region.empty:
        base_r = df_region[df_region["method"] == "Baseline: Persistence"].set_index(["horizon_hours", "region"])
        key = pd.MultiIndex.from_frame(df_region[["horizon_hours", "region"]])
        df_region["delta_accuracy_vs_persistence"] = (
            df_region["accuracy"].values - base_r["accuracy"].reindex(key).values
        )
    df_rows["label_definition"] = "ISPU24h_min18_ISPU>=101"
    df_rows["feature_signature"] = ";".join(feature_cols)
    return df_rows, pd.DataFrame(importance_rows), df_region


def run_repeated_scalability(df_clean, feature_cols: list[str], fractions: list[float], repeats: int):
    """Ulangi uji skala LinearSVC (run_experiment dari pipeline utama) agar waktu eksekusi
    bisa dilaporkan sebagai rata-rata ± std. Warm-up JVM dijalankan sekali di awal."""
    warm_up(df_clean, feature_cols)
    train_full, test_full = time_based_split(df_clean, train_ratio=0.8)
    train_full, test_full = train_full.cache(), test_full.cache()

    runs = []
    for rep in range(1, repeats + 1):
        for frac in sorted(fractions):
            res, preds = run_experiment(train_full, test_full, feature_cols, frac)
            preds.unpersist()
            runs.append({"run": rep, **res})
            print(runs[-1])
    train_full.unpersist()
    test_full.unpersist()

    df_runs = pd.DataFrame(runs)
    summary = (
        df_runs.groupby("scale_pct")
        .agg(
            rows=("rows", "first"),
            repeats=("run", "count"),
            time_mean_s=("execution_time_s", "mean"),
            time_std_s=("execution_time_s", "std"),
            time_min_s=("execution_time_s", "min"),
            accuracy=("accuracy", "mean"),
            f1_score=("f1_score", "mean"),
        )
        .reset_index()
    )
    summary["throughput_rows_per_s"] = summary["rows"] / summary["time_mean_s"]
    summary["label_definition"] = "ISPU24h_min18_ISPU>=101"
    summary["feature_signature"] = ";".join(feature_cols)
    return df_runs, summary


def save(spark, df: pd.DataFrame, name: str, to_hdfs: bool, out_dir: str = EVAL_DIR):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.csv")
    df.round(6).to_csv(path, index=False)
    print(f"Tersimpan: {path}")
    if to_hdfs and not df.empty:
        spark.createDataFrame(df).coalesce(1).write.mode("overwrite").option("header", True).csv(
            f"{HDFS_RESULTS_DIR}/evaluation/{name}"
        )


def load_clean(spark, args):
    if args.input_csv:
        df = spark.read.csv(args.input_csv, header=True, inferSchema=True)
        return df.withColumn("timestamp", F.to_timestamp("timestamp"))
    path = args.input or (
        os.path.join(LOCAL_PROCESSED_DIR, "air_quality_clean.parquet") if args.local else HDFS_CLEAN_PARQUET
    )
    return spark.read.parquet(path)


def load_base(spark, args, df_clean):
    """Basis fitur untuk multi-horizon (label t+h dari seluruh baris bersih).

    Dulu kegagalan membaca basis fitur diam-diam diganti dataset bersih t+1, sehingga
    angka t+3/t+6/t+24 tidak sebanding dengan horizon_metrics.csv. Sekarang gagal dengan
    pesan jelas, kecuali --allow-clean-fallback diberikan.
    """
    base_csv = args.base_input_csv or (LOCAL_BASE_CSV if args.input_csv and not args.base_input else None)
    path = base_csv or args.base_input or (LOCAL_BASE_PARQUET if args.local else HDFS_BASE_PARQUET)
    try:
        if base_csv:
            if not os.path.exists(base_csv):
                raise FileNotFoundError(base_csv)
            df = spark.read.csv(base_csv, header=True, inferSchema=True).withColumn(
                "timestamp", F.to_timestamp("timestamp")
            )
        else:
            df = spark.read.parquet(path)
        print(f"Basis fitur multi-horizon: {path}")
        return df, "basis fitur"
    except Exception as exc:
        msg = (
            f"Basis fitur multi-horizon tidak dapat dibaca dari {path} ({type(exc).__name__}: {exc}). "
            "Jalankan ulang src/spark/02_preprocessing_eda.py untuk membuatnya."
        )
        if not args.allow_clean_fallback:
            raise SystemExit(f"ERROR: {msg} Atau tambahkan --allow-clean-fallback (hasil tidak sebanding).")
        print(f"PERINGATAN: {msg} Multi-horizon memakai dataset bersih t+1 (--allow-clean-fallback).")
        return df_clean, "dataset bersih t+1 (fallback)"


def main():
    args = parse_args()
    spark = create_spark_session("Kelompok8-AirQuality-Evaluation", local_mode=args.local)
    to_hdfs = not args.local and not args.input_csv
    try:
        df_clean = load_clean(spark, args).cache()
        feature_cols, _ = get_feature_quality(df_clean)
        feature_cols = [f for f in feature_cols if f != "pm25_roll24_mean"]
        print(f"Baris: {df_clean.count()} | Fitur aktif ({len(feature_cols)}): {feature_cols}")

        if not args.skip_models:
            df_base, base_source = df_clean, "dataset bersih t+1"
            if not args.skip_warmup:
                warm_up(df_clean, feature_cols)
            detailed, importance, by_region = run_model_evaluation(
                df_clean, df_base, feature_cols, args.horizons, base_source
            )
            save(spark, detailed, "evaluation_detailed", to_hdfs, args.output_dir)
            save(spark, importance, "feature_importance", to_hdfs, args.output_dir)
            save(spark, by_region, "evaluation_by_region", to_hdfs, args.output_dir)
            cols = ["horizon_hours", "method", "accuracy", "f1_weighted", "recall_tidak_sehat", "roc_auc",
                    "delta_accuracy_vs_persistence"]
            print("\n=== RINGKASAN EVALUASI ===")
            print(detailed[cols].round(4).to_string(index=False))

        if args.scalability_repeats > 0:
            print("INFO: uji skalabilitas bukan bagian dari alur penelitian utama; lewati.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
