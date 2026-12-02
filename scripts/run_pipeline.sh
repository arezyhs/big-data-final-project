#!/usr/bin/env bash
set -euo pipefail

# Mode default: menggunakan HDFS & spark-submit
# Gunakan argumen "--local" untuk pengujian lokal tanpa Hadoop/HDFS:
#   bash scripts/run_pipeline.sh --local

LOCAL_FLAG=""
if [[ "${1:-}" == "--local" ]]; then
  LOCAL_FLAG="--local"
  echo "=== Menjalankan Pipeline dalam MODE LOKAL ==="
  python -m src.spark.preprocessing_eda $LOCAL_FLAG
  python -m src.spark.mllib_pipeline $LOCAL_FLAG
else
  echo "=== Menjalankan Pipeline dalam MODE HDFS + SPARK ==="
  bash scripts/hdfs_upload.sh
  spark-submit --master yarn --deploy-mode client -m src.spark.preprocessing_eda
  spark-submit --master yarn --deploy-mode client -m src.spark.mllib_pipeline
fi
