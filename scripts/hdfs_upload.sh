#!/usr/bin/env bash
set -euo pipefail

LOCAL_RAW="data/raw/openaq_raw.csv"
HDFS_RAW_DIR="/user/kelompok8/air_quality/raw"

if [ ! -f "$LOCAL_RAW" ]; then
  echo "ERROR: File $LOCAL_RAW belum ada. Jalankan ingestion terlebih dahulu."
  exit 1
fi

echo "Membuat direktori HDFS: $HDFS_RAW_DIR"
hdfs dfs -mkdir -p "$HDFS_RAW_DIR"

echo "Mengunggah $LOCAL_RAW ke HDFS..."
hdfs dfs -put -f "$LOCAL_RAW" "$HDFS_RAW_DIR/"

echo "Verifikasi isi HDFS:"
hdfs dfs -ls "$HDFS_RAW_DIR"
