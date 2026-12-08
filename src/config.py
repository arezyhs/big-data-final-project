"""Konfigurasi terpusat untuk pipeline Klasifikasi Kualitas Udara (Kelompok 8)."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- OpenAQ API v3 ---
OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY", "")
OPENAQ_BASE_URL = "https://api.openaq.org/v3"

# Parameter polutan utama sesuai Catatan.md
TARGET_PARAMETERS = ["pm25", "pm10", "no2", "so2", "co", "o3"]

# Cakupan geografis: Indonesia ('ID') sebagai default, ASEAN sebagai fallback skala data
DEFAULT_COUNTRIES = ["ID"]
ASEAN_COUNTRIES = ["ID", "MY", "SG", "TH", "VN", "PH"]

# Rentang waktu data per jam (2025 - 2026)
DATE_FROM = "2025-01-01T00:00:00Z"
DATE_TO = "2026-12-31T23:59:59Z"

# --- Path Lokal & HDFS ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_RAW_CSV = os.path.join(PROJECT_ROOT, "data", "raw", "openaq_raw.csv")
LOCAL_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
LOCAL_CLEAN_CSV = os.path.join(LOCAL_PROCESSED_DIR, "air_quality_clean.csv")
LOCAL_BASE_PARQUET = os.path.join(LOCAL_PROCESSED_DIR, "air_quality_base.parquet")
# Salinan CSV basis fitur multi-horizon, agar evaluasi lokal (--input-csv) tidak bergantung HDFS.
LOCAL_BASE_CSV = os.path.join(LOCAL_PROCESSED_DIR, "air_quality_base.csv")
LOCAL_QUALITY_REPORT = os.path.join(LOCAL_PROCESSED_DIR, "data_quality_report.csv")
LOCAL_EDA_DIR = os.path.join(LOCAL_PROCESSED_DIR, "eda")

HDFS_NAMENODE = os.getenv("HDFS_NAMENODE", "hdfs://localhost:9000")
HDFS_BASE_PATH = os.getenv("HDFS_BASE_PATH", "/user/kelompok8/air_quality")
HDFS_RAW_CSV = f"{HDFS_NAMENODE}{HDFS_BASE_PATH}/raw/openaq_raw.csv"
HDFS_CLEAN_PARQUET = f"{HDFS_NAMENODE}{HDFS_BASE_PATH}/processed/air_quality_clean.parquet"
HDFS_BASE_PARQUET = f"{HDFS_NAMENODE}{HDFS_BASE_PATH}/processed/air_quality_base.parquet"
HDFS_EDA_DIR = f"{HDFS_NAMENODE}{HDFS_BASE_PATH}/eda"
HDFS_RESULTS_DIR = f"{HDFS_NAMENODE}{HDFS_BASE_PATH}/results"
HDFS_QUALITY_DIR = f"{HDFS_NAMENODE}{HDFS_BASE_PATH}/results/quality"

# Fitur polutan hanya dipakai jika benar-benar terukur pada minimal 10% baris.
# Mencegah fitur yang hampir seluruhnya hasil imputasi mendominasi model.
MIN_OBSERVED_COVERAGE = 0.10

# --- Label Kualitas Udara (ISPU KLHK, rata-rata 24 jam) ---
# Label utama memakai kategori ISPU: kelas 1 = "Tidak Sehat" (ISPU >= 101).
# Ambang ini setara PM2.5 >= 55,5 ug/m3 dan/atau PM10 >= 151 ug/m3.
ISPU_TIDAK_SEHAT_MIN = 101.0
ISPU_SEDANG_MIN = 51.0

# Ambang pembanding untuk analisis sensitivitas (bukan label utama):
# - Moderate US EPA: PM2.5 > 35,4 ug/m3 (sering dipakai sebagai early warning)
# - WHO 24h: PM2.5 > 15 ug/m3
THRESHOLD_PM25 = 35.4   # ug/m3 (batas atas Moderate US EPA)
THRESHOLD_PM10 = 50.0   # ug/m3 (batas atas Baik ISPU)
WHO_PM25_24H = 15.0     # ug/m3 (pedoman WHO 24 jam)
SENSITIVITY_PM25_15_5 = 15.5  # breakpoint ISPU pertama, ug/m3
SENSITIVITY_PM25_55_5 = 55.5  # sekitar awal kategori Tidak Sehat, ug/m3

# Imputasi median hanya dari periode latih agar tidak memakai statistik periode uji.
IMPUTE_SCOPE = os.getenv("IMPUTE_SCOPE", "train")

# --- MongoDB (Opsional) ---
# Default untuk skrip yang berjalan di host (mis. dashboard): docker-compose memetakan
# MongoDB ke port 27018. Container Spark memakai MONGO_URI dari docker-compose.yml.
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27018")
MONGO_DB = os.getenv("MONGO_DB", "kelompok8_air_quality")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "predictions")
