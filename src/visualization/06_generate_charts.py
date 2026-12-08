"""Generator grafik ringkas untuk analisis kualitas udara Kelompok 3."""

from __future__ import annotations

import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    LOCAL_CLEAN_CSV,
    LOCAL_PROCESSED_DIR,
    LOCAL_QUALITY_REPORT,
    LOCAL_RAW_CSV,
    PROJECT_ROOT,
    THRESHOLD_PM25,
)
from src.regions import assign_region, local_hour

FIGURES_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")
EDA_DIR = os.path.join(LOCAL_PROCESSED_DIR, "eda")


def score_ylim(values, pad: float = 1.5) -> tuple[float, float]:
    """Batas sumbu skor (%) dari data, agar grafik tidak terpotong saat angka berubah."""
    lo, hi = float(min(values)), float(max(values))
    return max(0.0, lo - pad), min(100.0, hi + pad)


def setup_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]


def load_raw_param_counts() -> pd.Series:
    """Jumlah baris mentah per parameter.

    openaq_raw.csv tidak di-commit (di-gitignore), jadi di clone baru angka diambil dari
    metrik ``raw_param_*`` di data_quality_report.csv yang ditulis 02_preprocessing_eda.py.
    """
    if os.path.exists(LOCAL_RAW_CSV):
        return pd.read_csv(LOCAL_RAW_CSV, usecols=["parameter"])["parameter"].value_counts()
    if os.path.exists(LOCAL_QUALITY_REPORT):
        report = pd.read_csv(LOCAL_QUALITY_REPORT)
        raw = report[report["metric"].str.startswith("raw_param_")]
        if not raw.empty:
            counts = pd.Series(
                raw["value"].astype(int).values,
                index=raw["metric"].str.removeprefix("raw_param_").values,
            )
            return counts.sort_values(ascending=False)
    raise FileNotFoundError(
        f"{LOCAL_RAW_CSV} tidak ada dan {LOCAL_QUALITY_REPORT} tidak memuat metrik raw_param_*. "
        "Jalankan 01_ingest_openaq.py atau 02_preprocessing_eda.py terlebih dahulu."
    )


def plot_raw_and_label_summary(out_dir: str) -> str:
    """Gambar 1: Distribusi Parameter Mentah & Kelas Label (t+1) dari hasil preprocessing."""
    param_counts = load_raw_param_counts()

    # Baca distribusi label langsung dari dataset bersih agar tidak pernah stale.
    df_clean = pd.read_csv(LOCAL_CLEAN_CSV, usecols=["label"])
    raw_counts = df_clean["label"].value_counts()
    label_counts = pd.Series(
        {
            "Baik/Sedang (0)": int(raw_counts.get(0.0, 0)),
            "Tidak Sehat+ ISPU (1)": int(raw_counts.get(1.0, 0)),
        }
    )
    total_clean = int(label_counts.sum())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    # Subplot 1: Parameter mentah
    colors_p = ["#2563eb", "#0ea5e9", "#14b8a6"]
    bars1 = axes[0].bar(param_counts.index.str.upper(), param_counts.values, color=colors_p[: len(param_counts)])
    axes[0].set_title("Distribusi Parameter Sensor (Data Mentah)", fontweight="bold")
    axes[0].set_ylabel("Jumlah Baris Pengukuran")
    axes[0].set_ylim(0, param_counts.max() * 1.15)
    for bar in bars1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"{int(h):,}", ha="center", va="bottom", fontsize=9)

    # Subplot 2: Distribusi Label t+1
    colors_l = ["#16a34a", "#dc2626"]
    bars2 = axes[1].bar(label_counts.index, label_counts.values, color=colors_l)
    axes[1].set_title(
        f"Distribusi Label Target Horizon t+1 ({total_clean:,} Baris)", fontweight="bold"
    )
    axes[1].set_ylabel("Jumlah Baris Bersih")
    axes[1].set_ylim(0, label_counts.max() * 1.18)
    total = label_counts.sum()
    for bar in bars2:
        h = bar.get_height()
        pct = 100.0 * h / total
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h,
            f"{int(h):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig1_dataset_and_labels.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_eda_spatial(out_dir: str) -> str:
    """Gambar 2: Top 10 Stasiun dengan Rata-rata PM2.5 Tertinggi (Spark SQL EDA 1)."""
    df_sp = pd.read_csv(os.path.join(EDA_DIR, "eda_spatial.csv")).head(10).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9.5, 5))
    bars = ax.barh(df_sp["location_name"], df_sp["avg_pm25"], color="#ef4444", alpha=0.88)
    ax.axvline(THRESHOLD_PM25, color="#1e293b", linestyle="--", linewidth=1.2,
               label=f"Acuan Moderate EPA PM2.5 ({THRESHOLD_PM25} µg/m³)")
    ax.set_title("Top 10 Stasiun dengan Rata-Rata PM2.5 Tertinggi (Spark SQL)", fontweight="bold")
    ax.set_xlabel("Rata-Rata Konsentrasi PM2.5 (µg/m³)")
    ax.set_xlim(0, df_sp["avg_pm25"].max() * 1.15)
    ax.legend(loc="lower right")

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.1f}", va="center", fontsize=8.5)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig2_eda_spatial_top10.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_eda_diurnal(out_dir: str) -> str:
    """Gambar 3: Pola Diurnal Rata-rata PM2.5 per Jam Lokal.

    Dihitung dari dataset bersih hasil Spark (bukan eda_temporal.csv) karena jam lokal
    berbeda per stasiun: stasiun Bali memakai WITA (UTC+8), lainnya WIB (UTC+7).
    eda_temporal.csv sudah teragregasi per jam UTC lintas stasiun sehingga tidak bisa
    dikonversi ke jam lokal. Hanya nilai PM2.5 yang benar-benar terukur yang dihitung.
    """
    cols = ["location_name", "hour_utc", "pm25", "pm25_observed"]
    df = pd.read_csv(LOCAL_CLEAN_CSV, usecols=cols)
    df = df[df["pm25_observed"] == 1.0]
    df["hour_local"] = local_hour(df["hour_utc"].astype(int), df["location_name"].map(assign_region))
    hourly = df.groupby("hour_local", as_index=False)["pm25"].mean().rename(columns={"pm25": "avg_pm25"})
    hourly = hourly.sort_values("hour_local")

    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ax.plot(hourly["hour_local"], hourly["avg_pm25"], marker="o", linewidth=2.2, color="#2563eb")
    ax.fill_between(hourly["hour_local"], hourly["avg_pm25"], alpha=0.12, color="#2563eb")
    ax.set_title("Pola Diurnal Rata-Rata Konsentrasi PM2.5 Berdasarkan Jam Lokal", fontweight="bold")
    ax.set_xlabel("Jam lokal (WIB; WITA untuk stasiun Bali)")
    ax.set_ylabel("Rata-Rata PM2.5 (µg/m³)")
    ax.set_xticks(range(0, 24))
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig3_eda_diurnal_pattern.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    setup_style()
    generated = [
        plot_raw_and_label_summary(FIGURES_DIR),
        plot_eda_spatial(FIGURES_DIR),
        plot_eda_diurnal(FIGURES_DIR),
    ]
    for p in generated:
        if p:
            print("Generated:", p)


if __name__ == "__main__":
    main()
