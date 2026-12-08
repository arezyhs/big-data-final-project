"""Generator grafik publikasi (300 DPI PNG) dari hasil lokal pipeline Kelompok 8."""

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
EVAL_DIR = os.path.join(LOCAL_PROCESSED_DIR, "evaluation")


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
    metrik ``raw_param_*`` di data_quality_report.csv yang ditulis preprocessing_eda.py.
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
        "Jalankan ingestion atau preprocessing_eda.py terlebih dahulu."
    )


def plot_raw_and_label_summary(out_dir: str) -> str:
    """Gambar 1: Distribusi Parameter Mentah & Kelas Label (t+1) dari hasil preprocessing."""
    param_counts = load_raw_param_counts()

    # Baca distribusi label langsung dari dataset bersih agar tidak pernah stale.
    df_clean = pd.read_csv(LOCAL_CLEAN_CSV, usecols=["label"])
    raw_counts = df_clean["label"].value_counts()
    label_counts = pd.Series(
        {
            "Baik (0)": int(raw_counts.get(0.0, 0)),
            "Tidak Sehat (1)": int(raw_counts.get(1.0, 0)),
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
               label=f"Ambang Batas PM2.5 ({THRESHOLD_PM25} µg/m³)")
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


def plot_scalability(out_dir: str) -> str:
    """Gambar 4: Uji Skalabilitas LinearSVC (25%, 50%, 100%) - Metrik vs Waktu Eksekusi.

    Memakai rata-rata ± std dari uji berulang (scalability_summary.csv) bila tersedia,
    sama dengan tabel di README; satu kali run (scalability_metrics.csv) sebagai cadangan.
    """
    summary_csv = os.path.join(EVAL_DIR, "scalability_summary.csv")
    if os.path.exists(summary_csv):
        df_sc = pd.read_csv(summary_csv).rename(columns={"time_mean_s": "execution_time_s"})
        time_err = df_sc["time_std_s"].fillna(0.0)
        repeats = int(df_sc["repeats"].iloc[0])
        time_label = f"Waktu Eksekusi (s, rata-rata ± std, {repeats} ulangan)"
    else:
        df_sc = pd.read_csv(os.path.join(LOCAL_PROCESSED_DIR, "scalability_metrics.csv"))
        time_err = pd.Series(0.0, index=df_sc.index)
        time_label = "Execution Time (s, 1 kali run)"

    fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
    x_labels = [f"{int(p)}%\n({int(r):,} baris)" for p, r in zip(df_sc["scale_pct"], df_sc["rows"])]
    x = range(len(df_sc))

    l1 = ax1.plot(x, df_sc["accuracy"] * 100, marker="o", linewidth=2.2, color="#16a34a", label="Accuracy (%)")
    l2 = ax1.plot(x, df_sc["f1_score"] * 100, marker="s", linewidth=2.2, color="#2563eb", label="F1-Score (%)")
    ax1.set_ylabel("Skor Evaluasi (%)", fontweight="bold")
    ax1.set_ylim(*score_ylim(pd.concat([df_sc["accuracy"], df_sc["f1_score"]]) * 100))
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(x_labels)

    ax2 = ax1.twinx()
    bars = ax2.bar(x, df_sc["execution_time_s"], width=0.32, alpha=0.25, color="#f97316", label=time_label,
                   yerr=time_err, capsize=4, error_kw={"ecolor": "#c2410c", "alpha": 0.6})
    ax2.set_ylabel("Waktu Eksekusi (detik)", color="#c2410c", fontweight="bold")
    top = (df_sc["execution_time_s"] + time_err).max()
    ax2.set_ylim(0, top * 1.3)

    # Label waktu di dasar batang agar tidak bertabrakan dengan garis skor.
    for i, t in enumerate(df_sc["execution_time_s"]):
        ax2.text(i, top * 0.03, f"{t:.2f}s", ha="center", va="bottom", fontsize=8.5, color="#c2410c",
                 fontweight="bold")

    lines = l1 + l2 + [bars]
    labels = [l.get_label() for l in lines]
    fig.legend(lines, labels, loc="lower center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    ax1.set_title("Uji Skalabilitas LinearSVC pada Spark MLlib (25%, 50%, 100%)", fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig4_scalability_linearsvc.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(out_dir: str) -> str:
    """Gambar 5: Perbandingan 4 Model Spark MLlib (Accuracy, F1-Score, Waktu Eksekusi)."""
    df_mc = pd.read_csv(os.path.join(LOCAL_PROCESSED_DIR, "model_comparison.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Subplot 1: Accuracy & F1-Score
    x = range(len(df_mc))
    w = 0.35
    b1 = axes[0].bar([i - w / 2 for i in x], df_mc["accuracy"] * 100, width=w, color="#2563eb", label="Accuracy (%)")
    b2 = axes[0].bar([i + w / 2 for i in x], df_mc["f1_score"] * 100, width=w, color="#14b8a6", label="F1-Score (%)")
    axes[0].set_title("Perbandingan Performa Klasifikasi (100% Data)", fontweight="bold")
    axes[0].set_ylabel("Skor (%)")
    scores = pd.concat([df_mc["accuracy"], df_mc["f1_score"]]) * 100
    persistence = None
    eval_csv = os.path.join(EVAL_DIR, "evaluation_detailed.csv")
    if os.path.exists(eval_csv):
        df_e = pd.read_csv(eval_csv)
        base = df_e[(df_e["horizon_hours"] == 1) & (df_e["method"] == "Baseline: Persistence")]
        if not base.empty:
            persistence = float(base["accuracy"].iloc[0]) * 100
            scores = pd.concat([scores, pd.Series([persistence])])
    axes[0].set_ylim(*score_ylim(scores))
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(df_mc["model"], rotation=15)
    if persistence is not None:
        axes[0].axhline(persistence, color="#f59e0b", linestyle="--", linewidth=1.3,
                        label=f"Baseline persistence ({persistence:.2f})")
    axes[0].legend(loc="lower right", fontsize=8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    # Subplot 2: Execution Time
    colors_t = ["#2563eb", "#16a34a", "#f59e0b", "#ef4444"]
    b3 = axes[1].bar(df_mc["model"], df_mc["execution_time_s"], color=colors_t[: len(df_mc)])
    axes[1].set_title("Perbandingan Waktu Eksekusi Training + Evaluasi", fontweight="bold")
    axes[1].set_ylabel("Waktu (detik)")
    axes[1].set_ylim(0, df_mc["execution_time_s"].max() * 1.18)
    axes[1].tick_params(axis="x", rotation=15)
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}s", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig5_model_comparison.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_multi_horizon(out_dir: str) -> str | None:
    """Gambar 6: Uji Degradasi Performa Multi-Horizon (t+1, t+3, t+6, t+24 jam)."""
    h_csv = os.path.join(LOCAL_PROCESSED_DIR, "horizon_metrics.csv")
    if not os.path.exists(h_csv):
        return None
    df_h = pd.read_csv(h_csv)

    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    for model_name, color, marker in [
        ("LinearSVC", "#2563eb", "o"),
        ("LogisticRegression", "#16a34a", "^"),
        ("RandomForest", "#f59e0b", "s"),
        ("GBTClassifier", "#dc2626", "D"),
    ]:
        sub = df_h[df_h["model"] == model_name].sort_values("horizon_hours")
        if sub.empty:
            continue
        x_lbl = [f"t+{int(h)} jam" for h in sub["horizon_hours"]]
        y_val = sub["accuracy"] * 100
        ax.plot(x_lbl, y_val, marker=marker, linewidth=2.2, color=color, label=model_name)

    ax.set_title("Perbandingan Akurasi 4 Model pada Multi-Horizon (Time-Based Split)", fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ymin = float((df_h["accuracy"].min() * 100) - 2.0)
    ymax = float((df_h["accuracy"].max() * 100) + 2.0)
    ax.set_ylim(max(0.0, ymin), min(100.0, ymax))
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig6_multi_horizon.png")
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
        plot_scalability(FIGURES_DIR),
        plot_model_comparison(FIGURES_DIR),
        plot_multi_horizon(FIGURES_DIR),
    ]
    for p in generated:
        if p:
            print("Generated:", p)


if __name__ == "__main__":
    main()
