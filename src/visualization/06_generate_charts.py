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


def plot_scalability(out_dir: str) -> str | None:
    """Skala single-node saja; hasil Spark lama tidak sebanding dan tidak diplot."""
    path = os.path.join(EVAL_DIR, "single_node_scalability.csv")
    if not os.path.exists(path):
        return None
    df_sc = pd.read_csv(path)
    fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
    x = range(len(df_sc))
    labels = [f"{int(p)}%\n({int(n):,} baris)" for p, n in zip(df_sc["scale_pct"], df_sc["rows"])]
    lines = ax1.plot(x, df_sc["accuracy"] * 100, marker="o", color="#16a34a", label="Accuracy (%)")
    lines += ax1.plot(x, df_sc["f1_weighted"] * 100, marker="s", color="#2563eb", label="F1 weighted (%)")
    ax1.set_xticks(list(x), labels)
    ax1.set_ylim(*score_ylim(pd.concat([df_sc["accuracy"], df_sc["f1_weighted"]]) * 100))
    ax1.set_ylabel("Skor (%)")
    ax2 = ax1.twinx()
    bars = ax2.bar(x, df_sc["time_mean_s"], alpha=0.25, color="#f97316", yerr=df_sc["time_std_s"], capsize=4)
    ax2.set_ylabel("Waktu fit + prediksi (detik; rata-rata ± SD)")
    ax1.legend(lines + [bars], [line.get_label() for line in lines] + ["Runtime single-node"], loc="lower center", ncol=3)
    ax1.set_title("LinearSVC scikit-learn: evaluasi pada tiga ukuran sampel", fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig4_scalability_linearsvc.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(out_dir: str) -> str:
    """Grafik inti: baseline persistence dibanding LinearSVC pada t+1."""
    eval_csv = os.path.join(EVAL_DIR, "evaluation_detailed.csv")
    if not os.path.exists(eval_csv):
        return None
    df = pd.read_csv(eval_csv)
    df = df[(df["horizon_hours"] == 1) & df["method"].isin(["Baseline: Persistence", "LinearSVC"])].copy()
    if df.empty:
        return None
    labels = ["Persistence", "LinearSVC"]
    df["display"] = df["method"].replace({"Baseline: Persistence": "Persistence"})
    df = df.set_index("display").reindex(labels).dropna(subset=["accuracy"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, metric, title in [
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "recall_tidak_sehat", "Recall kelas ISPU ≥101"),
    ]:
        bars = ax.bar(df.index, df[metric] * 100, color=["#f59e0b", "#2563eb"][:len(df)])
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 103)
        ax.set_ylabel("Persen")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+1, f"{bar.get_height():.1f}%", ha="center")
    fig.suptitle("Apakah LinearSVC mengungguli baseline persistence?", fontweight="bold")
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


def plot_ablation(out_dir: str) -> str | None:
    """Ablasi fitur dan delta akurasi ML terhadap persistence."""
    path = os.path.join(EVAL_DIR, "ablation.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#f59e0b" if x == "baseline" else "#2563eb" for x in df["jenis"]]
    ax.barh(df["feature_set"], df["accuracy"] * 100, color=colors)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Ablasi Fitur: Model dibanding Persistence", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig7_ablation.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_bootstrap_ci(out_dir: str) -> str | None:
    path = os.path.join(EVAL_DIR, "bootstrap_ci.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = range(len(df))
    mid = df["accuracy"].to_numpy() * 100
    lo = (df["accuracy"] - df["accuracy_ci_low"]).to_numpy() * 100
    hi = (df["accuracy_ci_high"] - df["accuracy"]).to_numpy() * 100
    ax.errorbar(mid, y, xerr=[lo, hi], fmt="o", capsize=4, color="#2563eb")
    ax.set_yticks(list(y), df["model"])
    ax.set_xlabel("Accuracy (%) dengan 95% moving-block CI")
    ax.set_title("Ketidakpastian Evaluasi (blok temporal 24 observasi/lokasi)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig10_bootstrap_ci.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_calibration(out_dir: str) -> str | None:
    """Reliability plot dari probability score; margin classifier bukan probabilitas."""
    path = os.path.join(EVAL_DIR, "calibration.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Kalibrasi sempurna")
    for model in sorted(df["model"].unique()):
        sub = df[df["model"] == model]
        ax.plot(sub["mean_pred"], sub["observed"], marker="o", linewidth=2, label=model)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Probabilitas rata-rata terprediksi", ylabel="Frekuensi positif teramati")
    ax.set_title("Reliability Diagram", fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig9_calibration.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_single_node_crossover(out_dir: str) -> str | None:
    """Runtime single-node vs Spark: visualisasi observasi, tanpa klaim ekstrapolasi."""
    path = os.path.join(EVAL_DIR, "single_node_scalability.csv")
    if not os.path.exists(path) or "spark_time_mean_s" not in pd.read_csv(path).columns:
        return None
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["rows"], df["time_mean_s"], marker="o", linewidth=2, label="Single-node scikit-learn")
    ax.plot(df["rows"], df["spark_time_mean_s"], marker="s", linewidth=2, label="Spark MLlib")
    ax.set_xlabel("Jumlah baris")
    ax.set_ylabel("Waktu fit + prediksi (detik)")
    ax.set_title("Karakterisasi Runtime: Spark vs Single-node", fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig8_runtime_crossover.png")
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
        plot_model_comparison(FIGURES_DIR),
    ]
    for p in generated:
        if p:
            print("Generated:", p)


if __name__ == "__main__":
    main()
