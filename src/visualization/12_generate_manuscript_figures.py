"""Generate figures used by the MALCOM manuscript draft."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from src.config import LOCAL_PROCESSED_DIR, PROJECT_ROOT
except ModuleNotFoundError:  # Allow direct execution: python src/visualization/12_*.py
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import LOCAL_PROCESSED_DIR, PROJECT_ROOT


OUTPUT_DIR = Path(PROJECT_ROOT) / "reports" / "manuscript_figures"


def setup() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def workflow() -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.axis("off")
    boxes = [
        ("OpenAQ hourly\ndata", 0.5, 0.88),
        ("Quality control\nand observed flags", 0.5, 0.72),
        ("Feature construction\nand target pairing", 0.5, 0.56),
        ("Time cutoffs\nand horizon embargo", 0.5, 0.40),
        ("Models\nLR and RF", 0.19, 0.18),
        ("Baselines\npersistence", 0.40, 0.18),
        ("Evaluation\nstation and time", 0.61, 0.18),
        ("Uncertainty\nbootstrap", 0.82, 0.18),
    ]
    for label, x, y in boxes:
        ax.text(x, y, label, ha="center", va="center", transform=ax.transAxes,
                bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f5f7fa",
                      "edgecolor": "#4b5563", "linewidth": 0.9})
    for y1, y2 in [(0.82, 0.78), (0.66, 0.62), (0.50, 0.46), (0.34, 0.27)]:
        ax.annotate("", xy=(0.5, y2), xytext=(0.5, y1), xycoords="axes fraction",
                    arrowprops={"arrowstyle": "->", "color": "#6b7280", "lw": 1.0})
    for x in [0.19, 0.40, 0.61, 0.82]:
        ax.annotate("", xy=(x, 0.22), xytext=(0.5, 0.31), xycoords="axes fraction",
                    arrowprops={"arrowstyle": "->", "color": "#6b7280", "lw": 0.9,
                                "connectionstyle": "arc3,rad=0"})
    path = OUTPUT_DIR / "figure1_research_workflow.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def skill_by_horizon() -> Path:
    metrics = pd.read_csv(Path(LOCAL_PROCESSED_DIR) / "pm25_regression_metrics.csv")
    selected = metrics[
        (metrics["model"] == "RandomForestRegressor")
        & metrics["split"].isin(["temporal_60_20", "temporal_80_20"])
    ].copy()
    heldout = metrics[
        (metrics["model"] == "RandomForestRegressor")
        & metrics["split"].str.startswith("unseen_stations_fold_")
    ].groupby("horizon_hours", as_index=False)["skill_mae"].mean()
    heldout["evaluation"] = "Held-out station"
    selected = selected[["split", "horizon_hours", "skill_mae"]].copy()
    selected["evaluation"] = selected["split"].map({
        "temporal_60_20": "Temporal middle",
        "temporal_80_20": "Temporal late",
    })
    selected = selected[["horizon_hours", "skill_mae", "evaluation"]]
    data = pd.concat([heldout, selected], ignore_index=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for label, group in data.groupby("evaluation"):
        group = group.sort_values("horizon_hours")
        ax.plot(group["horizon_hours"], group["skill_mae"] * 100, marker="o", linewidth=2,
                label=label)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([1, 3, 6, 24], ["1", "3", "6", "24"])
    ax.set_xlabel("Forecast horizon (hours)")
    ax.set_ylabel("MAE skill versus persistence (%)")
    ax.axhline(0, color="#64748b", linewidth=0.8)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    path = OUTPUT_DIR / "figure2_mae_skill_by_horizon.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def bootstrap_ci() -> Path:
    summary = pd.read_csv(Path(LOCAL_PROCESSED_DIR) / "pm25_temporal_robustness_summary.csv")
    summary = summary[summary["baseline"].isin(["persistence", "diurnal_persistence"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, split, title in zip(axes, ["temporal_60_20", "temporal_80_20"], ["Temporal middle", "Temporal late"]):
        group = summary[summary["split"] == split].sort_values(["baseline", "horizon_hours"])
        labels = [f"{int(h)}h" for h in group["horizon_hours"]]
        y = np.arange(len(group))
        midpoint = group["observed_pooled_skill_mae"].to_numpy() * 100
        low = midpoint - group["temporal_block_ci95_low"].to_numpy() * 100
        high = group["temporal_block_ci95_high"].to_numpy() * 100 - midpoint
        colors = ["#2563eb" if b == "persistence" else "#f97316" for b in group["baseline"]]
        ax.errorbar(midpoint, y, xerr=[low, high], fmt="none", ecolor="#334155",
                    elinewidth=1.2, capsize=3)
        ax.scatter(midpoint, y, c=colors, s=32, zorder=3)
        ax.set_yticks(y, [f"{h} / {b}" for h, b in zip(labels, group["baseline"].map({"persistence": "P", "diurnal_persistence": "D"}))])
        ax.set_title(title, pad=8)
        ax.set_xlabel("MAE skill (%)")
        ax.axvline(0, color="#64748b", linewidth=0.8)
        ax.grid(True, axis="x", alpha=0.25)
    axes[0].set_ylabel("Horizon / baseline (P = persistence, D = diurnal)")
    path = OUTPUT_DIR / "figure3_temporal_block_bootstrap_ci.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    setup()
    for path in [workflow(), skill_by_horizon(), bootstrap_ci()]:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
