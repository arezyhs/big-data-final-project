"""Summarize per-station influence on held-out-location PM2.5 results."""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from src.config import LOCAL_PROCESSED_DIR


def summarize_group(group: pd.DataFrame, gain_col: str, weight_col: str) -> dict:
    """Summarize equal-station and observation-weighted gains plus influence."""
    valid = group.dropna(subset=[gain_col]).copy()
    if valid.empty:
        return {
            "station_count": 0,
            "positive_gain_station_fraction": None,
            "gain_mean_equal_station": None,
            "gain_median_station": None,
            "gain_mean_weighted_by_rows": None,
            "top5_positive_gain_share": None,
            "leave_one_station_out_gain_min": None,
            "leave_one_station_out_gain_max": None,
        }

    gains = valid[gain_col].to_numpy(dtype=float)
    weights = valid[weight_col].to_numpy(dtype=float)
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError(f"Invalid observation weights in {weight_col}.")
    total_weighted_gain = float(np.dot(gains, weights))
    total_positive_gain = float(np.dot(np.maximum(gains, 0), weights))
    positive_contributions = np.sort(np.maximum(gains, 0) * weights)[::-1]
    top5_share = (
        float(positive_contributions[:5].sum() / total_positive_gain)
        if total_positive_gain > 0 else None
    )
    loo = []
    if len(valid) > 1:
        for i in range(len(valid)):
            remaining_weights = weights.sum() - weights[i]
            if remaining_weights > 0:
                loo.append(float((total_weighted_gain - gains[i] * weights[i]) / remaining_weights))

    return {
        "station_count": int(len(valid)),
        "positive_gain_station_fraction": float((gains > 0).mean()),
        "gain_mean_equal_station": float(gains.mean()),
        "gain_median_station": float(np.median(gains)),
        "gain_mean_weighted_by_rows": float(total_weighted_gain / weights.sum()),
        "top5_positive_gain_share": top5_share,
        "leave_one_station_out_gain_min": min(loo) if loo else None,
        "leave_one_station_out_gain_max": max(loo) if loo else None,
    }


def build_summary(station_metrics: pd.DataFrame) -> pd.DataFrame:
    """Create per-horizon/model summaries for unseen-location folds."""
    folds = station_metrics[
        station_metrics["split"].str.startswith("unseen_stations_fold_")
    ].copy()
    if folds.empty:
        raise ValueError("No unseen-station fold metrics found.")

    rows = []
    for (horizon, model), group in folds.groupby(["horizon_hours", "model"]):
        for baseline, gain_col, weight_col in (
            ("persistence", "mae_gain_vs_persistence", "test_rows"),
            ("diurnal_persistence", "mae_gain_vs_diurnal", "diurnal_test_rows"),
        ):
            summary = summarize_group(group, gain_col, weight_col)
            rows.append({
                "horizon_hours": int(horizon),
                "model": model,
                "baseline": baseline,
                **summary,
            })
    return pd.DataFrame(rows).sort_values(["horizon_hours", "model", "baseline"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=os.path.join(LOCAL_PROCESSED_DIR, "pm25_regression_station_metrics.csv"),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(LOCAL_PROCESSED_DIR, "pm25_station_robustness_summary.csv"),
    )
    args = parser.parse_args()
    station_metrics = pd.read_csv(args.input)
    summary = build_summary(station_metrics)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(summary.to_string(index=False))
    print(f"Ringkasan sensitivitas stasiun tersimpan: {args.output}")


if __name__ == "__main__":
    main()
