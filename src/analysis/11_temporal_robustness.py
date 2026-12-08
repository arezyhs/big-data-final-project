"""Paired moving-block bootstrap for temporal held-out PM2.5 forecasts."""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from src.config import LOCAL_PROCESSED_DIR


def _metric_from_dates(frame: pd.DataFrame, sampled_dates: np.ndarray, baseline: str) -> float:
    """Compute pooled MAE skill from sampled date clusters with multiplicity."""
    counts = pd.Series(sampled_dates).value_counts()
    date_key = pd.to_datetime(frame["test_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    selected = frame.loc[date_key.isin(counts.index)].copy()
    selected["_date_multiplicity"] = date_key.loc[selected.index].map(counts).astype(float)
    if baseline == "persistence":
        model_sum = (selected["model_abs_error_sum"] * selected["_date_multiplicity"]).sum()
        baseline_sum = (selected["persistence_abs_error_sum"] * selected["_date_multiplicity"]).sum()
        row_count = (selected["test_rows"] * selected["_date_multiplicity"]).sum()
    elif baseline == "diurnal_persistence":
        model_sum = (selected["model_diurnal_abs_error_sum"] * selected["_date_multiplicity"]).sum()
        baseline_sum = (selected["diurnal_abs_error_sum"] * selected["_date_multiplicity"]).sum()
        row_count = (selected["diurnal_test_rows"] * selected["_date_multiplicity"]).sum()
    else:
        raise ValueError(f"Unknown baseline: {baseline}")
    if row_count <= 0 or baseline_sum <= 0:
        return float("nan")
    return float(1.0 - model_sum / baseline_sum)


def moving_block_bootstrap(
    frame: pd.DataFrame,
    baseline: str,
    block_days: int = 7,
    replicates: int = 5000,
    seed: int = 2026,
) -> dict:
    """Resample contiguous date blocks, keeping all stations on a sampled date.

    This preserves cross-station common shocks and short-range serial dependence
    within each date block. It quantifies temporal-block uncertainty conditional
    on the test stations and observed test period; it is not a population-wide CI.
    """
    dates = np.array(sorted(
        pd.to_datetime(frame["test_date"], errors="coerce").dt.strftime("%Y-%m-%d").dropna().unique()
    ), dtype=str)
    if len(dates) < max(block_days * 2, 14):
        raise ValueError(
            f"Need >= {max(block_days * 2, 14)} distinct test dates; got {len(dates)}."
        )
    if block_days < 1 or replicates < 100:
        raise ValueError("block_days must be positive and replicates must be >=100")

    observed = _metric_from_dates(frame, dates, baseline)
    rng = np.random.default_rng(seed)
    n = len(dates)
    n_blocks = int(np.ceil(n / block_days))
    draws = np.empty(replicates, dtype=float)
    for iteration in range(replicates):
        starts = rng.integers(0, n, size=n_blocks)
        sample_idx = np.concatenate([
            (start + np.arange(block_days)) % n for start in starts
        ])[:n]
        draws[iteration] = _metric_from_dates(frame, dates[sample_idx], baseline)
    finite = draws[np.isfinite(draws)]
    if not len(finite):
        raise ValueError(f"No finite bootstrap estimates for {baseline}.")
    return {
        "date_count": int(n),
        "station_count": int(frame["location_id"].nunique()),
        "block_days": int(block_days),
        "bootstrap_replicates": int(replicates),
        "observed_pooled_skill_mae": observed,
        "temporal_block_ci95_low": float(np.quantile(finite, 0.025)),
        "temporal_block_ci95_high": float(np.quantile(finite, 0.975)),
        "bootstrap_positive_fraction": float((finite > 0).mean()),
        "interpretation": "Temporal-block uncertainty conditional on evaluated stations and test dates; not an independent external validation or national-population confidence interval.",
    }


def analyze(frame: pd.DataFrame, block_days: int = 7, replicates: int = 5000) -> pd.DataFrame:
    """Summarize primary late-period and secondary middle-period temporal tests."""
    rows = []
    for split in ("temporal_60_20", "temporal_80_20"):
        for baseline in ("persistence", "diurnal_persistence"):
            group = frame[
                (frame["split"] == split)
                & (frame["model"] == "RandomForestRegressor")
            ].copy()
            gain_rows = "test_rows" if baseline == "persistence" else "diurnal_test_rows"
            group = group[group[gain_rows] > 0]
            if group.empty or group["test_date"].nunique() < max(block_days * 2, 14):
                rows.append({
                    "split": split,
                    "horizon_hours": int(frame.horizon_hours.iloc[0]),
                    "model": "RandomForestRegressor",
                    "baseline": baseline,
                    "status": "insufficient_dates_or_rows",
                    "date_count": int(group.test_date.nunique()) if len(group) else 0,
                })
                continue
            result = moving_block_bootstrap(group, baseline, block_days, replicates)
            rows.append({
                "split": split,
                "horizon_hours": int(frame.horizon_hours.iloc[0]),
                "model": "RandomForestRegressor",
                "baseline": baseline,
                "status": "ok",
                **result,
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=os.path.join(LOCAL_PROCESSED_DIR, "pm25_regression_station_day_metrics.csv"),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(LOCAL_PROCESSED_DIR, "pm25_temporal_robustness_summary.csv"),
    )
    parser.add_argument("--block-days", type=int, default=7)
    parser.add_argument("--replicates", type=int, default=5000)
    args = parser.parse_args()
    source = pd.read_csv(args.input, parse_dates=["test_date"])
    if source.empty:
        raise ValueError("Station-day metric file is empty.")
    results = pd.concat([
        analyze(group, args.block_days, args.replicates)
        for _, group in source.groupby("horizon_hours")
    ], ignore_index=True)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False))
    print(f"Temporal robustness summary: {args.output}")


if __name__ == "__main__":
    main()
