"""Tests for time-block bootstrap robustness analysis."""

import importlib

import numpy as np
import pandas as pd


moving_block_bootstrap = importlib.import_module(
    "src.analysis.11_temporal_robustness"
).moving_block_bootstrap


def test_block_bootstrap_is_reproducible_and_preserves_positive_skill():
    dates = pd.date_range("2025-01-01", periods=35, freq="D").strftime("%Y-%m-%d")
    frame = pd.DataFrame({
        "location_id": np.repeat([1, 2], len(dates)),
        "test_date": np.tile(dates, 2),
        "test_rows": 24,
        "model_abs_error_sum": 10.0,
        "persistence_abs_error_sum": 12.0,
        "diurnal_test_rows": 20,
        "model_diurnal_abs_error_sum": 9.0,
        "diurnal_abs_error_sum": 12.0,
    })
    first = moving_block_bootstrap(frame, "persistence", block_days=7, replicates=500)
    second = moving_block_bootstrap(frame, "persistence", block_days=7, replicates=500)
    assert first["observed_pooled_skill_mae"] == 1 - 10 / 12
    assert first["temporal_block_ci95_low"] > 0
    assert first["temporal_block_ci95_low"] == second["temporal_block_ci95_low"]
    assert first["date_count"] == 35
