"""Tests for station-weighted robustness summaries."""

import importlib

import pandas as pd


summarize_group = importlib.import_module(
    "src.analysis.08_station_robustness"
).summarize_group


def test_station_summary_reports_weighting_and_leave_one_out():
    frame = pd.DataFrame({
        "gain": [2.0, -1.0, 1.0],
        "rows": [100, 10, 10],
    })

    result = summarize_group(frame, "gain", "rows")

    assert result["station_count"] == 3
    assert result["positive_gain_station_fraction"] == 2 / 3
    assert result["gain_mean_equal_station"] == 2 / 3
    assert result["gain_mean_weighted_by_rows"] == 1.6666666666666667
    assert result["top5_positive_gain_share"] == 1.0
    assert result["leave_one_station_out_gain_min"] == 0
    assert result["leave_one_station_out_gain_max"] > 0


def test_station_summary_returns_null_for_missing_diurnal_baseline():
    frame = pd.DataFrame({"gain": [None, None], "rows": [0, 0]})

    result = summarize_group(frame, "gain", "rows")

    assert result["station_count"] == 0
    assert result["gain_mean_equal_station"] is None
