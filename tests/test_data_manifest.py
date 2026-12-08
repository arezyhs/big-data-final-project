"""Tests for OpenAQ snapshot manifest generation."""

import importlib

import pandas as pd


create_manifest = importlib.import_module(
    "src.analysis.09_create_data_manifest"
).create_manifest


def test_manifest_profiles_snapshot_and_hash(tmp_path):
    source = tmp_path / "snapshot.csv"
    pd.DataFrame([
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "location_id": 10,
            "country": "ID",
            "parameter": "pm25",
            "value": 5.0,
            "unit": "µg/m³",
        },
        {
            "timestamp": "2026-01-01T01:00:00Z",
            "location_id": 10,
            "country": "ID",
            "parameter": "pm25",
            "value": 6.0,
            "unit": "µg/m³",
        },
    ]).to_csv(source, index=False, encoding="utf-8")

    manifest = create_manifest(str(source))

    assert manifest["snapshot_file"]["row_count"] == 2
    assert manifest["snapshot_file"]["location_count"] == 1
    assert len(manifest["snapshot_file"]["sha256"]) == 64
    assert manifest["snapshot_file"]["rows_by_parameter"] == {"pm25": 2}
    assert manifest["snapshot_file"]["units_by_parameter"]["pm25"][0]["decoded_value_utf8_replace"] == "µg/m³"
    assert manifest["reproducibility_gaps"]["license_and_original_source_attribution_in_csv"] is False
