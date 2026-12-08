"""Create a reproducibility manifest for a local OpenAQ raw CSV snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

import pandas as pd

from src.config import DATE_FROM, DATE_TO, LOCAL_RAW_CSV, OPENAQ_BASE_URL


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest without loading the entire file into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision() -> str | None:
    """Return the repository HEAD when git is available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def create_manifest(path: str) -> dict:
    """Profile the long-format source file and record reproducibility metadata."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Raw snapshot not found: {path}. Retrieve it from OpenAQ or set --input."
        )
    # The raw CSV's unit strings use UTF-8 bytes while some higher bytes are
    # invalid UTF-8 elsewhere; replace only invalid sequences so profiling
    # succeeds without mutating ASCII metadata or hiding original unit bytes.
    frame = pd.read_csv(path, encoding="utf-8", encoding_errors="replace", usecols=[
        "timestamp", "location_id", "country", "parameter", "value", "unit"
    ])
    timestamp = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    parameter_rows = {
        str(parameter): int(count)
        for parameter, count in frame["parameter"].value_counts(dropna=False).items()
    }
    parameter_units = {}
    for parameter, group in frame.groupby("parameter", dropna=False):
        name = "null" if pd.isna(parameter) else str(parameter)
        parameter_units[name] = [
            {
                "decoded_value_utf8_replace": str(unit),
                "code_points": [f"U+{ord(character):04X}" for character in str(unit)],
            }
            for unit in sorted(group["unit"].dropna().unique(), key=str)
        ]

    observed_start = timestamp.min()
    observed_end = timestamp.max()
    stat = os.stat(path)
    return {
        "manifest_created_utc": datetime.now(timezone.utc).isoformat(),
        "repository_revision": git_revision(),
        "source": {
            "platform": "OpenAQ API v3",
            "base_url": OPENAQ_BASE_URL,
            "resource": "/v3/sensors/{sensor_id}/hours",
            "resource_semantics": "Hourly mean values returned by OpenAQ.",
            "country_filter": "ID",
            "requested_datetime_from_utc": DATE_FROM,
            "configured_datetime_to_utc": DATE_TO,
            "note": "Configured end date is not evidence that observations through that date were retrieved.",
        },
        "snapshot_file": {
            "path": os.path.abspath(path),
            "size_bytes": int(stat.st_size),
            "sha256": sha256_file(path),
            "row_count": int(len(frame)),
            "location_count": int(frame["location_id"].nunique(dropna=True)),
            "country_values": sorted(str(x) for x in frame["country"].dropna().unique()),
            "observed_timestamp_min_utc": observed_start.isoformat() if pd.notna(observed_start) else None,
            "observed_timestamp_max_utc": observed_end.isoformat() if pd.notna(observed_end) else None,
            "invalid_timestamp_rows": int(timestamp.isna().sum()),
            "duplicate_location_timestamp_parameter_rows": int(
                frame.duplicated(["location_id", "timestamp", "parameter"]).sum()
            ),
            "rows_by_parameter": parameter_rows,
            "units_by_parameter": parameter_units,
            "unit_encoding_note": (
                "The CSV contains UTF-8 unit strings plus invalid byte sequences in other rows; "
                "UTF-8 replacement decoding was used for profiling. Verify source/API unit "
                "metadata and encoding before publication."
            ),
        },
        "reproducibility_gaps": {
            "retrieval_completed_at_utc": None,
            "sensor_provider_owner_instrument_metadata_in_csv": False,
            "license_and_original_source_attribution_in_csv": False,
            "calibration_and_measurement_uncertainty_in_csv": False,
            "action_before_publication": (
                "Resolve sensor/location metadata and each source license/attribution from OpenAQ; "
                "record retrieval time, API request parameters, and source attribution."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=LOCAL_RAW_CSV, help="Raw OpenAQ long-format CSV.")
    parser.add_argument(
        "--output", default="docs/openaq_snapshot_manifest.json", help="Manifest JSON output."
    )
    args = parser.parse_args()
    manifest = create_manifest(args.input)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="\n") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(f"Manifest written: {args.output}")
    print(f"Rows: {manifest['snapshot_file']['row_count']:,}")
    print(f"SHA-256: {manifest['snapshot_file']['sha256']}")


if __name__ == "__main__":
    main()
