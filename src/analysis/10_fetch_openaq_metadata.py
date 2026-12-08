"""Fetch current public OpenAQ location/sensor metadata for a raw snapshot."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone

import pandas as pd
import requests
from dotenv import load_dotenv

from src.config import LOCAL_RAW_CSV, OPENAQ_BASE_URL


def fetch_metadata(raw_csv: str, api_key: str, delay_seconds: float = 1.05) -> dict:
    """Fetch metadata per location and link sensor candidates by parameter.

    The raw export lacks sensor_id, so candidate links are based only on the
    current location sensor catalog and parameter name; they are not asserted
    to be historical one-to-one measurement provenance.
    """
    if not api_key:
        raise ValueError("OPENAQ_API_KEY is required; its value is never written to output.")
    raw = pd.read_csv(raw_csv, encoding="utf-8", encoding_errors="replace",
                      usecols=["location_id", "location_name", "parameter"])
    source = (
        raw.groupby(["location_id", "location_name", "parameter"], dropna=False)
        .size().rename("snapshot_rows").reset_index()
    )
    session = requests.Session()
    session.headers.update({"X-API-Key": api_key})
    locations = []
    errors = []
    try:
        location_ids = sorted(int(x) for x in raw["location_id"].dropna().unique())
        for index, location_id in enumerate(location_ids):
            if index:
                time.sleep(delay_seconds)
            try:
                response = session.get(
                    f"{OPENAQ_BASE_URL}/locations/{location_id}", timeout=30
                )
                if not response.ok:
                    errors.append({"location_id": location_id, "http_status": response.status_code})
                    continue
                result = next(iter(response.json().get("results", [])), None)
                if result is None:
                    errors.append({"location_id": location_id, "error": "empty_results"})
                    continue
                snapshot_rows = source[source.location_id == location_id]
                params = {}
                for row in snapshot_rows.itertuples(index=False):
                    parameter = str(row.parameter)
                    candidates = [
                        sensor for sensor in result.get("sensors", [])
                        if str((sensor.get("parameter") or {}).get("name", "")).lower() == parameter.lower()
                    ]
                    params[parameter] = {
                        "snapshot_rows": int(row.snapshot_rows),
                        "current_sensor_candidates": [
                            {
                                "sensor_id": sensor.get("id"),
                                "sensor_name": sensor.get("name"),
                                "parameter": sensor.get("parameter"),
                                "datetime_first": sensor.get("datetimeFirst"),
                                "datetime_last": sensor.get("datetimeLast"),
                            }
                            for sensor in candidates
                        ],
                        "candidate_count": len(candidates),
                        "historical_sensor_link_status": (
                            "ambiguous_or_unverified" if candidates else "no_current_parameter_sensor"
                        ),
                    }
                locations.append({
                    "location_id": location_id,
                    "snapshot_location_names": sorted(
                        str(x) for x in snapshot_rows.location_name.dropna().unique()
                    ),
                    "openaq_location_name": result.get("name"),
                    "locality": result.get("locality"),
                    "timezone": result.get("timezone"),
                    "coordinates": result.get("coordinates"),
                    "is_monitor": result.get("isMonitor"),
                    "is_mobile": result.get("isMobile"),
                    "provider": result.get("provider"),
                    "owner": result.get("owner"),
                    "instruments": result.get("instruments"),
                    "licenses": result.get("licenses"),
                    "location_datetime_first": result.get("datetimeFirst"),
                    "location_datetime_last": result.get("datetimeLast"),
                    "snapshot_parameters": params,
                })
            except (requests.RequestException, ValueError, KeyError) as exc:
                errors.append({"location_id": location_id, "error": type(exc).__name__})
    finally:
        session.close()

    return {
        "metadata_retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_base_url": OPENAQ_BASE_URL,
        "api_resource": "/v3/locations/{location_id}",
        "queried_location_count": int(raw.location_id.nunique()),
        "successful_location_count": len(locations),
        "failed_location_count": len(errors),
        "provenance_warning": (
            "These are current API metadata retrieved after the measurement snapshot. The raw CSV "
            "does not contain sensor_id, so current sensors are candidates only and cannot establish "
            "which sensor produced each historical row. Current licenses/attribution must be checked "
            "against source terms applicable at measurement/reuse time."
        ),
        "locations": locations,
        "errors": errors,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=LOCAL_RAW_CSV)
    parser.add_argument("--output", default="docs/openaq_location_metadata.json")
    parser.add_argument("--delay", type=float, default=1.05)
    args = parser.parse_args()
    manifest = fetch_metadata(args.input, os.getenv("OPENAQ_API_KEY", ""), args.delay)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="\n") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(
        "Metadata retrieved: "
        f"{manifest['successful_location_count']}/{manifest['queried_location_count']} locations; "
        f"{manifest['failed_location_count']} failed."
    )
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
