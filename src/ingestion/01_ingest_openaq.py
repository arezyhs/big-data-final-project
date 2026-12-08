"""[01] Data Acquisition: ekstraksi data kualitas udara per jam dari OpenAQ API v3."""

import argparse
from datetime import datetime, timezone
import os
import sys
import time
import requests
import pandas as pd

from src.config import (
    ASEAN_COUNTRIES,
    DATE_FROM,
    DATE_TO,
    DEFAULT_COUNTRIES,
    LOCAL_RAW_CSV,
    OPENAQ_API_KEY,
    OPENAQ_BASE_URL,
    TARGET_PARAMETERS,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tarik data pengukuran per jam dari OpenAQ API v3 ke CSV format long."
    )
    parser.add_argument(
        "--countries",
        nargs="+",
        default=DEFAULT_COUNTRIES,
        help="Kode ISO-2 negara (default: ID). Contoh: --countries ID MY SG",
    )
    parser.add_argument(
        "--asean",
        action="store_true",
        help="Gunakan cakupan negara ASEAN (ID, MY, SG, TH, VN, PH).",
    )
    parser.add_argument("--date-from", default=DATE_FROM, help="Waktu mulai ISO-8601 UTC.")
    parser.add_argument("--date-to", default=DATE_TO, help="Waktu akhir ISO-8601 UTC.")
    parser.add_argument("--output", default=LOCAL_RAW_CSV, help="Path file CSV output.")
    parser.add_argument(
        "--max-locations",
        type=int,
        default=0,
        help="Batas jumlah lokasi per negara (0 = tanpa batas, berguna untuk uji coba).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Mulai ulang dari awal dan timpa file output yang ada.",
    )
    return parser.parse_args()


def safe_get(session: requests.Session, url: str, params: dict | None = None) -> dict | None:
    """Lakukan HTTP GET dengan penanganan rate-limit (429), timeout (408/5xx), dan retry."""
    retries = 0
    max_retries = 5
    while True:
        try:
            resp = session.get(url, params=params, timeout=60)
        except requests.exceptions.RequestException as exc:
            if retries < max_retries:
                retries += 1
                wait_sec = 5 * retries
                print(f"[Network/Timeout] {exc}. Retry {retries}/{max_retries} dalam {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            print(f"[Error] Gagal permanen setelah {max_retries} retry: {url}")
            return None

        if resp.status_code in (401, 403):
            # API key salah/tidak berhak: semua request berikutnya pasti gagal juga.
            raise SystemExit(f"ERROR: HTTP {resp.status_code} dari OpenAQ. Periksa OPENAQ_API_KEY.")
        if resp.status_code == 429:
            try:
                reset_sec = int(float(resp.headers.get("x-ratelimit-reset", 60)))
            except ValueError:
                reset_sec = 60
            wait_sec = max(reset_sec, 5)
            print(f"[Rate Limit 429] Menunggu {wait_sec} detik...")
            time.sleep(wait_sec)
            continue
        if resp.status_code in (408, 500, 502, 503, 504):
            if retries < max_retries:
                retries += 1
                wait_sec = 5 * retries
                print(f"[HTTP {resp.status_code}] Retry {retries}/{max_retries} dalam {wait_sec} detik...")
                time.sleep(wait_sec)
                continue
            print(f"[Error] HTTP {resp.status_code} setelah {max_retries} retry: {url}")
            return None
        if resp.status_code >= 400:
            # Mis. 404 untuk satu sensor: catat sebagai gagal, jangan hentikan seluruh ingestion.
            print(f"[Error] HTTP {resp.status_code}: {url}")
            return None

        # Jaga laju di bawah 60 req/menit (akun gratis OpenAQ v3)
        remaining = resp.headers.get("x-ratelimit-remaining")
        if remaining is not None and remaining.isdigit() and int(remaining) <= 2:
            time.sleep(5.0)
        else:
            time.sleep(1.05)
        return resp.json()


def fetch_locations(session: requests.Session, iso_code: str, max_locations: int) -> list[dict]:
    """Ambil daftar stasiun pemantau berdasarkan kode negara ISO-2."""
    locations = []
    page = 1
    while True:
        data = safe_get(
            session,
            f"{OPENAQ_BASE_URL}/locations",
            params={"iso": iso_code, "limit": 100, "page": page},
        )
        if not data:
            break
        results = data.get("results", [])
        if not results:
            break
        locations.extend(results)
        if max_locations > 0 and len(locations) >= max_locations:
            return locations[:max_locations]
        if len(results) < 100:
            break
        page += 1
    return locations


def iter_quarter_ranges(date_from: str, date_to: str) -> list[tuple[str, str]]:
    """Pecah rentang tanggal menjadi potongan 3 bulanan agar tidak terkena 408 deep pagination."""
    start = datetime.fromisoformat(date_from.replace("Z", "+00:00"))
    end = datetime.fromisoformat(date_to.replace("Z", "+00:00"))
    now_utc = datetime.now(timezone.utc)
    if end > now_utc:
        end = now_utc

    ranges = []
    cur = start
    while cur < end:
        # Tambah ~3 bulan (90 hari) per chunk
        nxt_month = cur.month + 3
        nxt_year = cur.year + (nxt_month - 1) // 12
        nxt_month = ((nxt_month - 1) % 12) + 1
        nxt = cur.replace(year=nxt_year, month=nxt_month, day=1, hour=0, minute=0, second=0)
        chunk_end = min(nxt, end)
        ranges.append(
            (
                cur.strftime("%Y-%m-%dT%H:%M:%SZ"),
                chunk_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        )
        cur = chunk_end
    return ranges


def fetch_sensor_hours(
    session: requests.Session, sensor_id: int, date_from: str, date_to: str
) -> tuple[list[dict], bool]:
    """Ambil seluruh data rata-rata per jam untuk satu sensor secara bertahap per kuartal.

    Mengembalikan ``(rows, complete)``. ``complete`` bernilai False jika ada request yang
    gagal permanen (safe_get mengembalikan None), sehingga data sensor ini tidak utuh.
    """
    rows = []
    for chunk_from, chunk_to in iter_quarter_ranges(date_from, date_to):
        page = 1
        while True:
            data = safe_get(
                session,
                f"{OPENAQ_BASE_URL}/sensors/{sensor_id}/hours",
                params={
                    "datetime_from": chunk_from,
                    "datetime_to": chunk_to,
                    "limit": 1000,
                    "page": page,
                },
            )
            if data is None:
                return rows, False
            results = data.get("results", [])
            if not results:
                break
            rows.extend(results)
            if len(results) < 1000:
                break
            page += 1
    return rows, True


def load_done_sensors(checkpoint_path: str) -> set[int]:
    if not os.path.exists(checkpoint_path):
        return set()
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        return {int(line.strip()) for line in f if line.strip().isdigit()}


def mark_sensor_done(checkpoint_path: str, sensor_id: int) -> None:
    with open(checkpoint_path, "a", encoding="utf-8") as f:
        f.write(f"{sensor_id}\n")


def main():
    args = parse_args()
    if not OPENAQ_API_KEY:
        print(
            "ERROR: OPENAQ_API_KEY belum diset. Set di file .env atau environment variable.",
            file=sys.stderr,
        )
        sys.exit(1)

    countries = ASEAN_COUNTRIES if args.asean else args.countries
    output_path = args.output
    checkpoint_path = f"{output_path}.done_sensors.txt"
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    if args.no_resume:
        for path in (output_path, checkpoint_path):
            if os.path.exists(path):
                os.remove(path)

    # Checkpoint dan CSV harus selalu berpasangan. Checkpoint tanpa CSV (mis. di clone baru,
    # karena CSV di-gitignore) dulu membuat semua sensor dilewati dan tidak ada data yang ditulis.
    output_exists = os.path.exists(output_path)
    checkpoint_exists = os.path.exists(checkpoint_path)
    if checkpoint_exists and not output_exists:
        print(
            f"PERINGATAN: checkpoint {checkpoint_path} ada tetapi {output_path} tidak ditemukan. "
            "Checkpoint diabaikan dan semua sensor diambil dari awal."
        )
        os.remove(checkpoint_path)
    elif output_exists and not checkpoint_exists:
        print(
            f"ERROR: {output_path} sudah ada tetapi checkpoint {checkpoint_path} tidak ditemukan, "
            "sehingga sensor yang sudah diambil tidak diketahui (melanjutkan akan menduplikasi data). "
            "Jalankan dengan --no-resume untuk mengambil ulang dari awal, atau pindahkan file CSV tersebut.",
            file=sys.stderr,
        )
        sys.exit(1)

    done_sensors = load_done_sensors(checkpoint_path)
    first_write = not os.path.exists(output_path)
    target_set = set(TARGET_PARAMETERS)
    total_rows = 0
    failed_sensors: list[int] = []

    session = requests.Session()
    session.headers.update({"X-API-Key": OPENAQ_API_KEY})

    try:
        for iso in countries:
            print(f"\n=== Mengambil daftar stasiun: {iso} ===")
            locations = fetch_locations(session, iso, args.max_locations)
            print(f"Ditemukan {len(locations)} lokasi di {iso}.")

            for loc in locations:
                loc_id = loc.get("id")
                loc_name = loc.get("name") or ""
                city = loc.get("locality") or ""

                for sensor in loc.get("sensors", []):
                    param_info = sensor.get("parameter") or {}
                    param_name = (param_info.get("name") or "").lower()
                    if param_name not in target_set:
                        continue

                    sensor_id = sensor.get("id")
                    if sensor_id in done_sensors:
                        continue

                    unit = param_info.get("units") or ""
                    print(f"  -> Sensor {sensor_id} ({param_name}) @ {loc_name}")

                    hours, complete = fetch_sensor_hours(session, sensor_id, args.date_from, args.date_to)
                    if not complete:
                        # Jangan tulis data parsial & jangan tandai selesai: saat resume, sensor ini
                        # diambil ulang dari awal (menulis data parsial akan menimbulkan duplikat).
                        failed_sensors.append(sensor_id)
                        print(f"     [GAGAL] Sensor {sensor_id} tidak lengkap, akan diulang saat resume.")
                        continue

                    records = []
                    for item in hours:
                        period = item.get("period") or {}
                        ts = (period.get("datetimeTo") or {}).get("utc") or (
                            period.get("datetimeFrom") or {}
                        ).get("utc")
                        val = item.get("value")
                        if ts is not None and val is not None:
                            records.append(
                                {
                                    "timestamp": ts,
                                    "location_id": loc_id,
                                    "location_name": loc_name,
                                    "city": city,
                                    "country": iso,
                                    "parameter": param_name,
                                    "value": val,
                                    "unit": unit,
                                }
                            )

                    if records:
                        # Batas antar-kuartal bisa terambil di dua potongan; satu sensor hanya
                        # punya satu nilai per jam.
                        df = pd.DataFrame(records).drop_duplicates(subset=["timestamp"])
                        df.to_csv(output_path, mode="a", header=first_write, index=False)
                        first_write = False
                        total_rows += len(df)
                        print(f"     +{len(df)} baris (sesi ini: {total_rows})")

                    mark_sensor_done(checkpoint_path, sensor_id)
                    done_sensors.add(sensor_id)
    finally:
        session.close()

    print(f"\nSelesai. Total baris baru tersimpan: {total_rows} -> {output_path}")
    if failed_sensors:
        print(
            f"PERINGATAN: {len(failed_sensors)} sensor gagal diambil lengkap {failed_sensors}. "
            "Jalankan ulang perintah yang sama (tanpa --no-resume) untuk mencobanya lagi.",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
