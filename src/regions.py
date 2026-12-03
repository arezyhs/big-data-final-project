"""Pembagian region & zona waktu lokal stasiun (dipakai dashboard dan generator grafik).

Data OpenAQ tidak menyertakan kota (kolom ``city`` kosong), sehingga region ditentukan dari
nama stasiun. Zona waktu lokal penting untuk pola diurnal: stasiun Bali memakai WITA (UTC+8),
bukan WIB (UTC+7).
"""

from __future__ import annotations

import re

_SUMATERA = ["palembang"]
# "usu" (Universitas Sumatera Utara) dicocokkan sebagai kata utuh agar tidak menangkap
# "Rusunawa Marunda" (Jakarta Utara).
_SUMATERA_WORDS = re.compile(r"\busu\b")
_JABODETABEK = ["jakarta", "depok", "bogor", "marunda", "griya tugu", "qoryah", "satyabhakti", "casablanca"]
_DIY_JATENG = ["yogyakarta", "wedomartani"]
_BALI = [
    "bali", "ubud", "tabanan", "canggu", "denpasar", "uluwatu", "kerobokan", "pererenan", "seseh",
    "bingin", "beraban", "cemagi", "kedungu", "pejeng", "kuwum", "suluban", "umalas", "bumbak",
    "sibang", "nyanyi", "nyambu", "gangga", "buduk", "drupadi", "pejaten", "balangan", "kaba kaba",
    "tibubeneng", "abasan", "bindu", "kulat", "pigstone", "namaskar", "padang2", "madas", "pantai",
    "subak", "uma lambing", "kerambitan", "petemon", "umah gudang", "cactus", "shiva", "fuego",
    "malaikat", "bekisar", "patung bayi", "cafe laut", "tepi sungai", "community park",
    "kdg village", "melali", "souphoria", "zest",
]

# Offset UTC per region. Region yang tidak dikenali diasumsikan WIB (UTC+7).
REGION_UTC_OFFSET = {"Bali": 8}
DEFAULT_UTC_OFFSET = 7


def assign_region(name: str) -> str:
    n = str(name).lower()
    if any(k in n for k in _SUMATERA) or _SUMATERA_WORDS.search(n):
        return "Sumatera"
    if any(k in n for k in _JABODETABEK):
        return "Jabodetabek"
    if any(k in n for k in _DIY_JATENG):
        return "DIY & Jateng"
    if any(k in n for k in _BALI):
        return "Bali"
    return "Lainnya"


def utc_offset_hours(region: str) -> int:
    """Selisih jam lokal terhadap UTC (WIB = 7, WITA = 8)."""
    return REGION_UTC_OFFSET.get(region, DEFAULT_UTC_OFFSET)


def local_hour(hour_utc, region):
    """Jam lokal 0–23 dari jam UTC dan region (menerima skalar atau pandas Series)."""
    if hasattr(region, "map"):
        return (hour_utc + region.map(utc_offset_hours)) % 24
    return (hour_utc + utc_offset_hours(region)) % 24
