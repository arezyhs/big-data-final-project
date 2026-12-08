"""Perhitungan Indeks Standar Pencemar Udara (ISPU) dan label kualitas udara.

Modul ini murni Python (tanpa Spark) agar mudah diuji. Pipeline Spark memakai
breakpoint yang sama lewat ekspresi ``when`` di ``feature_engineering.py``.

Referensi breakpoint: ISPU KLHK untuk PM2.5 dan PM10 (rata-rata 24 jam).
Nilai di atas 500 dianggap 500 (kategori Berbahaya).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

# (C_lo, C_hi, I_lo, I_hi)
Breakpoint = Tuple[float, float, float, float]

PM25_BREAKPOINTS: List[Breakpoint] = [
    (0.0, 15.5, 0.0, 50.0),
    (15.6, 55.4, 51.0, 100.0),
    (55.5, 150.4, 101.0, 200.0),
    (150.4, 250.4, 201.0, 300.0),
    (250.4, 500.0, 301.0, 500.0),
]

PM10_BREAKPOINTS: List[Breakpoint] = [
    (0.0, 50.0, 0.0, 50.0),
    (50.0, 150.0, 51.0, 100.0),
    (150.0, 350.0, 101.0, 200.0),
    (350.0, 420.0, 201.0, 300.0),
    (420.0, 500.0, 301.0, 500.0),
]

CATEGORY_LABELS = [
    (50.0, "Baik"),
    (100.0, "Sedang"),
    (200.0, "Tidak Sehat"),
    (300.0, "Sangat Tidak Sehat"),
    (500.0, "Berbahaya"),
]


def subindex(value: Optional[float], breakpoints: List[Breakpoint]) -> Optional[float]:
    """Hitung sub-indeks ISPU untuk satu polutan (linear interpolation)."""
    if value is None:
        return None
    v = max(0.0, float(value))
    if v > breakpoints[-1][1]:
        return 500.0
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if v <= c_hi:
            if c_hi == c_lo:
                return float(i_hi)
            return i_lo + (i_hi - i_lo) * (v - c_lo) / (c_hi - c_lo)
    return 500.0


def pm25_subindex(value: Optional[float]) -> Optional[float]:
    return subindex(value, PM25_BREAKPOINTS)


def pm10_subindex(value: Optional[float]) -> Optional[float]:
    return subindex(value, PM10_BREAKPOINTS)


def ispu_category(index: Optional[float]) -> Optional[str]:
    """Kategori ISPU dari nilai indeks."""
    if index is None:
        return None
    for upper, label in CATEGORY_LABELS:
        if index <= upper:
            return label
    return "Berbahaya"


def compute_ispu(
    pm25: Optional[float], pm10: Optional[float]
) -> Tuple[Optional[float], Optional[str]]:
    """ISPU gabungan = sub-indeks maksimum (polutan dominan)."""
    subs = [s for s in (pm25_subindex(pm25), pm10_subindex(pm10)) if s is not None]
    if not subs:
        return None, None
    index = max(subs)
    return index, ispu_category(index)
