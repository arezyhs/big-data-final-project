"""Tes unit untuk perhitungan ISPU (tanpa Spark)."""

from src.air_quality_index import (
    compute_ispu,
    ispu_category,
    pm10_subindex,
    pm25_subindex,
)


def test_pm25_breakpoints():
    assert pm25_subindex(0.0) == 0.0
    assert pm25_subindex(15.5) == 50.0
    # 35,4 ug/m3 adalah batas Moderate US EPA, tetapi pada breakpoint ISPU
    # nilai ini masih kategori Sedang (bukan tepat 100).
    assert 50.0 < pm25_subindex(35.4) < 100.0
    assert pm25_subindex(55.4) == 100.0
    assert pm25_subindex(55.5) > 100.0
    assert pm25_subindex(150.4) == 200.0
    assert pm25_subindex(500.0) == 500.0
    assert pm25_subindex(800.0) == 500.0
    assert pm25_subindex(None) is None


def test_pm10_breakpoints():
    assert pm10_subindex(50.0) == 50.0
    assert pm10_subindex(150.0) == 100.0
    assert pm10_subindex(350.0) == 200.0
    assert pm10_subindex(500.0) == 500.0


def test_categories():
    assert ispu_category(50.0) == "Baik"
    assert ispu_category(100.0) == "Sedang"
    assert ispu_category(101.0) == "Tidak Sehat"
    assert ispu_category(200.0) == "Tidak Sehat"
    assert ispu_category(201.0) == "Sangat Tidak Sehat"
    assert ispu_category(301.0) == "Berbahaya"
    assert ispu_category(None) is None


def test_dominant_pollutant():
    index, category = compute_ispu(35.4, 150.0)
    # PM10 150 -> ISPU 100; PM2.5 35.4 -> ISPU 100; keduanya sama.
    assert abs(index - 100.0) < 1e-9
    assert category == "Sedang"

    index, category = compute_ispu(56.0, None)
    assert index > 100.0
    assert category == "Tidak Sehat"

    assert compute_ispu(None, None) == (None, None)
