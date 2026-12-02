"""Opsional: Penyimpanan & pembacaan ringkasan hasil prediksi ke MongoDB (Panduan 6.D)."""

from __future__ import annotations

from pymongo import MongoClient
from src.config import MONGO_COLLECTION, MONGO_DB, MONGO_URI


def save_predictions_to_mongo(records: list[dict], clear_existing: bool = False) -> int:
    """Simpan daftar dokumen hasil prediksi JSON ke MongoDB dan kembalikan jumlah tersimpan."""
    if not records:
        return 0

    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    try:
        db = client[MONGO_DB]
        col = db[MONGO_COLLECTION]
        if clear_existing:
            col.delete_many({})
        result = col.insert_many(records)
        return len(result.inserted_ids)
    finally:
        client.close()


def read_sample_predictions(limit: int = 5) -> list[dict]:
    """Baca kembali sampel dokumen hasil prediksi dari MongoDB untuk verifikasi."""
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    try:
        col = client[MONGO_DB][MONGO_COLLECTION]
        return list(col.find({}, {"_id": 0}).limit(limit))
    finally:
        client.close()
