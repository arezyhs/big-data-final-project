"""Dashboard sederhana untuk eksplorasi kondisi data PM2.5."""
from __future__ import annotations
import os
import sys
from pathlib import Path
ROOT_DIR = str(Path(__file__).resolve().parents[2])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.config import LOCAL_PROCESSED_DIR
from src.regions import assign_region, local_hour

CLEAN = os.path.join(LOCAL_PROCESSED_DIR, "air_quality_clean.csv")
st.set_page_config(page_title="Kualitas Udara - Kelompok 3", layout="wide")

@st.cache_data
def load_clean():
    df = pd.read_csv(CLEAN)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["region"] = df["location_name"].map(assign_region)
    df["hour_local"] = local_hour(df["hour_utc"].astype(int), df["region"])
    for c in ["pm25", "pm10", "o3"]:
        flag = f"{c}_observed"
        if flag in df:
            df.loc[df[flag] != 1.0, c] = float("nan")
    return df

def main():
    st.title("Kualitas Udara Indonesia ? Kelompok 3")
    st.caption("Proyek Akhir Big Data UNESA | OpenAQ -> HDFS -> Spark SQL -> Spark MLlib")
    if not os.path.exists(CLEAN):
        st.error(f"CSV hasil preprocessing belum tersedia: {CLEAN}")
        return
    df = load_clean()
    region = st.selectbox("Region", ["Semua"] + sorted(df.region.dropna().unique()))
    view = df if region == "Semua" else df[df.region == region]
    a,b,c = st.columns(3)
    a.metric("Observasi berlabel", f"{len(view):,}")
    b.metric("Kelas ISPU >=101", f"{view.label.mean():.1%}")
    b.caption("Proporsi positif pada lokasi/filter terpilih")
    c.metric("Rerata PM2.5 terukur", f"{view.pm25.mean():.1f} ug/m3" if view.pm25.notna().any() else "-")
    st.subheader("Pola PM2.5 terukur")
    trend = view.groupby("hour_local",as_index=False).pm25.mean().sort_values("hour_local")
    fig=go.Figure(go.Scatter(x=trend.hour_local,y=trend.pm25,mode="lines+markers",name="PM2.5"))
    fig.update_layout(xaxis_title="Jam lokal",yaxis_title="PM2.5 (ug/m3)",template="plotly_white")
    st.plotly_chart(fig,use_container_width=True)
    st.info(
        "Dashboard ini digunakan untuk eksplorasi data PM2.5. Hasil utama penelitian "
        "regression tersedia pada data/processed/pm25_regression_metrics.csv dan "
        "didokumentasikan di README serta manuscript draft."
    )

if __name__ == "__main__":
    main()
