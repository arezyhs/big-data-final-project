"""Dashboard sederhana: kondisi data dan evaluasi model t+1."""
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
EVAL = os.path.join(LOCAL_PROCESSED_DIR, "evaluation", "evaluation_detailed.csv")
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
    st.subheader("Pertanyaan utama: apakah ML mengungguli persistence?")
    if not os.path.exists(EVAL):
        st.info("Jalankan src/evaluation/05_evaluate_models.py untuk membuat evaluasi klasifikasi terdahulu.")
        return
    res=pd.read_csv(EVAL)
    res=res[res.horizon_hours==1].copy()
    if res.empty:
        st.warning("Hasil t+1 belum tersedia.")
        return
    columns=["method","accuracy","f1_weighted","precision_tidak_sehat","recall_tidak_sehat","pr_auc"]
    table=res[columns].rename(columns={"method":"Metode","accuracy":"Accuracy","f1_weighted":"F1 weighted","precision_tidak_sehat":"Precision positif","recall_tidak_sehat":"Recall positif","pr_auc":"PR-AUC"})
    st.dataframe(table.style.format({x:"{:.4f}" for x in table.columns[1:]}),hide_index=True,use_container_width=True)
    baseline=res.loc[res.method=="Baseline: Persistence","accuracy"]
    if not baseline.empty:
        ml=res[res.jenis=="model"].accuracy.max()
        st.warning(f"Persistence accuracy {baseline.iloc[0]:.4f}; accuracy ML tertinggi {ml:.4f}. Pada split ini ML tidak mengungguli baseline persistence.")
    st.caption("Data uji didominasi kelas 0. Baca recall/PR-AUC kelas positif, bukan accuracy saja. Persistence meneruskan kelas ISPU saat t ke t+1.")

if __name__ == "__main__":
    main()
