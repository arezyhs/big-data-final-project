"""Dashboard Ringkas Kualitas Udara Indonesia — Kelompok 8 Big Data."""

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

from src.config import LOCAL_PROCESSED_DIR, THRESHOLD_PM10, THRESHOLD_PM25

st.set_page_config(page_title="Kualitas Udara Indonesia | Kelompok 8", layout="wide")

CLEAN_CSV = os.path.join(LOCAL_PROCESSED_DIR, "air_quality_clean.csv")
COMPARISON_CSV = os.path.join(LOCAL_PROCESSED_DIR, "model_comparison.csv")
HORIZON_CSV = os.path.join(LOCAL_PROCESSED_DIR, "horizon_metrics.csv")

TEAL, BLUE, RED, AMBER = "#14b8a6", "#38bdf8", "#ef4444", "#f59e0b"


def assign_region(name: str) -> str:
    n = str(name).lower()
    if any(k in n for k in ["palembang", "usu"]):
        return "Sumatera"
    if any(k in n for k in ["jakarta", "depok", "bogor", "marunda", "griya tugu", "qoryah", "satyabhakti", "casablanca"]):
        return "Jabodetabek"
    if any(k in n for k in ["yogyakarta", "wedomartani"]):
        return "DIY & Jateng"
    if any(k in n for k in ["bali", "ubud", "tabanan", "canggu", "denpasar", "uluwatu", "kerobokan", "pererenan", "seseh", "bingin", "beraban", "cemagi", "kedungu", "pejeng", "kuwum", "suluban", "umalas", "bumbak", "sibang", "nyanyi", "nyambu", "gangga", "buduk", "drupadi", "pejaten", "balangan", "kaba kaba", "tibubeneng", "abasan", "bindu", "kulat", "pigstone", "namaskar", "padang2", "madas", "pantai", "subak", "uma lambing", "kerambitan", "petemon", "umah gudang", "cactus", "shiva", "fuego", "malaikat", "bekisar", "patung bayi", "cafe laut", "tepi sungai", "community park", "kdg village", "melali", "souphoria", "zest"]):
        return "Bali"
    return "Lainnya"


def style_fig(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=height,
        margin=dict(l=40, r=20, t=45, b=35),
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#1e293b")
    return fig


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["hour_wib"] = (df["hour_utc"].astype(int) + 7) % 24
    df["region"] = df["location_name"].map(assign_region)
    return df


def main():
    if not os.path.exists(CLEAN_CSV):
        st.error(f"Dataset bersih tidak ditemukan di {CLEAN_CSV}.")
        return

    df_all = load_data()
    st.title("Kualitas Udara Indonesia & Prediksi Spark MLlib")
    st.caption(
        "Kelompok 8 — Big Data UNESA | Data OpenAQ v3 (2025–2026) • "
        f"{len(df_all):,} observasi bersih (Time-Based Split)"
    )

    # --- Sidebar Filter ---
    with st.sidebar:
        st.header("Filter Data")
        region = st.selectbox("Region", ["Semua Region"] + sorted(df_all["region"].unique()))
        pool = df_all if region == "Semua Region" else df_all[df_all["region"] == region]
        station_opts = [f"Semua ({pool['location_name'].nunique()} Stasiun)"] + sorted(pool["location_name"].unique())
        station = st.selectbox("Stasiun", station_opts)
        param = st.radio("Parameter", ["pm25", "pm10", "o3"], format_func=lambda x: {"pm25": "PM2.5 (µg/m³)", "pm10": "PM10 (µg/m³)", "o3": "O3 (ppm)"}[x])

    df_view = pool if station.startswith("Semua (") else pool[pool["location_name"] == station]
    p_name, p_unit, p_thresh = {"pm25": ("PM2.5", "µg/m³", THRESHOLD_PM25), "pm10": ("PM10", "µg/m³", THRESHOLD_PM10), "o3": ("O3", "ppm", None)}[param]

    # --- 1. Ringkasan KPI ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observasi Per Jam", f"{len(df_view):,}")
    c2.metric(f"Rata-rata {p_name}", f"{df_view[param].mean():.2f} {p_unit}")
    c3.metric(f"Maksimum {p_name}", f"{df_view[param].max():.1f} {p_unit}")
    c4.metric("Jam Tidak Sehat", f"{df_view['is_unhealthy_t'].mean() * 100:.1f}%")

    # --- 2. Perbandingan Wilayah & Tren Stasiun ---
    st.subheader("1. Kondisi Polusi per Region & Tren Waktu")
    col_l, col_r = st.columns([1, 1.4])

    with col_l:
        reg_df = df_all.groupby("region", as_index=False)["pm25"].mean().sort_values("pm25", ascending=False)
        fig_reg = go.Figure(go.Bar(x=reg_df["region"], y=reg_df["pm25"], marker_color=[RED if v > THRESHOLD_PM25 else TEAL for v in reg_df["pm25"]], text=[f"{v:.1f}" for v in reg_df["pm25"]], textposition="outside"))
        fig_reg.add_hline(y=THRESHOLD_PM25, line_dash="dash", line_color="#e2e8f0")
        fig_reg.update_yaxes(title_text="Rata-rata PM2.5 (µg/m³)", range=[0, reg_df["pm25"].max() * 1.2])
        st.plotly_chart(style_fig(fig_reg, "Rata-Rata PM2.5 per Region (Batas Aman: 35.4)"), use_container_width=True)

    with col_r:
        ts_df = df_view.set_index("timestamp")[param].resample("1D").mean().reset_index() if station.startswith("Semua (") else df_view.sort_values("timestamp")
        fig_ts = go.Figure(go.Scatter(x=ts_df["timestamp"], y=ts_df[param], mode="lines", line=dict(color=BLUE, width=1.8), name=p_name))
        if p_thresh:
            fig_ts.add_hline(y=p_thresh, line_dash="dash", line_color=RED)
        fig_ts.update_yaxes(title_text=f"{p_name} ({p_unit})")
        st.plotly_chart(style_fig(fig_ts, f"Tren {p_name} — {station}"), use_container_width=True)

    # Pola jam harian
    diurnal = df_view.groupby("hour_wib", as_index=False)[param].mean()
    fig_d = go.Figure(go.Scatter(x=diurnal["hour_wib"], y=diurnal[param], mode="lines+markers", line=dict(color=TEAL, width=2.2)))
    fig_d.update_xaxes(dtick=2, title_text="Jam (WIB)")
    fig_d.update_yaxes(title_text=f"Rata-rata {p_name} ({p_unit})")
    st.plotly_chart(style_fig(fig_d, f"Pola Polusi Harian per Jam (WIB) — {station}", height=280), use_container_width=True)

    # --- 3. Hasil Model Spark MLlib ---
    st.subheader("2. Evaluasi Prediksi Kualitas Udara (Spark MLlib)")
    col_m1, col_m2 = st.columns(2)

    with col_m1:
        if os.path.exists(COMPARISON_CSV):
            df_c = pd.read_csv(COMPARISON_CSV)
            fig_c = go.Figure()
            fig_c.add_trace(go.Bar(name="Accuracy (%)", x=df_c["model"], y=(df_c["accuracy"] * 100).round(2), marker_color=TEAL))
            fig_c.add_trace(go.Bar(name="F1-Score (%)", x=df_c["model"], y=(df_c["f1_score"] * 100).round(2), marker_color=BLUE))
            fig_c.update_layout(barmode="group")
            fig_c.update_yaxes(title_text="Skor (%)", range=[84, 93])
            st.plotly_chart(style_fig(fig_c, "Perbandingan 4 Model (Prediksi t+1 Jam)"), use_container_width=True)

    with col_m2:
        if os.path.exists(HORIZON_CSV):
            df_h = pd.read_csv(HORIZON_CSV)
            fig_h = go.Figure()
            for m_name, clr in [("LinearSVC", TEAL), ("LogisticRegression", BLUE), ("RandomForest", AMBER), ("GBTClassifier", RED)]:
                sub = df_h[df_h["model"] == m_name].sort_values("horizon_hours")
                if sub.empty:
                    continue
                fig_h.add_trace(go.Scatter(x=[f"t+{int(h)} jam" for h in sub["horizon_hours"]], y=(sub["accuracy"] * 100).round(2), mode="lines+markers", name=m_name, line=dict(color=clr, width=2.2)))
            fig_h.update_yaxes(title_text="Accuracy (%)", range=[74, 93])
            st.plotly_chart(style_fig(fig_h, "Akurasi Multi-Horizon 4 Model (1, 3, 6, 24 Jam)"), use_container_width=True)


if __name__ == "__main__":
    main()
