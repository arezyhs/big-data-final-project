"""Dashboard Pemantauan & Klasifikasi Kualitas Udara Indonesia — Kelompok 8."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parents[2])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.config import (
    LOCAL_PROCESSED_DIR,
    MONGO_COLLECTION,
    MONGO_DB,
    THRESHOLD_PM10,
    THRESHOLD_PM25,
)

st.set_page_config(
    page_title="Pemantauan Kualitas Udara Indonesia | Kelompok 8",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #0b1120; color: #e2e8f0; }
      section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1e293b;
      }
      .hdr-tag {
        display: inline-block;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #2dd4bf;
        background: rgba(20, 184, 166, 0.14);
        border: 1px solid rgba(45, 212, 191, 0.3);
        padding: 3px 10px;
        border-radius: 4px;
        margin-bottom: 6px;
      }
      .hdr-title {
        font-size: 26px;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 4px 0;
        line-height: 1.25;
      }
      .hdr-sub {
        font-size: 13.5px;
        color: #94a3b8;
        margin-bottom: 18px;
      }
      .kpi-card {
        background: #111827;
        border: 1px solid #1e293b;
        border-left: 4px solid #14b8a6;
        border-radius: 6px;
        padding: 14px 16px;
      }
      .kpi-card.warn { border-left-color: #ef4444; }
      .kpi-card.info { border-left-color: #38bdf8; }
      .kpi-label {
        font-size: 11.5px;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
      }
      .kpi-val {
        font-size: 24px;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
        font-variant-numeric: tabular-nums;
      }
      .kpi-note { font-size: 11.5px; color: #64748b; margin-top: 2px; }
      .tbl-wrap {
        max-height: 340px;
        overflow: auto;
        border: 1px solid #1e293b;
        border-radius: 6px;
        background: #111827;
      }
      table.clean-tbl {
        width: 100%;
        border-collapse: collapse;
        font-size: 12.5px;
        font-variant-numeric: tabular-nums;
      }
      table.clean-tbl thead th {
        position: sticky;
        top: 0;
        background: #1e293b;
        color: #f1f5f9;
        text-align: left;
        padding: 8px 10px;
        border-bottom: 1px solid #334155;
        white-space: nowrap;
      }
      table.clean-tbl tbody td {
        padding: 7px 10px;
        border-bottom: 1px solid #1e293b;
        color: #cbd5e1;
        white-space: nowrap;
      }
      table.clean-tbl tbody tr:hover td {
        background: #172033;
      }
      .chart-note {
        font-size: 12.5px;
        color: #94a3b8;
        background: #0f172a;
        border-left: 3px solid #334155;
        padding: 8px 12px;
        margin: -6px 0 14px 0;
        border-radius: 0 4px 4px 0;
        line-height: 1.45;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

CLEAN_CSV = os.path.join(LOCAL_PROCESSED_DIR, "air_quality_clean.csv")
EDA_DIR = os.path.join(LOCAL_PROCESSED_DIR, "eda")
SCALABILITY_CSV = os.path.join(LOCAL_PROCESSED_DIR, "scalability_metrics.csv")
COMPARISON_CSV = os.path.join(LOCAL_PROCESSED_DIR, "model_comparison.csv")

PALETTE = {
    "teal": "#14b8a6",
    "blue": "#38bdf8",
    "red": "#ef4444",
    "amber": "#f59e0b",
    "slate": "#94a3b8",
    "grid": "#1e293b",
}


def style_fig(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#f1f5f9")),
        template="plotly_dark",
        height=height,
        margin=dict(l=40, r=24, t=48, b=36),
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(family="Segoe UI, Arial, sans-serif", color="#cbd5e1", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#334155")
    fig.update_yaxes(gridcolor=PALETTE["grid"], linecolor="#334155")
    return fig


def render_table(df: pd.DataFrame, max_height: int = 340) -> None:
    """Render tabel HTML gelap yang bersih dan bebas dari error serialisasi Arrow."""
    disp = df.copy()
    for col in disp.columns:
        if isinstance(disp[col].dtype, pd.DatetimeTZDtype):
            disp[col] = disp[col].dt.strftime("%Y-%m-%d %H:%M UTC")
        elif pd.api.types.is_float_dtype(disp[col]):
            disp[col] = disp[col].map(lambda v: f"{v:.4g}" if pd.notna(v) else "-")
        else:
            disp[col] = disp[col].fillna("-").astype(str).map(html.escape)
    html_tbl = disp.to_html(index=False, classes="clean-tbl", escape=False)
    st.markdown(f'<div class="tbl-wrap" style="max-height:{max_height}px">{html_tbl}</div>', unsafe_allow_html=True)


@st.cache_data
def load_clean_data() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["hour_wib"] = (df["hour_utc"].astype(int) + 7) % 24
    df["status_label"] = df["label"].map({0.0: "Baik", 1.0: "Tidak Sehat"})
    return df


@st.cache_data
def load_csv(path: str) -> pd.DataFrame | None:
    return pd.read_csv(path) if os.path.exists(path) else None


def kpi_box(label: str, value: str, note: str, variant: str = "") -> str:
    cls = f"kpi-card {variant}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-note">{note}</div>'
        f"</div>"
    )


def chart_note(text: str) -> None:
    """Tampilkan keterangan singkat apa yang ditunjukkan grafik dan cara membacanya."""
    st.markdown(f'<div class="chart-note">{text}</div>', unsafe_allow_html=True)


def main():
    st.markdown('<div class="hdr-tag">Kelompok 8 • S1 Informatika UNESA</div>', unsafe_allow_html=True)
    st.markdown('<div class="hdr-title">Analisis &amp; Klasifikasi Kualitas Udara Indonesia</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hdr-sub">Data sensor per jam OpenAQ v3 (2025–2026) • Pemrosesan terdistribusi Hadoop HDFS &amp; Spark MLlib</div>',
        unsafe_allow_html=True,
    )

    if not os.path.exists(CLEAN_CSV):
        st.error(f"Dataset bersih tidak ditemukan di {CLEAN_CSV}.")
        return

    df_all = load_clean_data()
    df_spatial = load_csv(os.path.join(EDA_DIR, "eda_spatial.csv"))
    df_extreme = load_csv(os.path.join(EDA_DIR, "eda_extreme.csv"))
    df_scale = load_csv(SCALABILITY_CSV)
    df_comp = load_csv(COMPARISON_CSV)

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("### Filter Pemantauan")
        stations = sorted(df_all["location_name"].dropna().unique().tolist())
        selected_station = st.selectbox(
            "Wilayah / Stasiun",
            options=["Seluruh Indonesia (83 Stasiun)"] + stations,
            index=0,
        )
        param_choice = st.radio(
            "Parameter Polutan",
            options=["pm25", "pm10", "o3"],
            format_func=lambda x: {"pm25": "PM2.5 (µg/m³)", "pm10": "PM10 (µg/m³)", "o3": "O3 (ppm)"}[x],
        )
        min_date = df_all["timestamp"].min().date()
        max_date = df_all["timestamp"].max().date()
        date_range = st.date_input("Rentang Tanggal", value=(min_date, max_date), min_value=min_date, max_value=max_date)

        st.divider()
        st.caption("Ambang batas label tidak sehat (t+1): PM2.5 > 35.4 µg/m³ atau PM10 > 50.0 µg/m³.")

    df_filtered = df_all.copy()
    is_national = selected_station == "Seluruh Indonesia (83 Stasiun)"
    if not is_national:
        df_filtered = df_filtered[df_filtered["location_name"] == selected_station]

    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_d, end_d = date_range
        df_filtered = df_filtered[
            (df_filtered["timestamp"].dt.date >= start_d)
            & (df_filtered["timestamp"].dt.date <= end_d)
        ]

    # --- KPI Row ---
    total_rows = len(df_filtered)
    avg_pm25 = df_filtered["pm25"].mean() if total_rows else 0.0
    max_pm25 = df_filtered["pm25"].max() if total_rows else 0.0
    unhealthy_pct = (df_filtered["is_unhealthy_t"].mean() * 100.0) if total_rows else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_box("Observasi Per Jam", f"{total_rows:,}", selected_station, "info"), unsafe_allow_html=True)
    c2.markdown(
        kpi_box("Rata-rata PM2.5", f"{avg_pm25:.2f} µg/m³", f"Baku mutu: ≤ {THRESHOLD_PM25}", "warn" if avg_pm25 > THRESHOLD_PM25 else ""),
        unsafe_allow_html=True,
    )
    c3.markdown(kpi_box("Puncak PM2.5", f"{max_pm25:.1f} µg/m³", "Konsentrasi tertinggi tercatat", "info"), unsafe_allow_html=True)
    c4.markdown(
        kpi_box("Proporsi Tidak Sehat", f"{unhealthy_pct:.1f}%", "Jam melebihi ambang batas", "warn" if unhealthy_pct >= 50 else ""),
        unsafe_allow_html=True,
    )

    st.write("")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Pemantauan Wilayah", "Peringkat Stasiun (Spark SQL)", "Evaluasi Model (MLlib)", "Data & Basis Data"]
    )

    # ==================== TAB 1: PEMANTAUAN WILAYAH ====================
    with tab1:
        if total_rows == 0:
            st.warning("Tidak ada data pada rentang tanggal yang dipilih.")
        else:
            if is_national:
                ts_df = df_filtered.set_index("timestamp")[param_choice].resample("1D").mean().reset_index()
                ts_title = f"Rata-Rata Harian {param_choice.upper()} — Agregat Nasional"
            else:
                ts_df = df_filtered.sort_values("timestamp")[["timestamp", param_choice]]
                ts_title = f"Deret Waktu Per Jam {param_choice.upper()} — {selected_station}"

            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Scatter(
                    x=ts_df["timestamp"],
                    y=ts_df[param_choice],
                    mode="lines",
                    name=param_choice.upper(),
                    line=dict(color=PALETTE["blue"], width=1.8),
                )
            )
            if param_choice == "pm25":
                fig_ts.add_hline(y=THRESHOLD_PM25, line_dash="dash", line_color=PALETTE["red"], annotation_text=f"Batas {THRESHOLD_PM25}")
            elif param_choice == "pm10":
                fig_ts.add_hline(y=THRESHOLD_PM10, line_dash="dash", line_color=PALETTE["red"], annotation_text=f"Batas {THRESHOLD_PM10}")
            st.plotly_chart(style_fig(fig_ts, ts_title, height=370), use_container_width=True)
            chart_note(
                "<b>Cara membaca:</b> Garis biru menunjukkan konsentrasi polutan sepanjang waktu. "
                "Titik yang melewati <b>garis putus-putus merah</b> menandakan kualitas udara pada jam/hari tersebut melebihi baku mutu (status <i>Tidak Sehat</i>)."
            )

            col_a, col_b = st.columns([3, 2])
            with col_a:
                diurnal = df_filtered.groupby("hour_wib", as_index=False)["pm25"].mean()
                fig_diurnal = go.Figure(
                    go.Scatter(
                        x=diurnal["hour_wib"],
                        y=diurnal["pm25"],
                        mode="lines+markers",
                        fill="tozeroy",
                        fillcolor="rgba(20, 184, 166, 0.14)",
                        line=dict(color=PALETTE["teal"], width=2.2),
                        name="Rata-rata PM2.5",
                        hovertemplate="Jam %{x:02d}:00 WIB<br>Rata-rata PM2.5: %{y:.2f} µg/m³<extra></extra>",
                    )
                )
                fig_diurnal.update_xaxes(dtick=2, title_text="Jam (WIB)")
                fig_diurnal.update_yaxes(title_text="PM2.5 (µg/m³)")
                st.plotly_chart(style_fig(fig_diurnal, f"Pola Diurnal Harian (Rata-Rata per Jam) — {selected_station}", height=340), use_container_width=True)
                chart_note(
                    "<b>Maksud grafik:</b> Menggabungkan seluruh hari untuk melihat <b>jam berapa polusi paling tinggi</b> dalam siklus 24 jam (WIB), "
                    "misalnya puncak pada pagi atau malam hari saat akumulasi asap/lalu lintas."
                )

            with col_b:
                cnt = df_filtered["status_label"].value_counts()
                fig_bar_lbl = go.Figure(
                    go.Bar(
                        x=cnt.index.tolist(),
                        y=cnt.values.tolist(),
                        marker_color=[PALETTE["teal"] if k == "Baik" else PALETTE["red"] for k in cnt.index],
                        text=[f"{v:,}" for v in cnt.values],
                        textposition="auto",
                        hovertemplate="Status %{x}<br>Jumlah: %{y:,} jam<extra></extra>",
                    )
                )
                fig_bar_lbl.update_yaxes(title_text="Jumlah Jam Observasi")
                st.plotly_chart(style_fig(fig_bar_lbl, "Proporsi Target Prediksi 1 Jam ke Depan (t+1)", height=340), use_container_width=True)
                chart_note(
                    "<b>Maksud grafik:</b> Perbandingan jumlah jam berstatus <i>Baik</i> vs <i>Tidak Sehat</i> pada 1 jam berikutnya (<i>t+1</i>) yang menjadi target klasifikasi model ML."
                )

    # ==================== TAB 2: PERINGKAT STASIUN (SPARK SQL) ====================
    with tab2:
        if df_spatial is not None and df_extreme is not None:
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                top10_sp = df_spatial.head(10).iloc[::-1]
                fig_sp = go.Figure(
                    go.Bar(
                        x=top10_sp["avg_pm25"],
                        y=top10_sp["location_name"],
                        orientation="h",
                        marker_color=PALETTE["red"],
                        text=[f"{v:.1f}" for v in top10_sp["avg_pm25"]],
                        textposition="outside",
                        customdata=top10_sp[["total_hours", "max_pm25"]].values,
                        hovertemplate="<b>%{y}</b><br>Rata-rata PM2.5: %{x:.2f} µg/m³<br>Maksimum: %{customdata[1]:.1f} µg/m³<br>Total rekaman: %{customdata[0]:,} jam<extra></extra>",
                    )
                )
                fig_sp.add_vline(x=THRESHOLD_PM25, line_dash="dash", line_color="#e2e8f0")
                fig_sp.update_xaxes(title_text="Rata-Rata PM2.5 (µg/m³)", range=[0, top10_sp["avg_pm25"].max() * 1.15])
                st.plotly_chart(style_fig(fig_sp, "10 Stasiun dengan Rata-Rata PM2.5 Tertinggi", height=420), use_container_width=True)
                chart_note(
                    "<b>Maksud grafik:</b> Menunjukkan tingkat <b>keparahan rata-rata polusi</b> di tiap stasiun sepanjang periode aktifnya. "
                    "Garis putus-putus adalah batas aman PM2.5 (35.4 µg/m³)."
                )

            with col_s2:
                top10_ex = df_extreme.head(10).iloc[::-1]
                fig_ex = go.Figure(
                    go.Bar(
                        x=top10_ex["unhealthy_pct"],
                        y=top10_ex["location_name"],
                        orientation="h",
                        marker_color=PALETTE["amber"],
                        text=[f"{v:.1f}%" for v in top10_ex["unhealthy_pct"]],
                        textposition="outside",
                        customdata=top10_ex[["unhealthy_hours", "total_hours"]].values,
                        hovertemplate="<b>%{y}</b><br>Proporsi Tidak Sehat: %{x:.2f}%<br>(%{customdata[0]:,} dari %{customdata[1]:,} total jam tercatat)<extra></extra>",
                    )
                )
                fig_ex.update_xaxes(title_text="% dari Total Jam Aktif Stasiun", range=[0, 115])
                st.plotly_chart(style_fig(fig_ex, "10 Stasiun Paling Sering Tidak Sehat (% Total Jam Aktif)", height=420), use_container_width=True)
                chart_note(
                    "<b>Maksud grafik:</b> Bukan persentase dari 24 jam sehari, melainkan <b>proporsi dari seluruh jam sensor aktif</b> yang melampaui baku mutu. "
                    "Contoh: 95% artinya ~1.306 dari 1.374 jam pengamatan stasiun tersebut berstatus <i>Tidak Sehat</i>."
                )

            st.markdown("#### Tabel Ringkasan Spasial (Output Spark SQL)")
            render_table(df_spatial, max_height=320)

    # ==================== TAB 3: EVALUASI MODEL (MLLIB) ====================
    with tab3:
        if df_scale is not None:
            fig_scale = make_subplots(specs=[[{"secondary_y": True}]])
            x_lbl = [f"{int(p)}% ({int(r):,} baris)" for p, r in zip(df_scale["scale_pct"], df_scale["rows"])]
            fig_scale.add_trace(
                go.Scatter(x=x_lbl, y=df_scale["accuracy"] * 100, name="Accuracy (%)", mode="lines+markers", line=dict(color=PALETTE["teal"], width=2.4)),
                secondary_y=False,
            )
            fig_scale.add_trace(
                go.Scatter(x=x_lbl, y=df_scale["f1_score"] * 100, name="F1-Score (%)", mode="lines+markers", line=dict(color=PALETTE["blue"], width=2.4)),
                secondary_y=False,
            )
            fig_scale.add_trace(
                go.Bar(x=x_lbl, y=df_scale["execution_time_s"], name="Waktu Eksekusi (s)", marker_color="#475569", opacity=0.65),
                secondary_y=True,
            )
            fig_scale.update_yaxes(title_text="Skor (%)", range=[85, 92], secondary_y=False)
            fig_scale.update_yaxes(title_text="Waktu (detik)", secondary_y=True)
            st.plotly_chart(style_fig(fig_scale, "Uji Skalabilitas LinearSVC (25%, 50%, 100% Dataset)", height=380), use_container_width=True)
            chart_note(
                "<b>Maksud grafik:</b> Menguji apakah <b>LinearSVC</b> tetap stabil saat volume data dilipatgandakan (44 ribu → 175 ribu baris). "
                "Garis Accuracy &amp; F1-Score bertahan stabil di ~88.4%, sementara waktu eksekusi pada 50% &amp; 100% lebih cepat (6.5s &amp; 4.6s) setelah <i>JVM/cache warmup</i> pada tahap 25%."
            )
            render_table(df_scale, max_height=200)

        if df_comp is not None:
            st.divider()
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                fig_m = go.Figure()
                bar_colors = [PALETTE["teal"], PALETTE["blue"], PALETTE["slate"], PALETTE["amber"]]
                for idx, (m_col, m_lbl) in enumerate(
                    [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1-Score")]
                ):
                    fig_m.add_trace(
                        go.Bar(
                            name=m_lbl,
                            x=df_comp["model"].tolist(),
                            y=(df_comp[m_col] * 100).round(2).tolist(),
                            marker_color=bar_colors[idx],
                        )
                    )
                fig_m.update_layout(barmode="group")
                fig_m.update_yaxes(title_text="Skor (%)", range=[84, 93])
                st.plotly_chart(style_fig(fig_m, "Perbandingan Metrik 4 Model Spark MLlib", height=360), use_container_width=True)
                chart_note(
                    "<b>Maksud grafik:</b> Model non-linear (<i>GBTClassifier</i> 90.14% &amp; <i>RandomForest</i> 90.10%) unggul ~1.7% dibanding model linear (<i>LinearSVC</i> 88.43%) karena mampu menangkap pola interaksi jam &amp; polutan."
                )

            with col_m2:
                fig_t = go.Figure(
                    go.Bar(
                        x=df_comp["model"].tolist(),
                        y=df_comp["execution_time_s"].tolist(),
                        marker_color=[PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["red"]][: len(df_comp)],
                        text=[f"{v:.2f}s" for v in df_comp["execution_time_s"]],
                        textposition="outside",
                    )
                )
                fig_t.update_yaxes(title_text="Waktu (detik)", range=[0, df_comp["execution_time_s"].max() * 1.18])
                st.plotly_chart(style_fig(fig_t, "Waktu Eksekusi Training + Evaluasi (100% Data)", height=360), use_container_width=True)
                chart_note(
                    "<b>Maksud grafik:</b> Menunjukkan <i>trade-off</i> kecepatan vs akurasi: <i>LogisticRegression</i> tercepat (2.78s), sedangkan <i>GBTClassifier</i> paling akurat namun paling lambat (19.38s)."
                )

            render_table(df_comp, max_height=220)

    # ==================== TAB 4: DATA & BASIS DATA ====================
    with tab4:
        st.markdown(f"#### Sampel Data Bersih ({selected_station})")
        render_table(df_filtered.head(100), max_height=340)

        st.write("")
        csv_bytes = df_filtered.head(5000).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh Sampel Data Terfilter (CSV)",
            data=csv_bytes,
            file_name="air_quality_filtered_sample.csv",
            mime="text/csv",
        )

        st.divider()
        st.markdown("#### Sampel Prediksi Tersimpan di MongoDB")
        mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27018")
        try:
            from pymongo import MongoClient

            client = MongoClient(mongo_uri, serverSelectionTimeoutMS=2000)
            docs = list(client[MONGO_DB][MONGO_COLLECTION].find({}, {"_id": 0}).limit(20))
            client.close()
            if docs:
                render_table(pd.DataFrame(docs), max_height=300)
            else:
                st.info("Collection MongoDB kosong.")
        except Exception:
            st.info(f"MongoDB tidak aktif di {mongo_uri}. Data lokal di data/processed/ tetap tersedia penuh.")


if __name__ == "__main__":
    main()
