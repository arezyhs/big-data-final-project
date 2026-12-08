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
from src.regions import assign_region, local_hour

st.set_page_config(page_title="Kualitas Udara Indonesia | Kelompok 8", layout="wide")

CLEAN_CSV = os.path.join(LOCAL_PROCESSED_DIR, "air_quality_clean.csv")
COMPARISON_CSV = os.path.join(LOCAL_PROCESSED_DIR, "model_comparison.csv")
HORIZON_CSV = os.path.join(LOCAL_PROCESSED_DIR, "horizon_metrics.csv")
SCALABILITY_CSV = os.path.join(LOCAL_PROCESSED_DIR, "scalability_metrics.csv")
EVAL_DIR = os.path.join(LOCAL_PROCESSED_DIR, "evaluation")
EVAL_DETAILED_CSV = os.path.join(EVAL_DIR, "evaluation_detailed.csv")
FEATURE_IMP_CSV = os.path.join(EVAL_DIR, "feature_importance.csv")
SCAL_SUMMARY_CSV = os.path.join(EVAL_DIR, "scalability_summary.csv")
EVAL_REGION_CSV = os.path.join(EVAL_DIR, "evaluation_by_region.csv")

TEAL, BLUE, RED, AMBER = "#14b8a6", "#38bdf8", "#ef4444", "#f59e0b"


def score_range(values, pad: float = 1.5) -> list[float]:
    """Rentang sumbu skor (%) dari data, agar batang/garis tidak terpotong saat angka berubah."""
    vals = [float(v) for v in values if pd.notna(v)]
    return [max(0.0, min(vals) - pad), min(100.0, max(vals) + pad)]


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
    df["region"] = df["location_name"].map(assign_region)
    # Jam lokal per stasiun: Bali memakai WITA (UTC+8), region lain WIB (UTC+7).
    df["hour_local"] = local_hour(df["hour_utc"].astype(int), df["region"])
    # Tampilkan hanya nilai yang benar-benar terukur sensor. Nilai hasil imputasi (mis. PM10/O3
    # pada stasiun tanpa sensornya) dikosongkan agar rata-rata & grafik tidak memakai angka isian.
    for p in ["pm25", "pm10", "o3"]:
        flag = f"{p}_observed"
        if flag in df.columns:
            df.loc[df[flag] != 1.0, p] = float("nan")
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

    n_measured = int(df_view[param].notna().sum())
    if n_measured == 0:
        st.warning(f"{p_name} tidak diukur oleh sensor di pilihan ini. Grafik {p_name} dikosongkan.")
    elif n_measured < len(df_view):
        st.caption(
            f"{p_name} hanya terukur pada {n_measured:,} dari {len(df_view):,} jam "
            f"({df_view.loc[df_view[param].notna(), 'location_name'].nunique()} stasiun); "
            "jam tanpa pengukuran tidak ikut dihitung."
        )

    # --- 1. Ringkasan KPI ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observasi Per Jam", f"{len(df_view):,}")
    c2.metric(f"Rata-rata {p_name}", f"{df_view[param].mean():.2f} {p_unit}" if n_measured else "—")
    c3.metric(f"Maksimum {p_name}", f"{df_view[param].max():.1f} {p_unit}" if n_measured else "—")
    c4.metric("Jam Tidak Sehat", f"{df_view['is_unhealthy_t'].mean() * 100:.1f}%")

    # --- 2. Perbandingan Wilayah & Tren Stasiun ---
    st.subheader("1. Kondisi Polusi per Region & Tren Waktu")
    col_l, col_r = st.columns([1, 1.4])

    with col_l:
        reg_df = df_all.groupby("region", as_index=False)["pm25"].mean().sort_values("pm25", ascending=False)
        fig_reg = go.Figure(go.Bar(x=reg_df["region"], y=reg_df["pm25"], marker_color=[RED if v > THRESHOLD_PM25 else TEAL for v in reg_df["pm25"]], text=[f"{v:.1f}" for v in reg_df["pm25"]], textposition="outside"))
        fig_reg.add_hline(y=THRESHOLD_PM25, line_dash="dash", line_color="#e2e8f0")
        fig_reg.update_yaxes(title_text="Rata-rata PM2.5 (µg/m³)", range=[0, reg_df["pm25"].max() * 1.2])
        st.plotly_chart(style_fig(fig_reg, "Rata-Rata PM2.5 per Region (Batas Aman: 35.4)"), width="stretch")

    with col_r:
        ts_df = df_view.set_index("timestamp")[param].resample("1D").mean().reset_index() if station.startswith("Semua (") else df_view.sort_values("timestamp")
        fig_ts = go.Figure(go.Scatter(x=ts_df["timestamp"], y=ts_df[param], mode="lines", line=dict(color=BLUE, width=1.8), name=p_name))
        if p_thresh:
            fig_ts.add_hline(y=p_thresh, line_dash="dash", line_color=RED)
        fig_ts.update_yaxes(title_text=f"{p_name} ({p_unit})")
        st.plotly_chart(style_fig(fig_ts, f"Tren {p_name} — {station}"), width="stretch")

    # Pola jam harian
    diurnal = df_view.groupby("hour_local", as_index=False)[param].mean()
    fig_d = go.Figure(go.Scatter(x=diurnal["hour_local"], y=diurnal[param], mode="lines+markers", line=dict(color=TEAL, width=2.2)))
    fig_d.update_xaxes(dtick=2, title_text="Jam lokal (WIB / WITA untuk Bali)")
    fig_d.update_yaxes(title_text=f"Rata-rata {p_name} ({p_unit})")
    st.plotly_chart(style_fig(fig_d, f"Pola Polusi Harian per Jam Lokal — {station}", height=280), width="stretch")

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
            scores = list(df_c["accuracy"] * 100) + list(df_c["f1_score"] * 100)
            # Garis pembanding: baseline persistence (tanpa ML) agar selisih antar model punya konteks.
            if os.path.exists(EVAL_DETAILED_CSV):
                df_e = pd.read_csv(EVAL_DETAILED_CSV)
                base = df_e[(df_e["horizon_hours"] == 1) & (df_e["method"] == "Baseline: Persistence")]
                if not base.empty:
                    scores.append(base["accuracy"].iloc[0] * 100)
                    fig_c.add_hline(y=base["accuracy"].iloc[0] * 100, line_dash="dash", line_color=AMBER,
                                    annotation_text="Baseline persistence (tanpa ML)", annotation_position="bottom right")
            fig_c.update_yaxes(title_text="Skor (%) — sumbu diperbesar", range=score_range(scores))
            st.plotly_chart(style_fig(fig_c, "Perbandingan 4 Model (Prediksi t+1 Jam)"), width="stretch")

    with col_m2:
        if os.path.exists(HORIZON_CSV):
            df_h = pd.read_csv(HORIZON_CSV)
            fig_h = go.Figure()
            for m_name, clr in [("LinearSVC", TEAL), ("LogisticRegression", BLUE), ("RandomForest", AMBER), ("GBTClassifier", RED)]:
                sub = df_h[df_h["model"] == m_name].sort_values("horizon_hours")
                if sub.empty:
                    continue
                fig_h.add_trace(go.Scatter(x=[f"t+{int(h)} jam" for h in sub["horizon_hours"]], y=(sub["accuracy"] * 100).round(2), mode="lines+markers", name=m_name, line=dict(color=clr, width=2.2)))
            fig_h.update_yaxes(title_text="Accuracy (%)", range=score_range(df_h["accuracy"] * 100))
            st.plotly_chart(style_fig(fig_h, "Akurasi Multi-Horizon 4 Model (1, 3, 6, 24 Jam)"), width="stretch")

    render_detailed_evaluation()


def render_detailed_evaluation():
    """Bagian 3: baseline, confusion matrix, skalabilitas, feature importance, & sampel MongoDB."""
    st.subheader("3. Evaluasi Mendalam: Baseline, Kesalahan Prediksi, & Skalabilitas")

    if not os.path.exists(EVAL_DETAILED_CSV):
        st.info(
            "Hasil evaluasi lanjutan belum dibuat. Jalankan `src/evaluation/evaluate_models.py` "
            "(lihat README) untuk menghasilkan `data/processed/evaluation/*.csv`."
        )
    else:
        df_e = pd.read_csv(EVAL_DETAILED_CSV)
        horizons = sorted(df_e["horizon_hours"].unique())
        h = st.selectbox("Horizon prediksi", horizons, format_func=lambda x: f"t+{int(x)} jam")
        sub = df_e[df_e["horizon_hours"] == h]

        # Tabel ringkas: apakah ML lebih baik dari menebak status jam sekarang?
        table = sub[["method", "accuracy", "f1_weighted", "recall_tidak_sehat", "precision_tidak_sehat",
                     "roc_auc", "delta_accuracy_vs_persistence"]].copy()
        table.columns = ["Metode", "Accuracy", "F1 (weighted)", "Recall Tidak Sehat", "Precision Tidak Sehat",
                         "ROC-AUC", "Δ Accuracy vs Persistence"]
        st.dataframe(table.style.format({c: "{:.4f}" for c in table.columns[1:]}), hide_index=True,
                     width="stretch")
        st.caption(
            f"Data uji: {int(sub['test_rows'].iloc[0]):,} baris, {sub['test_rasio_tidak_sehat'].iloc[0] * 100:.1f}% "
            "berstatus Tidak Sehat. Baseline persistence = status jam depan diasumsikan sama dengan jam sekarang. "
            "ROC-AUC baseline dihitung dari prediksi 0/1 sehingga tidak sebanding langsung dengan model."
        )

        col_a, col_b = st.columns(2)
        with col_a:
            method = st.selectbox("Confusion matrix untuk", list(sub["method"]))
            r = sub[sub["method"] == method].iloc[0]
            z = [[r["tn"], r["fp"]], [r["fn"], r["tp"]]]
            fig_cm = go.Figure(go.Heatmap(
                z=z, x=["Prediksi Baik", "Prediksi Tidak Sehat"], y=["Aktual Baik", "Aktual Tidak Sehat"],
                colorscale="Teal", showscale=False,
                text=[[f"{int(v):,}" for v in row] for row in z], texttemplate="%{text}",
            ))
            fig_cm.update_yaxes(autorange="reversed")
            st.plotly_chart(style_fig(fig_cm, f"Confusion Matrix — {method}"), width="stretch")
            st.caption(f"Kejadian Tidak Sehat yang terlewat (false negative): {int(r['fn']):,} jam.")

        with col_b:
            if os.path.exists(FEATURE_IMP_CSV):
                df_f = pd.read_csv(FEATURE_IMP_CSV)
                m = st.selectbox("Kontribusi fitur untuk", list(df_f["model"].unique()))
                fsub = df_f[df_f["model"] == m].sort_values("kontribusi_relatif")
                fig_f = go.Figure(go.Bar(x=fsub["kontribusi_relatif"] * 100, y=fsub["feature"], orientation="h",
                                         marker_color=BLUE))
                fig_f.update_xaxes(title_text="Kontribusi relatif (%)")
                st.plotly_chart(style_fig(fig_f, f"Kontribusi Fitur — {m} (t+1)"), width="stretch")
                st.caption("Model pohon: feature importance. Model linear: |koefisien| pada fitur terstandardisasi.")

        # Data uji didominasi Bali, jadi metrik gabungan perlu dipecah per region.
        if os.path.exists(EVAL_REGION_CSV):
            df_r = pd.read_csv(EVAL_REGION_CSV)
            sub_r = df_r[(df_r["horizon_hours"] == h) & (df_r["method"] == method)]
            if not sub_r.empty:
                tbl = sub_r[["region", "test_rows", "test_rasio_tidak_sehat", "accuracy", "recall_tidak_sehat",
                             "delta_accuracy_vs_persistence"]].sort_values("test_rows", ascending=False)
                tbl.columns = ["Region", "Baris Uji", "Rasio Tidak Sehat", "Accuracy", "Recall Tidak Sehat",
                               "Δ Accuracy vs Persistence"]
                st.markdown(f"**Performa per region — {method}**")
                st.dataframe(tbl.style.format({"Baris Uji": "{:,.0f}", "Rasio Tidak Sehat": "{:.1%}",
                                               "Accuracy": "{:.4f}", "Recall Tidak Sehat": "{:.4f}",
                                               "Δ Accuracy vs Persistence": "{:+.4f}"}),
                             hide_index=True, width="stretch")
                st.caption("Region dengan sedikit baris uji memiliki metrik yang kurang stabil.")

    # Skalabilitas: pakai hasil berulang (rata-rata ± std) bila ada, selain itu hasil satu kali run.
    if os.path.exists(SCAL_SUMMARY_CSV):
        df_s = pd.read_csv(SCAL_SUMMARY_CSV)
        x, y, err = df_s["scale_pct"], df_s["time_mean_s"], df_s["time_std_s"].fillna(0.0)
        title = f"Waktu Eksekusi LinearSVC per Skala Data (rata-rata ± std, {int(df_s['repeats'].iloc[0])} ulangan)"
    elif os.path.exists(SCALABILITY_CSV):
        df_s = pd.read_csv(SCALABILITY_CSV)
        x, y, err = df_s["scale_pct"], df_s["execution_time_s"], None
        title = "Waktu Eksekusi LinearSVC per Skala Data (1 kali run)"
    else:
        df_s = None
    if df_s is not None:
        fig_s = go.Figure()
        fig_s.add_trace(go.Bar(x=[f"{int(v)}%" for v in x], y=y, marker_color=TEAL, name="Waktu (s)",
                               error_y=dict(type="data", array=err) if err is not None else None,
                               text=[f"{int(n):,} baris" for n in df_s["rows"]], textposition="outside"))
        fig_s.update_yaxes(title_text="Waktu (detik)", range=[0, float((y + (err if err is not None else 0)).max()) * 1.3])
        st.plotly_chart(style_fig(fig_s, title, height=300), width="stretch")

    # Sampel prediksi yang dibaca kembali dari MongoDB (Panduan 6.D), dengan fallback bila Mongo mati.
    with st.expander("Sampel prediksi LinearSVC dari MongoDB"):
        docs, error = load_mongo_samples()
        if error:
            st.write(f"MongoDB tidak dapat diakses ({error}). Nyalakan cluster Docker untuk menampilkan data.")
        elif docs:
            st.dataframe(pd.DataFrame(docs), hide_index=True, width="stretch")
        else:
            st.write("Koleksi MongoDB kosong. Jalankan `mllib_pipeline.py --save-mongo` terlebih dahulu.")


@st.cache_data(ttl=60, show_spinner=False)
def load_mongo_samples(limit: int = 20):
    """Cache 60 detik agar dashboard tidak menunggu timeout Mongo di setiap interaksi."""
    try:
        from src.storage.mongo_sink import read_sample_predictions

        return read_sample_predictions(limit=limit), None
    except Exception as exc:  # MongoDB tidak berjalan / pymongo tidak terpasang
        return [], type(exc).__name__


if __name__ == "__main__":
    main()
