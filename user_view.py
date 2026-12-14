"""Fitur User: pilih dataset -> grafik peramalan 12 bulan + MAPE."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
from core import Config, GRID_FAST

H = 12  # horizon peramalan (bulan)


def user_config():
    # Sama dengan pengaturan bawaan halaman Admin (mode "Cepat")
    return Config(test_n=24, val_start="2019-01-01", val_end="2019-12-01", smooth_window=6,
                  regime_start="2020-03-01", regime_end="2023-08-01", clean_anomaly=True,
                  clean_hi=2.0, clean_lo=0.5, clean_minmed_ratio=0.5, grid=dict(GRID_FAST),
                  max_epochs=150, patience=20, select_by="val_MAE", final_seeds=5, future_steps=H)


def mape(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    m = actual != 0  # bulan bernilai 0 dilewati
    return np.mean(np.abs((actual[m] - pred[m]) / actual[m])) * 100 if m.any() else np.nan


def show_user(datasets, cache_dir):
    st.title("📈 Peramalan Kunjungan Wisata 12 Bulan ke Depan")
    if not datasets:
        st.error("Belum ada file .xlsx di folder data/.")
        return
    name = st.selectbox("Pilih dataset", list(datasets))
    raw, cfg = datasets[name], user_config()

    try:
        with st.spinner("Memproses model (pertama kali bisa beberapa menit)..."):
            # 1) latih dengan seluruh data -> peramalan ke depan
            full = core.run_pipeline(raw, name, cfg, cache_dir)
            # 2) uji mundur: sembunyikan 12 bulan terakhir, ramalkan, bandingkan
            back = core.run_pipeline(raw.iloc[:-H], name + "_uji12", cfg, cache_dir)
    except Exception as e:
        st.error(f"Gagal memproses {name}: {e}")
        return

    actual = core.Prepared(raw, cfg).series.iloc[-H:]
    pred = back["forecast"]["forecast"]
    future = full["forecast"]["forecast"]
    score, score_raw = mape(actual.values, pred.values), mape(raw.iloc[-H:].values, pred.values)

    c1, c2, c3 = st.columns(3)
    c1.metric("MAPE peramalan 12 bulan", f"{score:.2f}%")
    c2.metric("MAPE terhadap data asli", f"{score_raw:.2f}%")
    c3.metric("Model peramalan", full["best_name"])

    hist = full["series"].iloc[-36:]
    fig = go.Figure()
    fig.add_scatter(x=raw.index[-36:], y=raw.values[-36:], name="Data asli", line=dict(color="lightgray"))
    fig.add_scatter(x=hist.index, y=hist.values, name="Historis (SMA-6)")
    fig.add_scatter(x=pred.index, y=pred.values, name=f"Uji mundur ({back['best_name']})",
                    line=dict(dash="dot"))
    fig.add_scatter(x=future.index, y=future.values, name="Peramalan 12 bulan",
                    mode="lines+markers", line=dict(color="#d62728", dash="dash"))
    fig.update_layout(height=450, hovermode="x unified", yaxis_title="Pengunjung",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")

    st.caption("MAPE dihitung dari uji mundur: model meramal 12 bulan terakhir tanpa melihat datanya. "
               "Peramalan ke depan belum punya data aktual, sehingga MAPE-nya belum bisa dihitung.")
    st.dataframe(pd.DataFrame({"Bulan": future.index.strftime("%Y-%m"),
                               "Peramalan pengunjung": future.round(0).astype(int).values}),
                 hide_index=True, width="stretch")
