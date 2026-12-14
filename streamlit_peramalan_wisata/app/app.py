"""
Aplikasi Streamlit: Peramalan Kunjungan Wisata (BiLSTM vs BiGRU) untuk banyak objek wisata.
Jalankan lokal :  streamlit run app.py
"""
import os, io, glob, json, zipfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
from core import Config, GRID_FULL, GRID_FAST, KINDS

st.set_page_config(page_title="Peramalan Kunjungan Wisata | BiLSTM vs BiGRU", page_icon="📈", layout="wide")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
CACHE_DIR = os.path.join(APP_DIR, "cache")


def nice(name):
    return name.replace("Data_", "").replace(".xlsx", "").replace("_", " ").strip()


# ============================================================ DATA
@st.cache_data(show_spinner=False)
def load_bundled():
    out = {}
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.xlsx"))):
        try:
            out[nice(os.path.basename(f))] = core.parse_excel(f)
        except Exception as e:
            st.sidebar.error(f"{os.path.basename(f)}: {e}")
    return out


def load_uploaded(files):
    out = {}
    for f in files:
        try:
            out[nice(f.name)] = core.parse_excel(io.BytesIO(f.getvalue()))
        except Exception as e:
            st.sidebar.error(f"{f.name}: {e}")
    return out



# ============================================================ SIDEBAR
    
st.sidebar.title("⚙️ Pengaturan")
src = st.sidebar.radio("Sumber data", "Upload file Excel")
if src.startswith("Dataset"):
    datasets = load_bundled()
else:
    ups = st.sidebar.file_uploader("Upload satu/lebih .xlsx (format Tahun | Bulan | Jumlah_Pengunjung)",
                                   type=["xlsx"], accept_multiple_files=True)
    datasets = load_uploaded(ups) if ups else {}

if not datasets:
    st.title("📈 Peramalan Kunjungan Wisata — BiLSTM vs BiGRU")
    st.info("Belum ada data. Letakkan file .xlsx di folder `data/` atau pilih *Upload file Excel* di sidebar.")
    st.stop()

name = st.sidebar.selectbox("Objek wisata", list(datasets.keys()))
raw = datasets[name]

with st.sidebar.expander("📅 Pembagian data", expanded=False):
    test_n = st.number_input("Data uji (bulan terakhir)", 6, 36, 24, 1,
                             help="24 bulan dari 120 = 20% data uji.")
    years = sorted(set(raw.index.year))
    val_year = st.selectbox("Tahun blok validasi", years, index=years.index(2019) if 2019 in years else 0,
                            help="Dipakai untuk memilih hyperparameter. Pilih tahun yang levelnya 'normal'.")
with st.sidebar.expander("🧹 Prapemrosesan", expanded=False):
    smooth = st.number_input("Window SMA (1 = tanpa smoothing)", 1, 12, 6, 1)
    clean_on = st.checkbox("Koreksi anomali 1-bulan", True)
    c1, c2 = st.columns(2)
    clean_hi = c1.number_input("Rasio atas", 1.2, 10.0, 2.0, 0.1)
    clean_lo = c2.number_input("Rasio bawah", 0.05, 0.95, 0.5, 0.05)
    clean_ratio = st.number_input("Ambang median min. (x median data)", 0.0, 5.0, 0.5, 0.1,
                                  help="Pengganti 'CLEAN_MINMED=20000' pada skrip asli, supaya otomatis "
                                       "menyesuaikan skala tiap objek wisata.")
    rg_s = st.text_input("Awal periode regime (COVID)", "2020-03-01")
    rg_e = st.text_input("Akhir periode regime", "2023-08-01")
with st.sidebar.expander("🔎 Grid search & pelatihan", expanded=True):
    mode = st.radio("Ukuran grid", ["Cepat (8 kombinasi)", "Penuh (48 kombinasi, seperti skrip asli)", "Kustom"])
    if mode.startswith("Cepat"):
        grid = dict(GRID_FAST)
    elif mode.startswith("Penuh"):
        grid = dict(GRID_FULL)
    else:
        grid = {
            "window": st.multiselect("window", [3, 6, 9, 12, 18], [6, 12]),
            "units": st.multiselect("units", [8, 16, 32, 64, 128], [16, 32]),
            "lr": st.multiselect("learning rate", [0.01, 0.005, 0.001, 0.0005], [0.005, 0.001]),
            "batch": st.multiselect("batch", [8, 16, 32], [16]),
        }
    max_epochs = st.number_input("Max epoch", 20, 500, 150, 10)
    patience = st.number_input("Patience early stopping", 3, 50, 20, 1)
    seeds = st.number_input("Jumlah seed ensemble (model final)", 1, 10, 5, 1)
    select_by = st.selectbox("Pilih hyperparameter berdasar", ["val_MAE", "val_MAPE"])
    horizon = st.number_input("Horizon forecast (bulan)", 1, 24, 12, 1)
force = st.sidebar.checkbox("Paksa latih ulang (abaikan cache)", False)

if any(len(v) == 0 for v in grid.values()):
    st.sidebar.error("Setiap parameter grid minimal 1 nilai.")
    st.stop()

cfg = Config(test_n=int(test_n), val_start=f"{val_year}-01-01", val_end=f"{val_year}-12-01",
             smooth_window=int(smooth), regime_start=rg_s, regime_end=rg_e, clean_anomaly=clean_on,
             clean_hi=float(clean_hi), clean_lo=float(clean_lo), clean_minmed_ratio=float(clean_ratio),
             grid=grid, max_epochs=int(max_epochs), patience=int(patience), select_by=select_by,
             final_seeds=int(seeds), future_steps=int(horizon))
n_combo = int(np.prod([len(v) for v in grid.values()]))
st.sidebar.caption(f"≈ {2 * n_combo} pelatihan grid + {2 * cfg.final_seeds + cfg.final_seeds} pelatihan final "
                   "per objek. Hasil disimpan di folder `cache/`.")

run_one = st.sidebar.button("▶️ Jalankan objek ini", type="primary", width="stretch")
run_all = st.sidebar.button("⏩ Jalankan SEMUA objek", width="stretch")

# ============================================================ UTIL
if "results" not in st.session_state:
    st.session_state["results"] = {}


def cfg_sig():
    return cfg.key("x")


def get_result(nm):
    """Ambil dari session, atau dari cache disk bila konfigurasi sama (tanpa melatih)."""
    key = (nm, cfg_sig())
    if key in st.session_state["results"]:
        return st.session_state["results"][key]
    if core.has_cache(nm, cfg, CACHE_DIR) and not force:
        res = core.run_pipeline(datasets[nm], nm, cfg, CACHE_DIR)
        st.session_state["results"][key] = res
        return res
    return None


def run_and_store(nm, bar=None, txt=None):
    def prog(frac, msg):
        if bar is not None:
            bar.progress(frac)
        if txt is not None:
            txt.write(f"**{nm}** — {msg}")
    res = core.run_pipeline(datasets[nm], nm, cfg, CACHE_DIR, progress=prog, force=force)
    st.session_state["results"][(nm, cfg_sig())] = res
    return res


# ============================================================ HEADER
st.title("📈 Peramalan Kunjungan Wisata — BiLSTM vs BiGRU")
st.caption("Pipeline: pembersihan anomali → SMA → fitur (Δlog, musiman, regime) → grid search (validasi blok) → "
           "ensemble multi-seed → evaluasi vs baseline naive → forecast rekursif.")

# peringatan duplikasi data antar objek
names = list(datasets.keys())
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = datasets[names[i]], datasets[names[j]]
        if len(a) == len(b) and np.allclose(a.values, b.values):
            st.warning(f"⚠️ Data **{names[i]}** dan **{names[j]}** IDENTIK 120 bulan penuh. Jika bukan disengaja, "
                       "kemungkinan salah salin file; hasil keduanya akan sama persis.")

if run_one:
    with st.status(f"Memproses {name} ...", expanded=True) as stt:
        bar, txt = st.progress(0.0), st.empty()
        run_and_store(name, bar, txt)
        stt.update(label=f"{name} selesai", state="complete")
if run_all:
    with st.status("Memproses semua objek ...", expanded=True) as stt:
        ob = st.progress(0.0, text="Keseluruhan")
        for k, nm in enumerate(names):
            bar, txt = st.progress(0.0), st.empty()
            run_and_store(nm, bar, txt)
            ob.progress((k + 1) / len(names), text=f"Keseluruhan: {k + 1}/{len(names)} objek")
        stt.update(label="Semua objek selesai", state="complete")

res = get_result(name)
P = core.Prepared(raw, cfg)    # prapemrosesan cepat, tanpa pelatihan

tabs = st.tabs(["📊 Data & Prapemrosesan", "🔍 Grid Search", "🎯 Evaluasi", "🔮 Peramalan",
                "🏝️ Perbandingan Objek", "📥 Unduh"])

# ------------------------------------------------------------ TAB 1
with tabs[0]:
    warns, miss = core.validate_series(raw)
    for w in warns:
        st.warning(w)
    c = st.columns(5)
    c[0].metric("Jumlah bulan", len(raw))
    c[1].metric("Periode", f"{raw.index.min():%Y-%m} – {raw.index.max():%Y-%m}")
    c[2].metric("Rata-rata/bulan", f"{raw.mean():,.0f}")
    c[3].metric("Bulan bernilai 0", int((raw == 0).sum()))
    c[4].metric("Anomali dikoreksi", len(P.log_clean))
    pct = 100 * len(P.log_clean) / len(raw)
    if pct > 5:
        st.warning(f"⚠️ {pct:.0f}% titik data diubah oleh pembersih anomali. Pada objek dengan fluktuasi besar "
                   "(volume kecil), lonjakan nyata bisa ikut terhapus. Pertimbangkan menaikkan *Rasio atas*, "
                   "menaikkan *Ambang median*, atau menonaktifkan pembersihan, lalu laporkan keputusannya di metodologi.")
    fig = go.Figure()
    fig.add_scatter(x=raw.index, y=raw.values, name="Asli", line=dict(color="#d62728", width=1), opacity=.6)
    fig.add_scatter(x=P.cleaned.index, y=P.cleaned.values, name="Bersih", line=dict(color="#ff7f0e", width=1.5))
    fig.add_scatter(x=P.series.index, y=P.series.values, name=f"Target model (SMA-{cfg.smooth_window})",
                    line=dict(color="#1f77b4", width=3))
    fig.add_vrect(x0=cfg.regime_start, x1=cfg.regime_end, fillcolor="grey", opacity=.12, line_width=0,
                  annotation_text="regime", annotation_position="top left")
    fig.add_vrect(x0=P.series.index[P.n_train], x1=P.series.index[-1], fillcolor="green", opacity=.07,
                  line_width=0, annotation_text="data uji", annotation_position="top left")
    fig.update_layout(height=430, margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.1),
                      yaxis_title="Pengunjung")
    st.plotly_chart(fig, width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Titik anomali yang dikoreksi** (laporkan di metodologi)")
        st.dataframe(P.log_clean.round(1), width="stretch", height=260)
    with col2:
        st.markdown("**Total pengunjung per tahun**")
        yr = raw.groupby(raw.index.year).sum().astype(int)
        st.bar_chart(yr)

# ------------------------------------------------------------ helper kosong
def need_run():
    st.info("Belum ada hasil untuk objek & pengaturan ini. Klik **▶️ Jalankan objek ini** di sidebar.")


# ------------------------------------------------------------ TAB 2
with tabs[1]:
    if res is None:
        need_run()
    else:
        if res["from_cache"]:
            st.caption("📦 Hasil dimuat dari cache.")
        for kind in KINDS:
            st.subheader(kind)
            g = res["grid"][kind]
            st.dataframe(g.round(3).head(10), width="stretch")
            b = res["best"][kind]
            st.success(f"Terbaik {kind}: window={b['window']}, units={b['units']}, lr={b['lr']}, "
                       f"batch={b['batch']}, epoch final={b['epochs_final']}")
        with st.expander("Seluruh hasil grid search"):
            for kind in KINDS:
                st.write(kind)
                st.dataframe(res["grid"][kind].round(3), width="stretch")

# ------------------------------------------------------------ TAB 3
with tabs[2]:
    if res is None:
        need_run()
    else:
        sw = res["cfg"]["smooth_window"]
        s = res["summary"]
        c = st.columns(4)
        c[0].metric("Model terbaik", s["model_terbaik"])
        c[1].metric(f"MAPE (SMA-{sw})", f"{s[f'MAPE_SMA{sw}']:.2f}%")
        c[2].metric("MAPE naive (t-1)", f"{s['MAPE_naive']:.2f}%")
        c[3].metric("MAE", f"{s[f'MAE_SMA{sw}']:,.0f}")
        if s["target_MAPE_10"]:
            st.success("Target MAPE < 10%: **TERCAPAI**")
        else:
            st.error("Target MAPE < 10%: **BELUM tercapai**")
        if s["mengalahkan_naive"]:
            st.success("Model mengalahkan baseline naive (t-1).")
        else:
            st.warning("Model **belum** mengalahkan baseline naive (t-1). Pada target yang dihaluskan (SMA) "
                       "baseline ini sangat kuat; laporkan apa adanya dan bahas di pembahasan skripsi.")
        st.dataframe(res["metrics"], width="stretch", hide_index=True)
        t = res["test"]
        fig = go.Figure()
        hist = res["series"].iloc[-48:]
        fig.add_scatter(x=hist.index, y=hist.values, name=f"Aktual (SMA-{sw})", line=dict(color="gray"))
        fig.add_scatter(x=t["tanggal"], y=t["aktual_bulanan_bersih"], name="Aktual bulanan (bersih)",
                        mode="markers", marker=dict(color="black", size=6))
        fig.add_scatter(x=t["tanggal"], y=t["pred_BiLSTM"], name="BiLSTM", mode="lines+markers")
        fig.add_scatter(x=t["tanggal"], y=t["pred_BiGRU"], name="BiGRU", mode="lines+markers")
        fig.add_scatter(x=t["tanggal"], y=t["naive_t-1"], name="Naive (t-1)", mode="lines",
                        line=dict(dash="dot", color="#7f7f7f"))
        fig.update_layout(height=430, margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.1),
                          title="Prediksi vs Aktual pada Data Uji")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(t, width="stretch", hide_index=True)

# ------------------------------------------------------------ TAB 4
with tabs[3]:
    if res is None:
        need_run()
    else:
        f = res["forecast"]
        sw = res["cfg"]["smooth_window"]
        fig = go.Figure()
        h = res["series"].iloc[-36:]
        fig.add_scatter(x=h.index, y=h.values, name="Historis")
        fig.add_scatter(x=f.index, y=f["p90_antar_seed"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=f.index, y=f["p10_antar_seed"], fill="tonexty", line=dict(width=0),
                        fillcolor="rgba(214,39,40,.15)", name="Rentang P10–P90 antar seed")
        fig.add_scatter(x=f.index, y=f["forecast"], name=f"Forecast {res['best_name']}",
                        line=dict(color="#d62728", dash="dash"), mode="lines+markers")
        fig.update_layout(height=430, margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.1),
                          title=f"Peramalan {len(f)} bulan ke depan (skala SMA-{sw})")
        st.plotly_chart(fig, width="stretch")
        st.caption("Pita hanya menunjukkan variasi antar seed, BUKAN interval kepercayaan statistik. "
                   "Forecast rekursif: galat menumpuk makin jauh horizonnya.")
        st.dataframe(f.round(0), width="stretch")

# ------------------------------------------------------------ TAB 5
with tabs[4]:
    rows = []
    for nm in names:
        r = get_result(nm)
        if r is not None:
            s = r["summary"]; sw = r["cfg"]["smooth_window"]
            m = r["metrics"].set_index("Model")
            rows.append({"Objek": nm, "Model terbaik": s["model_terbaik"],
                         "MAPE BiLSTM (%)": m.loc["BiLSTM", f"MAPE_SMA{sw}(%)"],
                         "MAPE BiGRU (%)": m.loc["BiGRU", f"MAPE_SMA{sw}(%)"],
                         "MAPE Naive (%)": m.loc["Baseline Naive (t-1)", f"MAPE_SMA{sw}(%)"],
                         "MAE terbaik": s[f"MAE_SMA{sw}"],
                         "MAPE bulanan bersih (%)": s["MAPE_bulanan_bersih"],
                         "< 10%": "Ya" if s["target_MAPE_10"] else "Tidak",
                         "Kalahkan naive": "Ya" if s["mengalahkan_naive"] else "Tidak",
                         "Anomali dikoreksi": s["n_anomali_dikoreksi"]})
    if not rows:
        st.info("Belum ada objek yang selesai dengan pengaturan ini. Gunakan **⏩ Jalankan SEMUA objek**.")
    else:
        cmp_df = pd.DataFrame(rows)
        st.dataframe(cmp_df, width="stretch", hide_index=True)
        fig = go.Figure()
        for col in ["MAPE BiLSTM (%)", "MAPE BiGRU (%)", "MAPE Naive (%)"]:
            fig.add_bar(x=cmp_df["Objek"], y=cmp_df[col], name=col.replace(" (%)", ""))
        fig.add_hline(y=10, line_dash="dash", annotation_text="target 10%")
        fig.update_layout(barmode="group", height=420, margin=dict(t=30, b=10), yaxis_title="MAPE (%)",
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.download_button("⬇️ Unduh tabel perbandingan (CSV)", cmp_df.to_csv(index=False).encode(),
                           "perbandingan_objek.csv", "text/csv")
        if len(rows) < len(names):
            st.caption(f"{len(rows)} dari {len(names)} objek sudah dijalankan.")

# ------------------------------------------------------------ TAB 6
with tabs[5]:
    if res is None:
        need_run()
    else:
        slug = "".join(ch if ch.isalnum() else "_" for ch in name)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("hasil_evaluasi.csv", res["metrics"].to_csv(index=False))
            z.writestr("prediksi_data_uji.csv", res["test"].to_csv(index=False))
            z.writestr("forecast.csv", res["forecast"].to_csv())
            z.writestr("log_anomali_dikoreksi.csv", res["log_clean"].to_csv())
            for k in KINDS:
                z.writestr(f"gridsearch_{k}.csv", res["grid"][k].to_csv(index=False))
            z.writestr("ringkasan.json", json.dumps({**res["summary"], "config": res["cfg"]}, indent=2, default=str))
        st.download_button("⬇️ Unduh semua hasil (ZIP)", buf.getvalue(), f"hasil_{slug}.zip", "application/zip")
        xb = io.BytesIO()
        with pd.ExcelWriter(xb, engine="openpyxl") as w:
            res["metrics"].to_excel(w, sheet_name="Evaluasi", index=False)
            res["test"].to_excel(w, sheet_name="Prediksi_uji", index=False)
            res["forecast"].round(0).to_excel(w, sheet_name="Forecast")
            res["log_clean"].to_excel(w, sheet_name="Anomali")
            for k in KINDS:
                res["grid"][k].to_excel(w, sheet_name=f"Grid_{k}", index=False)
        st.download_button("⬇️ Unduh laporan Excel", xb.getvalue(), f"laporan_{slug}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.json({**res["summary"]}, expanded=False)
