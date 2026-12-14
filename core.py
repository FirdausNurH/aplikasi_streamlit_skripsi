"""
core.py - Pipeline peramalan kunjungan wisata BiLSTM vs BiGRU
Hasil refaktor dari skrip Kaggle (Air Mata Ibu) agar bisa dipakai untuk BANYAK objek wisata
dan dipanggil dari Streamlit. Modul ini tidak bergantung pada Streamlit.
"""
import os, io, json, time, random, hashlib, pickle, itertools, warnings
from dataclasses import dataclass, field, asdict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tensorflow as tf

L = tf.keras.layers
KINDS = ["BiLSTM", "BiGRU"]
BULAN = {"januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6, "juli": 7,
         "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12,
         "january": 1, "february": 2, "march": 3, "may": 5, "june": 6, "july": 7, "august": 8,
         "october": 10, "december": 12}

# ------------------------------------------------------------------ KONFIGURASI
GRID_FULL = {"window": [3, 6, 9, 12], "units": [16, 32, 64], "lr": [0.005, 0.001], "batch": [8, 16]}
GRID_FAST = {"window": [6, 12], "units": [16, 32], "lr": [0.005, 0.001], "batch": [16]}


@dataclass
class Config:
    test_n: int = 24                    # jumlah bulan terakhir untuk data uji
    val_start: str = "2019-01-01"       # blok validasi
    val_end: str = "2019-12-01"
    smooth_window: int = 6              # 1 = tanpa smoothing
    regime_start: str = "2020-03-01"    # periode anomali (COVID & pemulihan)
    regime_end: str = "2023-08-01"
    clean_anomaly: bool = True
    clean_hi: float = 2.0
    clean_lo: float = 0.5
    clean_minmed_ratio: float = 0.5     # ambang median minimum = rasio x median seluruh data
    grid: dict = field(default_factory=lambda: dict(GRID_FULL))
    dropout: float = 0.1
    max_epochs: int = 150
    patience: int = 20
    select_by: str = "val_MAE"          # val_MAE / val_MAPE
    final_seeds: int = 5
    future_steps: int = 12
    seed: int = 42

    def key(self, name):
        blob = json.dumps({"name": name, **asdict(self)}, sort_keys=True, default=str)
        return hashlib.md5(blob.encode()).hexdigest()[:12]


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    tf.keras.utils.set_random_seed(s)


# ------------------------------------------------------------------ LOAD DATA
def _to_int_year(v):
    try:
        return int(float(v))
    except Exception:
        return None


def parse_excel(file_or_path):
    """Baca file Excel format apa pun yang dipakai pada penelitian ini -> pd.Series bulanan.

    Mendukung dua format:
    1. FORMAT LEBAR (seperti 5 file Anda): blok [Tahun | Bulan | Jumlah_Pengunjung] tersusun
       menyamping dan menurun; kolom Tahun hanya terisi di baris pertama tiap blok.
    2. FORMAT PANJANG: satu tabel dengan kolom Tahun, Bulan, Jumlah_Pengunjung.
    """
    g = pd.read_excel(file_or_path, header=None)
    rec = []
    for r in range(g.shape[0]):
        for c in range(g.shape[1] - 2):
            if str(g.iat[r, c]).strip().lower() == "tahun" and "bulan" in str(g.iat[r, c + 1]).lower():
                yr = None
                for k in range(1, 13):
                    rr = r + k
                    if rr >= g.shape[0]:
                        break
                    y = _to_int_year(g.iat[rr, c])
                    if y:
                        yr = y
                    m = BULAN.get(str(g.iat[rr, c + 1]).strip().lower())
                    val = pd.to_numeric(g.iat[rr, c + 2], errors="coerce")
                    if m and yr and pd.notna(val):
                        rec.append((pd.Timestamp(yr, m, 1), float(val)))
    if not rec:
        raise ValueError("Tidak menemukan blok data [Tahun | Bulan | Jumlah_Pengunjung] pada file.")
    s = pd.Series(dict(rec)).sort_index()
    s.index.name = "date"
    return s


def validate_series(s):
    """Kembalikan daftar peringatan kualitas data."""
    warn = []
    full = pd.date_range(s.index.min(), s.index.max(), freq="MS")
    miss = full.difference(s.index)
    if len(miss):
        warn.append(f"Ada {len(miss)} bulan hilang (mis. {miss[0]:%Y-%m}). Isi dulu sebelum analisis.")
    if len(s) < 60:
        warn.append(f"Data hanya {len(s)} bulan; hasil deep learning kurang andal (disarankan >= 60).")
    if (s < 0).any():
        warn.append("Ada nilai negatif.")
    z = int((s == 0).sum())
    if z:
        warn.append(f"{z} bulan bernilai 0 (MAPE mengabaikan titik ini; periksa apakah tutup/data kosong).")
    return warn, miss


# ------------------------------------------------------------------ PRAPEMROSESAN
def clean_isolated_anomalies(s, hi, lo, minmed):
    c = s.copy()
    for i in range(len(s)):
        nb = pd.concat([s.iloc[max(0, i - 3):i], s.iloc[i + 1:i + 4]])
        med = nb.median()
        if med >= minmed:
            r = s.iloc[i] / med
            if r > hi or r < lo:
                c.iloc[i] = med
    return c


def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y != 0
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100) if m.any() else float("nan")


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def smape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = (np.abs(y) + np.abs(p)) / 2
    m = d != 0
    return float(np.mean(np.abs(y[m] - p[m]) / d[m]) * 100) if m.any() else float("nan")


class Prepared:
    """Menampung seluruh array turunan (pengganti variabel global pada skrip asli)."""

    def __init__(self, raw, cfg):
        self.cfg = cfg
        self.raw = raw.astype(float).sort_index()
        minmed = cfg.clean_minmed_ratio * float(self.raw.median())
        self.minmed = minmed
        self.cleaned = (clean_isolated_anomalies(self.raw, cfg.clean_hi, cfg.clean_lo, minmed)
                        if cfg.clean_anomaly else self.raw.copy())
        ch = self.raw[self.cleaned != self.raw]
        self.log_clean = pd.DataFrame({"raw": ch, "setelah_dibersihkan": self.cleaned[ch.index]})
        self.series = (self.cleaned.rolling(cfg.smooth_window, min_periods=1).mean()
                       if cfg.smooth_window > 1 else self.cleaned.copy())
        self.n_total = len(self.series)
        self.n_train = self.n_total - cfg.test_n
        self.LOGV = np.log1p(self.series.values)
        self.MON = self.series.index.month.values
        self.REG = ((self.series.index >= cfg.regime_start) &
                    (self.series.index <= cfg.regime_end)).astype(float)

    def make_window(self, logv, mon_hist, reg_hist, mon_target):
        last = logv[-1]
        return np.stack([
            logv - last,
            np.sin(2 * np.pi * mon_hist / 12), np.cos(2 * np.pi * mon_hist / 12),
            reg_hist,
            np.full(len(logv), np.sin(2 * np.pi * mon_target / 12)),
            np.full(len(logv), np.cos(2 * np.pi * mon_target / 12)),
        ], axis=1)

    def windows(self, W):
        X, Y, idx = [], [], []
        for i in range(W, self.n_total):
            X.append(self.make_window(self.LOGV[i - W:i], self.MON[i - W:i], self.REG[i - W:i], self.MON[i]))
            Y.append(self.LOGV[i] - self.LOGV[i - 1])
            idx.append(i)
        return np.array(X, "float32"), np.array(Y, "float32"), np.array(idx)

    def to_level(self, idx, delta):
        return np.expm1(self.LOGV[np.asarray(idx) - 1] + np.asarray(delta))


N_FEAT = 6


def build_model(kind, W, units, lr, dropout):
    rnn = L.LSTM if kind == "BiLSTM" else L.GRU
    m = tf.keras.Sequential([
        L.Input((W, N_FEAT)),
        L.Bidirectional(rnn(units)),
        L.Dropout(dropout),
        L.Dense(16, activation="relu"),
        L.Dense(1),
    ])
    m.compile(tf.keras.optimizers.Adam(lr), loss="mse")
    return m


# ------------------------------------------------------------------ GRID SEARCH
def grid_search(P, kind, cfg, cache_dir, tag, cb=None):
    """cb(done, total, msg) dipanggil tiap kombinasi selesai. Mendukung checkpoint/resume."""
    os.makedirs(cache_dir, exist_ok=True)
    keys = list(cfg.grid.keys())
    combos = list(itertools.product(*[cfg.grid[k] for k in keys]))
    part = os.path.join(cache_dir, f"{tag}_{kind}_partial.csv")
    results = pd.read_csv(part).to_dict("records") if os.path.exists(part) else []
    done = {tuple(r[k] for k in keys) for r in results}
    for ci, vals in enumerate(combos, 1):
        if tuple(vals) in done:
            if cb: cb(ci, len(combos), f"{kind}: kombinasi {ci}/{len(combos)} (dari checkpoint)")
            continue
        p = dict(zip(keys, vals))
        X, Y, idx = P.windows(p["window"])
        d = P.series.index[idx]
        va = (d >= cfg.val_start) & (d <= cfg.val_end)
        tr = (idx < P.n_train) & ~va
        if va.sum() == 0 or tr.sum() == 0:
            raise ValueError("Blok validasi tidak menghasilkan sampel. Periksa rentang validasi.")
        set_seed(cfg.seed)
        model = build_model(kind, p["window"], p["units"], p["lr"], cfg.dropout)
        es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience,
                                              restore_best_weights=True)
        h = model.fit(X[tr], Y[tr], validation_data=(X[va], Y[va]), epochs=cfg.max_epochs,
                      batch_size=p["batch"], shuffle=False, verbose=0, callbacks=[es])
        pred = P.to_level(idx[va], model.predict(X[va], verbose=0).ravel())
        act = P.series.values[idx[va]]
        results.append({**p, "val_MAPE": mape(act, pred), "val_MAE": mae(act, pred),
                        "epochs": int(np.argmin(h.history["val_loss"]) + 1)})
        tf.keras.backend.clear_session()
        pd.DataFrame(results).to_csv(part, index=False)
        if cb: cb(ci, len(combos), f"{kind}: kombinasi {ci}/{len(combos)}")
    res = pd.DataFrame(results).sort_values(cfg.select_by).reset_index(drop=True)
    if os.path.exists(part):
        os.remove(part)
    return res


# ------------------------------------------------------------------ MODEL FINAL
def train_final(P, kind, p, cfg):
    X, Y, idx = P.windows(p["window"])
    tr, te = idx < P.n_train, idx >= P.n_train
    preds = []
    for s in range(cfg.final_seeds):
        set_seed(cfg.seed + s)
        m = build_model(kind, p["window"], p["units"], p["lr"], cfg.dropout)
        m.fit(X[tr], Y[tr], epochs=p["epochs_final"], batch_size=p["batch"], shuffle=False, verbose=0)
        preds.append(m.predict(X[te], verbose=0).ravel())
        tf.keras.backend.clear_session()
    return P.to_level(idx[te], np.mean(preds, axis=0)), idx[te]


def forecast_future(P, kind, p, cfg):
    W = p["window"]
    X, Y, _ = P.windows(W)
    fut_idx = pd.date_range(P.series.index[-1] + pd.offsets.MonthBegin(1),
                            periods=cfg.future_steps, freq="MS")
    allruns = []
    for sd in range(cfg.final_seeds):
        set_seed(cfg.seed + sd)
        m = build_model(kind, W, p["units"], p["lr"], cfg.dropout)
        m.fit(X, Y, epochs=p["epochs_final"], batch_size=p["batch"], shuffle=False, verbose=0)
        lv, mo, rg, out = list(P.LOGV), list(P.MON), list(P.REG), []
        for d in fut_idx:
            w = P.make_window(np.array(lv[-W:]), np.array(mo[-W:]), np.array(rg[-W:]), d.month)[None].astype("float32")
            nxt = lv[-1] + float(m.predict(w, verbose=0)[0, 0])
            out.append(nxt); lv.append(nxt); mo.append(d.month); rg.append(0.0)
        allruns.append(out)
        tf.keras.backend.clear_session()
    arr = np.expm1(np.array(allruns))
    mean = pd.Series(arr.mean(axis=0), index=fut_idx).clip(lower=0)
    lo = pd.Series(np.percentile(arr, 10, axis=0), index=fut_idx).clip(lower=0)
    hi = pd.Series(np.percentile(arr, 90, axis=0), index=fut_idx).clip(lower=0)
    return pd.DataFrame({"forecast": mean, "p10_antar_seed": lo, "p90_antar_seed": hi})


# ------------------------------------------------------------------ PIPELINE UTAMA
def cache_tag(name, cfg):
    return f"{''.join(c if c.isalnum() else '_' for c in name)}_{cfg.key(name)}"


def has_cache(name, cfg, cache_dir="cache"):
    return os.path.exists(os.path.join(cache_dir, f"{cache_tag(name, cfg)}_hasil.pkl"))


def run_pipeline(raw, name, cfg, cache_dir="cache", progress=None, force=False):
    """Jalankan seluruh pipeline untuk satu objek wisata. Hasil di-cache ke disk."""
    tag = cache_tag(name, cfg)
    cache_file = os.path.join(cache_dir, f"{tag}_hasil.pkl")
    os.makedirs(cache_dir, exist_ok=True)
    if not force and os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            res = pickle.load(f)
        res["from_cache"] = True
        return res

    def say(frac, msg):
        if progress: progress(min(max(frac, 0), 1), msg)

    t0 = time.time()
    P = Prepared(raw, cfg)
    n_grid = len(list(itertools.product(*cfg.grid.values())))
    total_units = 2 * n_grid + 2 * 1 + 1     # grid x2 model + final x2 + forecast
    state = {"done": 0}

    grid_res = {}
    for kind in KINDS:
        base = state["done"]

        def cb(i, n, msg, base=base):
            say((base + i) / total_units, msg)
        grid_res[kind] = grid_search(P, kind, cfg, cache_dir, tag, cb)
        state["done"] += n_grid

    best, test_pred, test_idx = {}, {}, None
    for kind in KINDS:
        say(state["done"] / total_units, f"Melatih model final {kind} ({cfg.final_seeds} seed)...")
        r = grid_res[kind].iloc[0]
        best[kind] = {"window": int(r.window), "units": int(r.units), "lr": float(r.lr),
                      "batch": int(r.batch), "dropout": cfg.dropout,
                      "epochs_final": int(max(30, r.epochs * 1.15))}
        test_pred[kind], test_idx = train_final(P, kind, best[kind], cfg)
        state["done"] += 1

    dates_te = P.series.index[test_idx]
    y_main = P.series.values[test_idx]
    y_clean = P.cleaned.values[test_idx]
    y_raw = P.raw.values[test_idx]
    naive = P.series.values[test_idx - 1]
    sw = cfg.smooth_window

    rows = []
    for nm, pred in [("BiLSTM", test_pred["BiLSTM"]), ("BiGRU", test_pred["BiGRU"]),
                     ("Baseline Naive (t-1)", naive)]:
        rows.append({"Model": nm,
                     f"MAPE_SMA{sw}(%)": mape(y_main, pred), f"MAE_SMA{sw}": mae(y_main, pred),
                     f"RMSE_SMA{sw}": rmse(y_main, pred), f"sMAPE_SMA{sw}(%)": smape(y_main, pred),
                     "MAPE_bulanan_bersih(%)": mape(y_clean, pred), "MAE_bulanan_bersih": mae(y_clean, pred),
                     "MAPE_data_asli(%)": mape(y_raw, pred)})
    metrics = pd.DataFrame(rows).round(3)
    best_name = min(KINDS, key=lambda k: grid_res[k].iloc[0][cfg.select_by])
    bm = mape(y_main, test_pred[best_name])

    test_df = pd.DataFrame({"tanggal": dates_te, "aktual_asli": y_raw, "aktual_bulanan_bersih": y_clean,
                            f"aktual_SMA{sw}": y_main.round(0), "naive_t-1": naive.round(0),
                            "pred_BiLSTM": test_pred["BiLSTM"].round(0),
                            "pred_BiGRU": test_pred["BiGRU"].round(0)})

    say(state["done"] / total_units, f"Peramalan {cfg.future_steps} bulan ke depan ({best_name})...")
    fut = forecast_future(P, best_name, best[best_name], cfg)
    state["done"] += 1
    say(1.0, "Selesai")

    naive_mape = mape(y_main, naive)
    summary = {"objek": name, "smoothing": f"SMA-{sw}", "model_terbaik": best_name,
               "hyperparameter_terbaik": best[best_name],
               f"MAPE_SMA{sw}": round(bm, 3), f"MAE_SMA{sw}": round(mae(y_main, test_pred[best_name]), 1),
               "MAPE_bulanan_bersih": round(mape(y_clean, test_pred[best_name]), 3),
               "MAPE_naive": round(naive_mape, 3),
               "mengalahkan_naive": bool(bm < naive_mape),
               "target_MAPE_10": bool(bm < 10),
               "n_anomali_dikoreksi": int(len(P.log_clean)),
               "waktu_detik": round(time.time() - t0, 1)}

    res = {"name": name, "cfg": asdict(cfg), "raw": P.raw, "cleaned": P.cleaned, "series": P.series,
           "log_clean": P.log_clean, "minmed": P.minmed, "grid": grid_res, "best": best,
           "best_name": best_name, "test": test_df, "metrics": metrics, "forecast": fut,
           "summary": summary, "from_cache": False}
    with open(cache_file, "wb") as f:
        pickle.dump(res, f)
    return res
