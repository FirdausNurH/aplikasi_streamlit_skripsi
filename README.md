# Peramalan Kunjungan Wisata – BiLSTM vs BiGRU (Streamlit)

## Struktur
```
app.py            antarmuka Streamlit
core.py           pipeline (load Excel, anomali, SMA, grid search, ensemble, forecast)
data/             5 file .xlsx objek wisata (format lebar: Tahun | Bulan | Jumlah_Pengunjung)
cache/            hasil pelatihan tersimpan (dibuat otomatis; boleh di-commit)
requirements.txt
```

## Jalankan lokal
```
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Gunakan Python 3.10 – 3.12 (TensorFlow belum mendukung semua versi terbaru).

## Deploy ke Streamlit Community Cloud
1. Upload seluruh folder ini ke repo GitHub.
2. share.streamlit.io → New app → pilih repo, file utama `app.py`.
3. Advanced settings → Python version **3.11** atau **3.12**.

**Penting:** server gratis hanya ±1 GB RAM dan CPU saja. Grid search penuh (48 kombinasi × 2 model)
sebaiknya DIJALANKAN LOKAL / Kaggle sekali, lalu folder `cache/` di-commit ke GitHub. Aplikasi
yang sudah ter-deploy akan langsung menampilkan hasil dari cache tanpa melatih ulang
(syaratnya pengaturan di sidebar sama persis dengan saat pelatihan).

## Format data
Format lebar seperti file Anda (blok tahun menyamping/menurun) dan format panjang
(kolom `Tahun`, `Bulan`, `Jumlah_Pengunjung`) sama-sama dibaca otomatis.
Nama bulan harus bahasa Indonesia (januari … desember).
