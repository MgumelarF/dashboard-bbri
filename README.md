# Dashboard Prediksi Arah Harga Saham BBRI

Dashboard interaktif untuk membandingkan model Bi-LSTM baseline (data historis OHLCV) dengan Bi-LSTM hybrid (data historis ditambah jumlah berita dan skor sentimen leksikon) dalam memprediksi arah pergerakan harga penutupan saham PT Bank Rakyat Indonesia (Persero) Tbk. (`BBRI.JK`) pada hari bursa berikutnya. Dibuat sebagai bagian dari penelitian skripsi dengan kerangka CRISP-DM.

## Fitur

- **Analisis baseline**: grafik harga Close vs prediksi, metrik evaluasi klasifikasi (Akurasi, Presisi, Recall, F1-Score), confusion matrix, dan konfigurasi model.
- **Analisis hybrid**: tampilan evaluasi model hybrid beserta rincian data harian, distribusi sentimen, dan grafik skor sentimen vs jumlah berita.
- **Perbandingan**: perbandingan metrik evaluasi ($\Delta$ poin persentase), sinyal prediksi kedua model, confusion matrix berdampingan, dan tabel prediksi harian data uji.
- **Prediksi hari berikutnya**: simulasi inferensi *blind prediction* untuk hari bursa berikutnya ($t+1$) menggunakan jendela 5 hari terakhir.

## Struktur Proyek

```text
dashboard_bbri/
├── artifacts/        model (.keras), scaler, dataset, dan data sequence testing (.npy)
├── core/             pemuatan artifacts, evaluasi klasifikasi, dan inferensi prediksi
├── ui/               visualisasi Plotly, format angka, dan halaman dashboard
├── app.py            titik masuk aplikasi Streamlit
├── config.py         konfigurasi path, fitur, threshold, dan hyperparameter
└── requirements.txt  daftar dependensi
```

## Menjalankan Secara Lokal

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
streamlit run app.py
```

## Catatan

- Dataset saham mencakup periode 1 September 2021 – 5 November 2026 (1.246 hari bursa), dengan data uji sebanyak **250 sequence** (panjang jendela 5 hari) dan ambang batas klasifikasi **0,5**.
- Versi library pada `requirements.txt` dikunci agar sesuai dengan lingkungan deployment.
- Prediksi hari berikutnya dihitung dari lima hari data terakhir pada dataset, bukan dari data pasar *real-time*.
- Dashboard ini merupakan hasil penelitian akademik dan **bukan** saran atau acuan pengambilan keputusan investasi.

## Penulis

Muhammad Gumelar Fajari — Informatika, Universitas Gunadarma, 2026
