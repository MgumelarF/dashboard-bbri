import streamlit as st

from config import DATE_COL, HYPERPARAMETER, MODELS
from core.data_loader import info_kekosongan_berita, load_dataset
from core.evaluation import evaluasi_model, ringkasan_sentimen
from ui.charts import grafik_prediksi_klasifikasi, grafik_sentimen
from ui.formatting import fmt_persen, fmt_tanggal


def _tampilkan_konfigurasi_model(inline=False):
    st.subheader("Konfigurasi model")
    if inline:
        cols = st.columns(4)
        for col, (nama, nilai) in zip(cols, HYPERPARAMETER.items()):
            with col:
                with st.container(border=True):
                    st.metric(nama, nilai)
    else:
        c1, c2 = st.columns(2)
        items = list(HYPERPARAMETER.items())
        with c1:
            with st.container(border=True):
                st.metric(items[0][0], items[0][1])
            with st.container(border=True):
                st.metric(items[2][0], items[2][1])
        with c2:
            with st.container(border=True):
                st.metric(items[1][0], items[1][1])
            with st.container(border=True):
                st.metric(items[3][0], items[3][1])


def _tampilkan_metrik_klasifikasi(metrik: dict):
    st.subheader("Metrik evaluasi")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.metric("Akurasi", fmt_persen(metrik["Akurasi"]))
        with st.container(border=True):
            st.metric("Recall", fmt_persen(metrik["Recall"]))
    with c2:
        with st.container(border=True):
            st.metric("Presisi", fmt_persen(metrik["Presisi"]))
        with st.container(border=True):
            st.metric("F1-Score", fmt_persen(metrik["F1-Score"]))


def _tampilkan_confusion_matrix(metrik: dict):
    st.subheader("Confusion matrix")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.metric("TP (True Positive)", metrik["TP"])
            st.caption("Aktual: Naik, Pred: Naik")
        with st.container(border=True):
            st.metric("FP (False Positive)", metrik["FP"])
            st.caption("Aktual: Turun, Pred: Naik")
    with c2:
        with st.container(border=True):
            st.metric("FN (False Negative)", metrik["FN"])
            st.caption("Aktual: Naik, Pred: Turun")
        with st.container(border=True):
            st.metric("TN (True Negative)", metrik["TN"])
            st.caption("Aktual: Turun, Pred: Turun")
    st.caption("Baris: aktual | Kolom: prediksi | Threshold 0,5")


def _tabel_rincian_harian(df_uji):
    tabel = df_uji[[DATE_COL, "Close", "Pred_Status", "sentiment_score", "news_count"]].copy()
    tabel["Prediksi"] = tabel["Pred_Status"].map({1: "Naik (1)", 0: "Turun/Tetap (0)"})
    tabel = tabel.rename(columns={
        DATE_COL: "Tanggal",
        "Close": "Close (Rp)",
        "sentiment_score": "Sentimen",
        "news_count": "Berita",
    })
    tabel = tabel[["Tanggal", "Close (Rp)", "Prediksi", "Sentimen", "Berita"]]
    tabel = tabel.sort_values("Tanggal", ascending=False)

    st.dataframe(
        tabel,
        hide_index=True,
        height=280,
        column_config={
            "Tanggal": st.column_config.DateColumn("Tanggal", format="DD MMM YYYY"),
            "Close (Rp)": st.column_config.NumberColumn("Close (Rp)", format="Rp %,.0f"),
            "Prediksi": st.column_config.TextColumn("Prediksi"),
            "Sentimen": st.column_config.NumberColumn("Sentimen", format="%.2f"),
            "Berita": st.column_config.NumberColumn("Berita", format="%d"),
        },
    )
    st.caption("Dapat diurutkan dan diunduh (CSV)")


def _tampilkan_baseline():
    cfg = MODELS["baseline"]
    hasil = evaluasi_model("baseline")
    df_uji = hasil["df_uji"]

    kiri, kanan = st.columns([1.6, 1])
    with kiri:
        st.subheader("Grafik harga Close vs prediksi (data testing)")
        st.plotly_chart(
            grafik_prediksi_klasifikasi(df_uji, cfg["label"]),
            key="grafik_baseline",
            use_container_width=True,
        )
        _tampilkan_konfigurasi_model(inline=True)
        st.caption(f"Fitur masukan ({len(cfg['features'])}): {', '.join(cfg['features'])}")

    with kanan:
        _tampilkan_metrik_klasifikasi(hasil["metrik"])
        _tampilkan_confusion_matrix(hasil["metrik"])


def _tampilkan_hybrid():
    cfg = MODELS["hybrid"]
    hasil = evaluasi_model("hybrid")
    df_uji = hasil["df_uji"]
    info_kosong = info_kekosongan_berita()

    kiri, kanan = st.columns([1.5, 1.1])

    with kiri:
        st.subheader("Grafik harga Close vs prediksi")
        st.plotly_chart(
            grafik_prediksi_klasifikasi(df_uji, cfg["label"]),
            key="grafik_hybrid",
            use_container_width=True,
        )
        st.subheader("Rincian data harian")
        _tabel_rincian_harian(df_uji)

    with kanan:
        _tampilkan_konfigurasi_model(inline=False)
        _tampilkan_metrik_klasifikasi(hasil["metrik"])
        _tampilkan_confusion_matrix(hasil["metrik"])

        st.subheader("Sentimen berita (periode data testing)")
        ringkas = ringkasan_sentimen(df_uji)
        p1, p2, p3 = st.columns(3)
        with p1:
            with st.container(border=True):
                st.metric("Positif", fmt_persen(ringkas["positif"]))
        with p2:
            with st.container(border=True):
                st.metric("Netral", fmt_persen(ringkas["netral"]))
        with p3:
            with st.container(border=True):
                st.metric("Negatif", fmt_persen(ringkas["negatif"]))

        st.plotly_chart(
            grafik_sentimen(df_uji[DATE_COL], df_uji["sentiment_score"], df_uji["news_count"]),
            key="grafik_sentimen",
            use_container_width=True,
        )
        st.caption(
            f"Data sentimen tersedia sampai {fmt_tanggal(info_kosong['tanggal_berita_terakhir'])}, "
            f"{info_kosong['hari_kosong_beruntun']} hari sebelum data harga terakhir "
            f"({fmt_tanggal(info_kosong['tanggal_data_terakhir'])}). Hari tanpa data berita "
            "dihitung sebagai skor sentimen netral (0)."
        )


def tampilkan_analisis(model_key: str):
    if model_key == "baseline":
        _tampilkan_baseline()
    else:
        _tampilkan_hybrid()
