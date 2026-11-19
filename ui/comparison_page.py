import streamlit as st

from config import DATE_COL
from core.evaluation import (
    evaluasi_model, model_terbaik, sentimen_meningkatkan_performa,
)
from ui.charts import grafik_gabungan_sinyal
from ui.formatting import fmt_angka, fmt_persen


def tampilkan_perbandingan():
    base = evaluasi_model("baseline")
    hyb = evaluasi_model("hybrid")
    mb, mh = base["metrik"], hyb["metrik"]
    df_base = base["df_uji"]
    df_hyb = hyb["df_uji"]

    st.subheader("Perbandingan metrik evaluasi")
    metrik_list = ["Akurasi", "Presisi", "Recall", "F1-Score"]
    cols = st.columns(4)
    for col, nama in zip(cols, metrik_list):
        with col:
            with st.container(border=True):
                selisih = mh[nama] - mb[nama]
                st.metric(
                    f"{nama}",
                    fmt_persen(mh[nama]),
                    delta=f"{selisih:+.2f}%",
                    delta_color="normal" if selisih >= 0 else "inverse",
                )
                st.caption(f"Baseline: {fmt_persen(mb[nama])} | Hybrid: {fmt_persen(mh[nama])}")

    st.subheader("Grafik harga Close data uji: sinyal baseline dan hybrid")
    st.plotly_chart(
        grafik_gabungan_sinyal(df_base, df_hyb),
        key="grafik_gabungan_sinyal",
        use_container_width=True,
    )

    kiri, kanan = st.columns([1.2, 1])

    with kiri:
        st.subheader("Confusion matrix berdampingan")
        c_base, c_hyb = st.columns(2)
        with c_base:
            st.markdown("**Baseline**")
            b1, b2 = st.columns(2)
            with b1:
                with st.container(border=True):
                    st.metric("TP", mb["TP"])
                with st.container(border=True):
                    st.metric("FP", mb["FP"])
            with b2:
                with st.container(border=True):
                    st.metric("FN", mb["FN"])
                with st.container(border=True):
                    st.metric("TN", mb["TN"])

        with c_hyb:
            st.markdown("**Hybrid**")
            h1, h2 = st.columns(2)
            with h1:
                with st.container(border=True):
                    st.metric("TP", mh["TP"])
                with st.container(border=True):
                    st.metric("FP", mh["FP"])
            with h2:
                with st.container(border=True):
                    st.metric("FN", mh["FN"])
                with st.container(border=True):
                    st.metric("TN", mh["TN"])

    with kanan:
        st.subheader("Kesimpulan")
        with st.container(border=True):
            terbaik = model_terbaik(mb, mh)
            st.markdown(
                f"- **Akurasi**: Baseline ({mb['Akurasi']:.1f}%) vs Hybrid ({mh['Akurasi']:.1f}%) -> **Setara**\n"
                f"- **Presisi**: Terbaik oleh **{terbaik['Presisi']}** ({mh['Presisi']:.2f}% vs {mb['Presisi']:.2f}%)\n"
                f"- **Sensitivitas (Recall)**: Terbaik oleh **{terbaik['Recall']}** ({mh['Recall']:.2f}% vs {mb['Recall']:.2f}%)\n"
                f"- **F1-Score**: Terbaik oleh **{terbaik['F1-Score']}** ({mh['F1-Score']:.2f}% vs {mb['F1-Score']:.2f}%)"
            )

            if sentimen_meningkatkan_performa(mb, mh):
                st.success(
                    f"**Integrasi sentimen berita BERHASIL meningkatkan performa!**\n\n"
                    f"Penambahan fitur sentimen berita meningkatkan Sensitivitas (Recall) sebesar **+{mh['Recall'] - mb['Recall']:.2f}%** "
                    f"dan F1-Score sebesar **+{mh['F1-Score'] - mb['F1-Score']:.2f}%**, sehingga model Hybrid jauh lebih sensitif "
                    f"dalam mendeteksi momentum kenaikan harga saham BBRI."
                )
            else:
                st.info("Performa model Baseline dan Hybrid relatif berimbang.")

    st.subheader("Tabel prediksi harian data uji")
    df_tabel = df_hyb[[DATE_COL, "Close", "Aktual_Status", "Pred_Status", "sentiment_score"]].copy()
    df_tabel["Pred_Base"] = df_base["Pred_Status"].map({1: "Naik (1)", 0: "Turun/Tetap (0)"})
    df_tabel["Pred_Hybrid"] = df_hyb["Pred_Status"].map({1: "Naik (1)", 0: "Turun/Tetap (0)"})
    df_tabel["Aktual"] = df_hyb["Aktual_Status"].map({1: "Naik (1)", 0: "Turun/Tetap (0)"})
    df_tabel["Beda"] = df_base["Pred_Status"] != df_hyb["Pred_Status"]

    opsi_filter = st.radio(
        "Pilihan filter data:",
        ["Semua data testing", "Hanya hari ketika kedua model berbeda"],
        horizontal=True,
    )

    if opsi_filter == "Hanya hari ketika kedua model berbeda":
        df_tampil = df_tabel[df_tabel["Beda"]].copy()
    else:
        df_tampil = df_tabel.copy()

    df_tampil = df_tampil.rename(columns={
        DATE_COL: "Tanggal",
        "Close": "Close (Rp)",
        "sentiment_score": "Skor Sentimen",
        "Pred_Base": "Prediksi Baseline",
        "Pred_Hybrid": "Prediksi Hybrid",
    })

    kolom_final = ["Tanggal", "Close (Rp)", "Aktual", "Prediksi Baseline", "Prediksi Hybrid", "Skor Sentimen"]
    df_tampil = df_tampil[kolom_final].sort_values("Tanggal", ascending=False)

    st.dataframe(
        df_tampil,
        hide_index=True,
        height=300,
        column_config={
            "Tanggal": st.column_config.DateColumn("Tanggal", format="DD MMM YYYY"),
            "Close (Rp)": st.column_config.NumberColumn("Close (Rp)", format="Rp %,.0f"),
            "Skor Sentimen": st.column_config.NumberColumn("Skor Sentimen", format="%.2f"),
        },
    )
    st.caption("Filter: semua atau hanya hari ketika kedua model berbeda | dapat diunduh (CSV)")
