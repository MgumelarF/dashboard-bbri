import streamlit as st

from config import DATE_COL, THRESHOLD
from core.prediction import prediksi_hari_berikutnya
from ui.formatting import fmt_persen, fmt_rp, fmt_tanggal


def tampilkan_prediksi_harian():
    pred_hyb = prediksi_hari_berikutnya("hybrid")
    pred_base = prediksi_hari_berikutnya("baseline")

    tgl_terakhir = pred_hyb["tanggal_data_terakhir"]

    st.subheader("Prediksi hari bursa berikutnya (t+1)")
    st.caption(f"Berdasarkan 5 hari perdagangan terakhir | data terakhir: {fmt_tanggal(tgl_terakhir)}")

    # 1. Alur 5 Tahapan Inferensi (Sesuai Wireframe)
    st.markdown("---")
    cols_step = st.columns(5)
    steps = [
        "**1. Ambil window 5x7**",
        "**2. Normalisasi (scaler)**",
        "**3. Tensor (1, 5, 7)**",
        "**4. Inferensi Bi-LSTM**",
        "**5. Threshold 0,5**",
    ]
    for col, step_text in zip(cols_step, steps):
        with col:
            with st.container(border=True):
                st.markdown(f"<div style='text-align: center;'>{step_text}</div>", unsafe_allow_html=True)
    st.markdown("---")

    # 2. Dua Kolom Utama (Jendela Input vs Hasil Model Hybrid)
    kiri, kanan = st.columns([1.5, 1])

    with kiri:
        st.subheader("Jendela input: 5 hari terakhir")
        df_5 = pred_hyb["df_last_5"].copy()

        # Format tampilan tabel
        df_5_display = df_5.rename(columns={
            DATE_COL: "Tanggal",
            "sentiment_score": "sentiment",
        })

        st.dataframe(
            df_5_display[["Tanggal", "Close", "High", "Low", "Open", "Volume", "news_count", "sentiment"]],
            hide_index=True,
            column_config={
                "Tanggal": st.column_config.DateColumn("Tanggal", format="DD MMM YYYY"),
                "Close": st.column_config.NumberColumn("Close", format="Rp %,.0f"),
                "High": st.column_config.NumberColumn("High", format="Rp %,.0f"),
                "Low": st.column_config.NumberColumn("Low", format="Rp %,.0f"),
                "Open": st.column_config.NumberColumn("Open", format="Rp %,.0f"),
                "Volume": st.column_config.NumberColumn("Volume", format="%,.0f"),
                "news_count": st.column_config.NumberColumn("news_count", format="%d"),
                "sentiment": st.column_config.NumberColumn("sentiment", format="%.2f"),
            },
        )
        st.caption("Model baseline memakai 5 kolom pertama (5x5)")

    with kanan:
        st.subheader("Hasil model hybrid")

        # Kartu Status Utama (Naik vs Turun)
        with st.container(border=True):
            if pred_hyb["is_naik"]:
                st.success(f"### {pred_hyb['status']}")
                st.caption("Model memprediksi harga berpotensi mengalami kenaikan pada penutupan esok hari.")
            else:
                st.error(f"### {pred_hyb['status']}")
                st.caption("Model memprediksi harga berpotensi turun atau mendatar pada penutupan esok hari.")

        # Bar Probabilitas P(Naik) & Garis Threshold 0.5
        with st.container(border=True):
            p_naik = pred_hyb["prob_naik"]
            st.markdown(f"**Probabilitas P(Naik): {p_naik * 100:.2f}%**")
            st.progress(float(min(max(p_naik, 0.0), 1.0)))
            st.caption(f"Ambang batas (*threshold*): {THRESHOLD * 100:.0f}% (garis putus-putus)")

        # Tingkat Keyakinan (Confidence)
        with st.container(border=True):
            st.metric("Tingkat keyakinan model", fmt_persen(pred_hyb["confidence"] * 100))
            st.caption("Dihitung dari selisih probabilitas terhadap jarak ketidakpastian.")

    # 3. Perbandingan Hasil Prediksi Kedua Model (Bawah)
    st.markdown("---")
    st.subheader("Perbandingan hasil prediksi kedua model")
    c_base, c_hyb = st.columns(2)

    with c_base:
        with st.container(border=True):
            st.markdown("#### Baseline")
            st.markdown(f"**Status:** {pred_base['status']}")
            st.markdown(f"**Probabilitas P(Naik):** {pred_base['prob_naik'] * 100:.2f}%")
            st.caption(f"Tingkat keyakinan: {pred_base['confidence'] * 100:.2f}%")

    with c_hyb:
        with st.container(border=True):
            st.markdown("#### Hybrid")
            st.markdown(f"**Status:** {pred_hyb['status']}")
            st.markdown(f"**Probabilitas P(Naik):** {pred_hyb['prob_naik'] * 100:.2f}%")
            st.caption(f"Tingkat keyakinan: {pred_hyb['confidence'] * 100:.2f}%")
