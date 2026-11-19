import streamlit as st

from config import DATE_COL, SEQ_LENGTH
from core.data_loader import load_dataset
from ui.analysis_page import tampilkan_analisis
from ui.comparison_page import tampilkan_perbandingan
from ui.formatting import fmt_angka, fmt_tanggal
from ui.prediction_page import tampilkan_prediksi_harian

st.set_page_config(
    page_title="Dashboard Prediksi Arah Saham BBRI",
    page_icon="📈",
    layout="wide",
)

st.title("Dashboard prediksi arah saham BBRI")
st.caption("Bi-LSTM baseline dan hybrid sentimen berita")

tab_base, tab_hybrid, tab_banding, tab_pred = st.tabs(
    ["Analisis baseline", "Analisis hybrid", "Perbandingan", "Prediksi hari berikutnya"]
)

with tab_base:
    tampilkan_analisis("baseline")
with tab_hybrid:
    tampilkan_analisis("hybrid")
with tab_banding:
    tampilkan_perbandingan()
with tab_pred:
    tampilkan_prediksi_harian()

df = load_dataset()
st.divider()
kiri, kanan = st.columns([3, 1])
kiri.caption(
    f"BBRI.JK, {fmt_tanggal(df[DATE_COL].min())} sampai "
    f"{fmt_tanggal(df[DATE_COL].max())} · Hasil prediksi merupakan bahan pertimbangan, bukan jaminan hasil investasi"
)
kanan.caption("© 2026 Muhammad Gumelar Fajari")
