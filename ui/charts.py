import numpy as np
import pandas as pd
import plotly.graph_objects as go

WARNA = {
    "harga": "#1E3A8A",       # Biru tua untuk harga Close
    "benar": "#16A34A",       # Hijau untuk prediksi benar
    "salah": "#DC2626",       # Merah untuk prediksi salah
    "baseline": "#EA580C",    # Oranye untuk baseline
    "hybrid": "#2563EB",      # Biru terang untuk hybrid
}


def grafik_prediksi_klasifikasi(df_uji: pd.DataFrame, label_model: str):
    """
    Grafik harga Close data uji dengan penanda (marker) prediksi benar vs salah.
    """
    fig = go.Figure()

    # 1. Garis Harga Penutupan (Close)
    fig.add_trace(go.Scatter(
        x=df_uji["Date"],
        y=df_uji["Close"],
        mode="lines",
        name="Harga Close Aktual",
        line=dict(color=WARNA["harga"], width=2),
        hoverinfo="skip",
    ))

    # 2. Penanda Prediksi Benar
    df_benar = df_uji[df_uji["Pred_Benar"]]
    if not df_benar.empty:
        fig.add_trace(go.Scatter(
            x=df_benar["Date"],
            y=df_benar["Close"],
            mode="markers",
            name=f"Prediksi Benar ({len(df_benar)})",
            marker=dict(symbol="circle", size=7, color=WARNA["benar"], opacity=0.85),
            customdata=np.stack([
                df_benar["Aktual_Status"].map({1: "Naik", 0: "Turun/Tetap"}),
                df_benar["Pred_Status"].map({1: "Naik", 0: "Turun/Tetap"}),
                df_benar["Pred_Prob"] * 100,
            ], axis=-1),
            hovertemplate=(
                "<b>%{x|%d %b %Y}</b><br>"
                "Close: Rp %{y:,.0f}<br>"
                "Aktual: %{customdata[0]}<br>"
                f"Prediksi {label_model}: %{{customdata[1]}} (%{{customdata[2]:.1f}}%)<br>"
                "<span style='color:green;'><b>[BENAR] Prediksi Tepat</b></span><extra></extra>"
            ),
        ))

    # 3. Penanda Prediksi Salah
    df_salah = df_uji[~df_uji["Pred_Benar"]]
    if not df_salah.empty:
        fig.add_trace(go.Scatter(
            x=df_salah["Date"],
            y=df_salah["Close"],
            mode="markers",
            name=f"Prediksi Salah ({len(df_salah)})",
            marker=dict(symbol="x", size=8, color=WARNA["salah"], line=dict(width=2, color=WARNA["salah"])),
            customdata=np.stack([
                df_salah["Aktual_Status"].map({1: "Naik", 0: "Turun/Tetap"}),
                df_salah["Pred_Status"].map({1: "Naik", 0: "Turun/Tetap"}),
                df_salah["Pred_Prob"] * 100,
            ], axis=-1),
            hovertemplate=(
                "<b>%{x|%d %b %Y}</b><br>"
                "Close: Rp %{y:,.0f}<br>"
                "Aktual: %{customdata[0]}<br>"
                f"Prediksi {label_model}: %{{customdata[1]}} (%{{customdata[2]:.1f}}%)<br>"
                "<span style='color:red;'><b>[SALAH] Prediksi Meleset</b></span><extra></extra>"
            ),
        ))

    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(
            title="Tanggal Perdagangan",
            rangeslider=dict(visible=True, thickness=0.08),
            type="date",
        ),
        yaxis=dict(title="Harga Penutupan (Rp)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="closest",
    )
    return fig


def grafik_gabungan_sinyal(df_base: pd.DataFrame, df_hyb: pd.DataFrame):
    """
    Grafik harga Close data uji membandingkan sinyal prediksi Baseline vs Hybrid.
    """
    fig = go.Figure()

    # Garis Harga Aktual
    fig.add_trace(go.Scatter(
        x=df_base["Date"],
        y=df_base["Close"],
        mode="lines",
        name="Harga Close Aktual",
        line=dict(color=WARNA["harga"], width=2.5),
    ))

    # Sinyal Beli (Prediksi Naik) Baseline
    base_up = df_base[df_base["Pred_Status"] == 1]
    fig.add_trace(go.Scatter(
        x=base_up["Date"],
        y=base_up["Close"],
        mode="markers",
        name=f"Sinyal Naik Baseline ({len(base_up)})",
        marker=dict(symbol="triangle-up", size=8, color=WARNA["baseline"]),
        hovertemplate="Baseline: Sinyal NAIK (P: %{customdata:.1f}%)<extra></extra>",
        customdata=base_up["Pred_Prob"] * 100,
    ))

    # Sinyal Beli (Prediksi Naik) Hybrid
    hyb_up = df_hyb[df_hyb["Pred_Status"] == 1]
    fig.add_trace(go.Scatter(
        x=hyb_up["Date"],
        y=hyb_up["Close"],
        mode="markers",
        name=f"Sinyal Naik Hybrid ({len(hyb_up)})",
        marker=dict(symbol="circle-open", size=10, line=dict(width=2, color=WARNA["hybrid"])),
        hovertemplate="Hybrid: Sinyal NAIK (P: %{customdata:.1f}%)<extra></extra>",
        customdata=hyb_up["Pred_Prob"] * 100,
    ))

    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(
            title="Tanggal Perdagangan",
            rangeslider=dict(visible=True, thickness=0.08),
            type="date",
        ),
        yaxis=dict(title="Harga Penutupan (Rp)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="closest",
    )
    return fig


def grafik_sentimen(tanggal, sentiment_score, news_count):
    warna = [
        "#16A34A" if v > 0 else ("#DC2626" if v < 0 else "#9CA3AF")
        for v in sentiment_score
    ]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=tanggal, y=sentiment_score, name="Skor sentimen",
        marker_color=warna,
    ))
    fig.add_trace(go.Scatter(
        x=tanggal, y=news_count, name="Jumlah berita",
        line=dict(color="#7C3AED", width=1.5), yaxis="y2",
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=10, b=10),
        yaxis=dict(title="Skor sentimen", range=[-1.1, 1.1]),
        yaxis2=dict(title="Jumlah berita", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
        bargap=0.25,
    )
    return fig
