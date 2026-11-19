import numpy as np
import pandas as pd
import streamlit as st

from config import DATE_COL, MODELS, SEQ_LENGTH, TARGET_COL, THRESHOLD
from core.data_loader import (
    load_dataset, load_feature_columns, load_keras_model, load_scaler,
)


@st.cache_data(show_spinner="Menjalankan inferensi prediksi hari berikutnya...")
def prediksi_hari_berikutnya(model_key: str) -> dict:
    cfg = MODELS[model_key]
    model = load_keras_model(model_key)
    scaler = load_scaler()
    columns = load_feature_columns()
    df = load_dataset()

    df_last_5 = df.tail(SEQ_LENGTH).copy()

    # Normalisasi fitur masukan dengan scaler terlatih
    scaled = scaler.transform(df_last_5[columns])
    df_scaled = pd.DataFrame(scaled, columns=columns)

    fitur = cfg["features"]
    X = df_scaled[fitur].to_numpy().reshape(1, SEQ_LENGTH, len(fitur))

    # Inferensi model Bi-LSTM
    prob_raw = model.predict(X, verbose=0)[0][0]
    prob_naik = float(np.clip(prob_raw, 0.0, 1.0))

    is_naik = prob_naik >= THRESHOLD
    status = "NAIK (Bullish)" if is_naik else "TURUN / TETAP (Bearish)"
    confidence = prob_naik if is_naik else (1.0 - prob_naik)

    return {
        "model_label": cfg["label"],
        "status": status,
        "is_naik": is_naik,
        "prob_naik": prob_naik,
        "confidence": confidence,
        "df_last_5": df_last_5,
        "harga_terakhir": float(df[TARGET_COL].iloc[-1]),
        "tanggal_data_terakhir": df[DATE_COL].iloc[-1],
    }
