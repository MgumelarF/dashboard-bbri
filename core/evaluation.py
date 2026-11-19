import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)

from config import DATE_COL, TARGET_COL, THRESHOLD
from core.data_loader import (
    load_dataset, load_feature_columns, load_keras_model, load_scaler,
    load_test_sequences,
)


def hitung_metrik_klasifikasi(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = float(accuracy_score(y_true, y_pred) * 100)
    prec = float(precision_score(y_true, y_pred, zero_division=0) * 100)
    rec = float(recall_score(y_true, y_pred, zero_division=0) * 100)
    f1 = float(f1_score(y_true, y_pred, zero_division=0) * 100)

    return {
        "Akurasi": acc,
        "Presisi": prec,
        "Recall": rec,
        "F1-Score": f1,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "cm": cm,
    }


@st.cache_data(show_spinner="Menghitung evaluasi klasifikasi data testing...")
def evaluasi_model(model_key: str) -> dict:
    model = load_keras_model(model_key)
    X_test, y_test = load_test_sequences(model_key)

    pred_prob = model.predict(X_test, verbose=0).ravel()

    # Pastikan target biner (0 = Turun/Tetap, 1 = Naik)
    # Jika file numpy target masih data regresi lama, hitung otomatis dari perubahan harga Close
    if set(np.unique(y_test)).issubset({0, 1, 0.0, 1.0}):
        y_true = y_test.astype(int)
    else:
        df = load_dataset()
        tail_close = df[TARGET_COL].tail(len(y_test) + 1).values
        y_true = (tail_close[1:] > tail_close[:-1]).astype(int)

    # Klasifikasi status berdasarkan threshold
    y_pred = (pred_prob >= THRESHOLD).astype(int)
    metrik = hitung_metrik_klasifikasi(y_true, y_pred)

    df = load_dataset()
    df_uji = df.tail(len(y_true)).copy().reset_index(drop=True)
    df_uji["Aktual_Status"] = y_true
    df_uji["Pred_Prob"] = pred_prob
    df_uji["Pred_Status"] = y_pred
    df_uji["Pred_Benar"] = (y_true == y_pred)

    return {
        "y_true": y_true,
        "pred_prob": pred_prob,
        "y_pred": y_pred,
        "metrik": metrik,
        "df_uji": df_uji,
    }


def model_terbaik(metrik_base: dict, metrik_hybrid: dict) -> dict:
    # Metrik klasifikasi: semakin tinggi semakin baik
    kategori = ["Akurasi", "Presisi", "Recall", "F1-Score"]
    return {
        k: ("Hybrid" if metrik_hybrid[k] >= metrik_base[k] else "Baseline")
        for k in kategori
    }


def sentimen_meningkatkan_performa(metrik_base: dict, metrik_hybrid: dict) -> bool:
    return (
        metrik_hybrid["Recall"] > metrik_base["Recall"]
        or metrik_hybrid["F1-Score"] > metrik_base["F1-Score"]
    )


def ringkasan_sentimen(df_periode) -> dict:
    s = df_periode["sentiment_score"]
    total = len(s) if len(s) > 0 else 1
    return {
        "positif": float((s > 0).sum()) / total * 100,
        "netral": float((s == 0).sum()) / total * 100,
        "negatif": float((s < 0).sum()) / total * 100,
    }
