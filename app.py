# -*- coding: utf-8 -*-
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "rf_model.pkl"

SELECTED_FEATURES = ["NEU", "UA", "GLB", "PA", "PLR"]
FILL_VALUES = {
    "NEU": 5.35,
    "UA": 272.5,
    "GLB": 27.0,
    "PA": 175.0,
    "PLR": 170.43307086614152,
}


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "rf_model.pkl was not found. Please upload app.py, requirements.txt, "
            "runtime.txt, and rf_model.pkl to the same GitHub repository folder."
        )
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def build_input_frame(values):
    data = pd.DataFrame([{feature: values.get(feature, np.nan) for feature in SELECTED_FEATURES}])
    data = data.replace("-----", np.nan)
    for feature in SELECTED_FEATURES:
        data[feature] = pd.to_numeric(data[feature], errors="coerce")
    return data.fillna(FILL_VALUES)


def predict_probability(model, values):
    model_input = build_input_frame(values)
    probability = float(model.predict_proba(model_input)[:, 1][0])
    return probability, model_input


def classify_risk(probability):
    if probability < 0.30:
        return "Low risk", "success"
    if probability < 0.60:
        return "Moderate risk", "warning"
    return "High risk", "error"


st.set_page_config(
    page_title="P. aeruginosa FQ Resistance Risk",
    page_icon="🔬",
    layout="centered",
)

st.title("P. aeruginosa Fluoroquinolone Resistance Risk Predictor")
st.caption("Random Forest model based on five laboratory indicators.")

with st.sidebar:
    st.header("Model Variables")
    st.write("NEU, UA, GLB, PA, PLR")
    st.info("This web app is for research demonstration and clinical decision support only.")

try:
    model = load_model()
except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()

with st.form("prediction_form"):
    st.subheader("Enter Laboratory Values")
    col1, col2 = st.columns(2)

    with col1:
        neu = st.number_input("NEU", min_value=0.0, value=5.35, step=0.1, help="Neutrophil absolute count")
        ua = st.number_input("UA", min_value=0.0, value=272.5, step=1.0, help="Uric acid")
        glb = st.number_input("GLB", min_value=0.0, value=27.0, step=0.1, help="Globulin")

    with col2:
        pa = st.number_input("PA", min_value=0.0, value=175.0, step=1.0, help="Prealbumin")
        plr = st.number_input("PLR", min_value=0.0, value=170.43, step=1.0, help="Platelet-to-lymphocyte ratio")

    submitted = st.form_submit_button("Predict Risk")

if submitted:
    values = {
        "NEU": neu,
        "UA": ua,
        "GLB": glb,
        "PA": pa,
        "PLR": plr,
    }
    probability, model_input = predict_probability(model, values)
    risk_label, message_type = classify_risk(probability)

    st.metric("Predicted Resistance Risk", f"{probability:.1%}")
    getattr(st, message_type)(f"Risk category: {risk_label}")

    with st.expander("Model input used for prediction"):
        st.dataframe(model_input, use_container_width=True)

st.divider()
st.caption(
    "Disclaimer: This tool is intended for research demonstration only and does not "
    "replace microbiological testing or clinical judgement."
)
