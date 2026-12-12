import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered",
)

# Load trained imputer and logistic regression model
@st.cache_resource
def load_bundle():
    return joblib.load("diabetes_lr_model.pkl")

bundle = load_bundle()
imputer = bundle["imputer"]
model = bundle["model"]
feature_names = bundle["features"]

st.title("🩺 Diabetes Prediction App (Logistic Regression)")
st.write(
    "Enter patient diagnostic measurements below to estimate the probability of diabetes."
)

st.sidebar.header("Model Settings")
threshold = st.sidebar.slider(
    "Classification Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help="Lower the threshold to increase sensitivity (recall) for catching positive cases.",
)

# Interactive input form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2, step=1)
        glucose = st.number_input("Glucose (mg/dL)", min_value=0.0, max_value=300.0, value=120.0, step=1.0)
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=120.0, value=23.0, step=1.0)

    with col2:
        insulin = st.number_input("Insulin (mu U/ml)", min_value=0.0, max_value=900.0, value=80.0, step=1.0)
        bmi = st.number_input("BMI (kg/m²)", min_value=0.0, max_value=80.0, value=32.0, step=0.1)
        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.47,
            step=0.01,
            format="%.3f",
        )
        age = st.number_input("Age (years)", min_value=18, max_value=120, value=33, step=1)

    submitted = st.form_submit_button("Predict Diabetes Risk", use_container_width=True)

if submitted:
    # Build DataFrame matching training columns
    input_df = pd.DataFrame(
        [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]],
        columns=feature_names,
    )

    # Match training preprocessing: treat 0s in clinical columns as missing (NaN) before imputing
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    input_df[zero_cols] = input_df[zero_cols].replace(0, np.nan)

    # Apply the fitted training median imputer
    input_imputed = imputer.transform(input_df)

    # Predict probability and apply decision threshold
    prob_positive = float(model.predict_proba(input_imputed)[0, 1])
    prediction = int(prob_positive >= threshold)

    st.divider()
    st.subheader("Prediction Result")

    m1, m2 = st.columns(2)
    m1.metric("Predicted Class", "Diabetic (1)" if prediction == 1 else "Non-Diabetic (0)")
    m2.metric("Diabetes Probability", f"{prob_positive * 100:.2f}%")

    st.progress(min(max(prob_positive, 0.0), 1.0))

    if prediction == 1:
        st.error(
            f"High risk detected (probability **{prob_positive:.2%}** ≥ threshold **{threshold:.2f}**). "
            "Clinical follow-up is recommended."
        )
    else:
        st.success(
            f"Low risk detected (probability **{prob_positive:.2%}** < threshold **{threshold:.2f}**)."
        )