import streamlit as st
import tensorflow as tf
import numpy as np
import joblib

# -----------------------------
# LOAD MODEL & SCALER
# -----------------------------
model = tf.keras.models.load_model("diabetes_model.h5")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# TITLE
# -----------------------------

st.title("🩺 Diabetes Prediction System")

st.write("Enter patient details to predict diabetes risk.")

# -----------------------------
# INPUT FIELDS
# -----------------------------

pregnancies = st.number_input("Pregnancies", min_value=0)

glucose = st.number_input("Glucose", min_value=0)

blood_pressure = st.number_input("Blood Pressure", min_value=0)

skin_thickness = st.number_input("Skin Thickness", min_value=0)

insulin = st.number_input("Insulin", min_value=0)

bmi = st.number_input("BMI", min_value=0.0)

diabetes_pedigree = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0
)

age = st.number_input("Age", min_value=1)

# -----------------------------
# PREDICT BUTTON
# -----------------------------

if st.button("Predict"):

    data = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree,
        age
    ]])

    # Scale input
    data = scaler.transform(data)

    # Prediction
    prediction = model.predict(data, verbose=0)

    probability = prediction[0][0]

    if probability > 0.5:
        st.error(
            f"Diabetic Risk Detected ({probability*100:.2f}%)"
        )
    else:
        st.success(
            f"Low Diabetes Risk ({(1-probability)*100:.2f}%)"
        )

    st.write("Raw Prediction:", probability)
