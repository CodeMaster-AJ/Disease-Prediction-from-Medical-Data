import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# Page config
# -------------------------------
st.set_page_config(
    page_title="Diabetes Disease Prediction",
    page_icon="🩺",
    layout="centered",
)

# -------------------------------
# Load model
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load("models/diabetes_model.pkl")

model = load_model()

# -------------------------------
# Sidebar
# -------------------------------
st.sidebar.title("Diabetes Disease Prediction")
st.sidebar.markdown("---")
st.sidebar.subheader("Project Info")
st.sidebar.write("**Tech Stack:** Python, Pandas, Scikit-learn, Streamlit")
st.sidebar.write("**Model:** RandomForestClassifier")
st.sidebar.write("**Dataset:** PIMA Indian Diabetes Dataset")
st.sidebar.write("**Target:** Outcome (0 = No Diabetes, 1 = Diabetes)")
st.sidebar.markdown("---")
st.sidebar.write("**CodeAlpha Internship - Task 4**")
st.sidebar.write("Disease Prediction from Medical Data")

# -------------------------------
# Main UI
# -------------------------------
st.title("🩺 Diabetes Disease Prediction")
st.markdown(
    """
    This app predicts whether a person is likely to have diabetes based on
    diagnostic measurements. Enter the patient's health details below and
    click **Predict** to see the result.
    """
)
st.markdown("---")

# -------------------------------
# Input fields
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Pregnancies", min_value=0, max_value=20, value=1, step=1
    )
    glucose = st.number_input(
        "Glucose Level", min_value=0, max_value=300, value=120, step=1
    )
    blood_pressure = st.number_input(
        "Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70, step=1
    )
    skin_thickness = st.number_input(
        "Skin Thickness (mm)", min_value=0, max_value=100, value=20, step=1
    )

with col2:
    insulin = st.number_input(
        "Insulin (mu U/ml)", min_value=0, max_value=1000, value=80, step=1
    )
    bmi = st.number_input(
        "BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1
    )
    dpf = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        max_value=3.0,
        value=0.5,
        step=0.01,
        format="%.2f",
    )
    age = st.number_input(
        "Age (years)", min_value=0, max_value=120, value=30, step=1
    )

st.markdown("---")

# -------------------------------
# Predict button
# -------------------------------
if st.button("Predict", type="primary"):
    input_data = pd.DataFrame(
        [
            [
                pregnancies,
                glucose,
                blood_pressure,
                skin_thickness,
                insulin,
                bmi,
                dpf,
                age,
            ]
        ],
        columns=[
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
        ],
    )

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("⚠️ The person is likely to have Diabetes.")
    else:
        st.success("✅ The person is not likely to have Diabetes.")
