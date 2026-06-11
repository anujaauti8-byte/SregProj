import streamlit as st
import joblib
import numpy as np

# Load the trained model
model = joblib.load("regression_model.joblib")

# Page Configuration
st.set_page_config(
    page_title="Package Predictor",
    page_icon="🎓",
    layout="centered"
)

# App Title
st.title("🎓 Student Package Predictor")
st.write("Enter your CGPA to predict the expected placement package.")

# User Input
cgpa = st.number_input(
    "Enter CGPA",
    min_value=0.0,
    max_value=10.0,
    value=7.0,
    step=0.01
)

# Prediction
if st.button("Predict Package"):
    try:
        # Prepare input data
        input_data = np.array([[cgpa]])

        # Predict
        predicted_package = model.predict(input_data)

        # Convert prediction to a single float value
        prediction = float(np.array(predicted_package).flatten()[0])

        # Display result
        st.success(f"💼 Predicted Package: {prediction:.2f} LPA")

    except Exception as e:
        st.error(f"Error: {e}")

# Footer
st.markdown("---")
st.caption("Built with Streamlit and Machine Learning")