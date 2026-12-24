import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Customer Churn Score", page_icon="📊", layout="centered")

st.title("Customer Churn Prediction")
st.write(
    "Enter customer details to get a churn-related score from the trained "
    "Decision Tree Regressor."
)

MODEL_PATH = Path(__file__).parent / "churn_model.pkl"
COLUMNS_PATH = Path(__file__).parent / "model_columns.pkl"

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    model_columns = joblib.load(COLUMNS_PATH)
    return model, model_columns

if not MODEL_PATH.exists() or not COLUMNS_PATH.exists():
    st.error(
        "Model files are missing. Add churn_model.pkl and model_columns.pkl "
        "to the same GitHub repository as app.py."
    )
    st.stop()

model, model_columns = load_artifacts()

st.subheader("Customer information")

with st.form("customer_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior citizen?", [0, 1],
                                      format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Has partner?", ["Yes", "No"])
        dependents = st.selectbox("Has dependents?", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
        phone_service = st.selectbox("Phone service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])

    with col2:
        device_protection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Monthly charges", min_value=0.0, value=70.0, step=1.0
        )
        total_charges = st.number_input(
            "Total charges", min_value=0.0, value=840.0, step=1.0
        )

    submitted = st.form_submit_button("Predict churn score", type="primary")

if submitted:
    # Match the original dataset's input column names and category labels.
    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }])

    # Apply the same one-hot encoding and column order used during training.
    customer_encoded = pd.get_dummies(customer, drop_first=True, dtype=int)
    customer_encoded = customer_encoded.reindex(
        columns=model_columns, fill_value=0
    )

    score = float(model.predict(customer_encoded)[0])

    st.subheader("Prediction result")
    st.metric("Predicted churn-related score", f"{score:.3f}")

    st.caption(
        "This app uses a Decision Tree Regressor trained on a 0/1 churn target. "
        "The output is a regression score, not a calibrated probability. "
        "It may fall outside the 0 to 1 range."
    )
