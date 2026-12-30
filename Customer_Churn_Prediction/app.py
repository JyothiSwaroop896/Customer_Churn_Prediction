# Customer Churn Prediction Application

import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# 2. Load Saved Model
# --------------------------------

@st.cache_resource
def load_model():
    package = joblib.load("models/best_churn_model.pkl")
    return package["model"], package["features"]

model, feature_names = load_model()

# --------------------------------
# 3. Application Title
# --------------------------------

st.title("📊 Telecom Customer Churn Prediction")

st.write(
    "Predict whether a telecom customer is likely "
    "to leave the company using Machine Learning."
)

st.divider()

# --------------------------------
# 4. Customer Input Form
# --------------------------------

st.subheader("Enter Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen", [0, 1]
    )

    partner = st.selectbox(
        "Has Partner?", ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Has Dependents?", ["Yes", "No"]
    )

    tenure = st.slider(
        "Tenure (Months)", 0, 72, 12
    )

with col2:
    phone = st.selectbox(
        "Phone Service", ["Yes", "No"]
    )

    multiple = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

with col3:
    device = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    tech = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

# --------------------------------
# 5. Create Customer Data
# --------------------------------

if st.button("Predict Customer Churn", type="primary"):

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": tech,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment
    }])

    # Feature engineering
    customer["TenureGroup"] = pd.cut(
        customer["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-72 Months"
        ]
    )

    # One-hot encoding
    customer_encoded = pd.get_dummies(
        customer,
        drop_first=True,
        dtype=int
    )

    # Match training features
    customer_encoded = customer_encoded.reindex(
        columns=feature_names,
        fill_value=0
    )

    # --------------------------------
    # 6. Make Prediction
    # --------------------------------

    prediction = model.predict(customer_encoded)[0]

    probability = model.predict_proba(
        customer_encoded
    )[0][1]

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:

        st.error(
            "⚠️ This customer is predicted to churn!"
        )

        st.write(
            "**Business Recommendation:** "
            "Offer a personalized retention discount, "
            "improve customer support, and encourage "
            "a longer-term contract."
        )

    else:

        st.success(
            "✅ This customer is predicted to stay!"
        )

        st.write(
            "**Business Recommendation:** "
            "Continue providing good service and "
            "maintain customer engagement."
        )

    st.progress(float(probability))

    st.caption(
        "Predictions are based on the trained "
        "machine learning model."
    )
