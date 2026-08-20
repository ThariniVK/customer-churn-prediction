
import streamlit as st
import pandas as pd
import joblib

model= joblib.load("model.pkl")

st.title("Customer Churn Prediction")

st.write(
    "Enter customer information below to predict whether the customer is likely to churn."
)

#All 8 features 

#number input for age
col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=40
    )

col5, col6 = st.columns(2)

with col5:
    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

with col2:
    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=100,
        value=12
    )

col3, col4 = st.columns(2)

with col3:
    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

with col4:
    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=1000.0
    )

with col6:
    contract_type = st.selectbox(
        "Contract Type",
        ["Month-to-Month", "One-Year", "Two-Year"]
    )

col7, col8 = st.columns(2)

with col7:
    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber Optic", "Missing"]
    )

with col8:
    tech_support = st.selectbox(
        "Tech Support",
        ["No", "Yes"]
    )

gender_encoded = 1 if gender == "Male" else 0

input_data = pd.DataFrame({
    "Age": [age],
    "Tenure": [tenure],
    "MonthlyCharges": [monthly_charges],
    "TotalCharges": [total_charges],
    "Gender": [gender_encoded],
    "ContractType": [contract_type],
    "InternetService": [internet_service],
    "TechSupport": [tech_support]
})


if st.button("Predict Churn"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(" High Churn Risk")
        st.write("The model predicts that this customer is likely to churn.")
    else:
        st.success(" Low Churn Risk")
        st.write("The model predicts that this customer is likely to stay.")

    st.write(f"Estimated churn probability: **{probability:.1%}**")

st.divider()

st.subheader("About this prediction")

st.write(
    "The prediction is based on patterns learned from the customer data "
    "used to train the Random Forest model. The estimated churn probability "
    "should be treated as a model estimate rather than a guarantee of what "
    "the customer will actually do."
)