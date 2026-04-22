import streamlit as st
import pickle
import pandas as pd

# Load model
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.title("Customer Churn Prediction")

# Inputs
gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
Partner = st.selectbox("Partner", ["Yes", "No"])
Dependents = st.selectbox("Dependents", ["Yes", "No"])
PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
PaymentMethod = st.selectbox("Payment Method", [
    "Electronic check", "Mailed check", 
    "Bank transfer (automatic)", "Credit card (automatic)"
])

tenure = st.slider("Tenure", 0, 72, 12)
MonthlyCharges = st.number_input("Monthly Charges", 0.0, 200.0, 50.0)
TotalCharges = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)

# Create input dictionary
input_dict = {
    "SeniorCitizen": SeniorCitizen,
    "tenure": tenure,
    "MonthlyCharges": MonthlyCharges,
    "TotalCharges": TotalCharges
}

# Add categorical encoding
categorical_inputs = [
    ("gender", gender),
    ("Partner", Partner),
    ("Dependents", Dependents),
    ("PhoneService", PhoneService),
    ("MultipleLines", MultipleLines),
    ("InternetService", InternetService),
    ("OnlineSecurity", OnlineSecurity),
    ("OnlineBackup", OnlineBackup),
    ("DeviceProtection", DeviceProtection),
    ("TechSupport", TechSupport),
    ("StreamingTV", StreamingTV),
    ("StreamingMovies", StreamingMovies),
    ("Contract", Contract),
    ("PaperlessBilling", PaperlessBilling),
    ("PaymentMethod", PaymentMethod)
]

for col, val in categorical_inputs:
    input_dict[f"{col}_{val}"] = 1

# Convert to dataframe
input_df = pd.DataFrame([input_dict])

# Match columns
input_df = input_df.reindex(columns=columns, fill_value=0)

# Predict
if st.button("Predict Churn"):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    if pred == 1:
        st.error(f"High Risk ({prob*100:.2f}%)")
    else:
        st.success(f" Low Risk ({prob*100:.2f}%)")