import streamlit as st
import requests

# =========================
# CONFIG PAGE
# =========================
st.set_page_config(page_title="Credit Scoring", layout="centered")

# =========================
# TITLE
# =========================
st.title("💳 Credit Scoring Prediction")
st.write("Enter customer information to predict loan risk")

# =========================
# INPUT SECTION
# =========================
st.subheader("Input Data")

person_age = st.number_input("Age", min_value=18, max_value=100, value=30)
person_income = st.number_input("Income", value=5000000)
person_emp_length = st.number_input("Employment Length", value=5)
loan_amnt = st.number_input("Loan Amount", value=1000000)
loan_int_rate = st.number_input("Interest Rate", value=10.0)
loan_percent_income = st.number_input("Loan Percent Income", value=0.2)
cb_person_cred_hist_length = st.number_input("Credit History Length", value=5)

person_home_ownership = st.selectbox(
    "Home Ownership",
    ["RENT", "OWN", "MORTGAGE"]
)

loan_intent = st.selectbox(
    "Loan Purpose",
    ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE"]
)

loan_grade = st.selectbox(
    "Loan Grade",
    ["A", "B", "C", "D"]
)

cb_person_default_on_file = st.selectbox(
    "Default History",
    ["Y", "N"]
)

# =========================
# BUTTON
# =========================
if st.button("Predict"):

    data = {
        "person_age": person_age,
        "person_income": person_income,
        "person_emp_length": person_emp_length,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
        "person_home_ownership": person_home_ownership,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "cb_person_default_on_file": cb_person_default_on_file
    }

    # call API
    response = requests.post("http://127.0.0.1:8000/predict", json=data)

    # =========================
    # OUTPUT
    # =========================
    if response.status_code == 200:
        result = response.json()

        st.subheader("Prediction Result")

        st.metric("Probability of Default", f"{result['probability']:.2%}")

        if result["prediction"] == 1:
            st.error("⚠️ High Risk (Bad Loan)")
        else:
            st.success("✅ Low Risk (Good Loan)")

    else:
        st.error("❌ Failed to get prediction from API")