import streamlit as st
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# =============================
# PAGE CONFIG
# =============================
st.set_page_config(
    page_title="AI Loan Eligibility System",
    page_icon="💳",
    layout="wide"
)

# =============================
# LOAD MODEL
# =============================
model = joblib.load("model.pkl")

# =============================
# TITLE
# =============================
st.title("💳 AI Loan Eligibility Prediction System")
st.markdown("### Smart • Explainable • Interactive Decision Tool")

# =============================
# SIDEBAR INPUTS
# =============================
st.sidebar.header("📥 Enter Applicant Details")

loan_amnt = st.sidebar.slider("Loan Amount (£)", 1000, 40000, 10000)
annual_inc = st.sidebar.slider("Annual Income (£)", 10000, 150000, 50000)
dti = st.sidebar.slider("Debt-to-Income Ratio", 0.0, 40.0, 15.0)
int_rate = st.sidebar.slider("Interest Rate (%)", 5.0, 30.0, 12.0)
revol_util = st.sidebar.slider("Revolving Utilization (%)", 0.0, 100.0, 50.0)
total_acc = st.sidebar.slider("Total Credit Accounts", 1, 50, 10)

# =============================
# FEATURE VECTOR
# =============================
input_data = np.array([[ 
    loan_amnt,
    int_rate,
    annual_inc,
    dti,
    revol_util,
    total_acc
]])

# =============================
# DASHBOARD LAYOUT
# =============================
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Applicant Overview")
    st.write({
        "Loan Amount": loan_amnt,
        "Income": annual_inc,
        "DTI": dti,
        "Interest Rate": int_rate
    })

with col2:
    st.subheader("📈 Financial Indicator")
    risk_score = (loan_amnt / annual_inc) * 100
    st.metric("Risk Score (%)", f"{risk_score:.2f}")

# =============================
# PREDICTION
# =============================
if st.button("🔍 Predict Loan Eligibility"):

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("📢 Prediction Result")

    if prediction == 1:
        st.success(f"✅ Loan Approved (Confidence: {probability:.2f})")
    else:
        st.error(f"❌ Loan Rejected (Confidence: {probability:.2f})")

    # =============================
    # PROGRESS BAR (INTERACTIVE)
    # =============================
    st.subheader("📊 Approval Confidence")
    st.progress(int(probability * 100))

    # =============================
    # SHAP EXPLANATION
    # =============================
    st.subheader("🔍 Explainable AI (SHAP)")

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_data)

        fig, ax = plt.subplots()
        shap.plots.waterfall(shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=input_data[0]
        ), show=False)

        st.pyplot(fig)

    except:
        st.warning("SHAP visualization unavailable (ensure model is tree-based).")

# =============================
# INTERACTIVE CHART
# =============================
st.subheader("📊 Feature Visualization")

chart_data = pd.DataFrame({
    "Feature": ["Loan", "Income", "DTI", "Interest", "Utilization", "Accounts"],
    "Value": [loan_amnt, annual_inc, dti, int_rate, revol_util, total_acc]
})

st.bar_chart(chart_data.set_index("Feature"))

# =============================
# DOWNLOAD REPORT
# =============================
st.subheader("📥 Download Prediction Report")

if st.button("Generate Report"):
    report = pd.DataFrame({
        "Feature": chart_data["Feature"],
        "Value": chart_data["Value"]
    })
    st.download_button("Download CSV", report.to_csv(index=False), "report.csv")

# =============================
# FOOTER
# =============================
st.markdown("---")
st.markdown("🚀 Built with Machine Learning + Explainable AI (SHAP)")
st.markdown("🎓 MSc Data Science Project - Distinction Level")