import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="AI Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI-Based Digital Fraud Detection")
st.write("Detect suspicious financial transactions using Machine Learning.")

st.subheader("Model Performance")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", "99.95%")
col2.metric("Precision", "94.52%")
col3.metric("Recall", "72.63%")
col4.metric("F1 Score", "82.14%")
st.divider()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

rf_model = joblib.load(
    os.path.join(BASE_DIR, "models", "random_forest.pkl")
)

scaler = joblib.load(
    os.path.join(BASE_DIR, "models", "scaler.pkl")
)

st.success("AI Model Loaded Successfully!")

st.subheader("🧾 Manual Transaction Entry")

time = st.number_input("Transaction Time", min_value=0.0, value=0.0)
amount = st.number_input("Transaction Amount", min_value=0.0, value=0.0)

st.write("Enter the 28 PCA features (V1 to V28):")

feature_values = {"Time": time}

with st.expander("Enter V1 to V28 Features", expanded=True):
    for i in range(1, 29):
        feature_values[f"V{i}"] = st.number_input(
            f"V{i}",
            value=0.0,
            format="%.6f",
            key=f"manual_v{i}"
        )

feature_values["Amount"] = amount

if st.button("🔍 Predict Manual Transaction"):
    feature_columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

    input_df = pd.DataFrame([feature_values], columns=feature_columns)
    input_scaled = scaler.transform(input_df)

    prediction = rf_model.predict(input_scaled)[0]
    probability = rf_model.predict_proba(input_scaled)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ Fraud Detected! Probability: {probability:.2%}")
    else:
        st.success(f"✅ Genuine Transaction. Fraud Probability: {probability:.2%}")

st.divider()

st.subheader("📁 Upload Transaction CSV")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)
required_features = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.write("Uploaded Dataset Preview")
    st.dataframe(df.head())

    st.write("Total Transactions:", len(df))
    st.divider()
    st.subheader("🤖 Fraud Detection Results")

    

    # ================= FRAUD DETECTION =================

    if all(col in df.columns for col in required_features):

        if st.button("🔍 Detect Fraud", use_container_width=True):

            # Step 1: Prepare Features
            X = df[required_features].copy()

            # Step 2: Scale Data
            X_scaled = scaler.transform(X)

            # Step 3: Model Prediction
            predictions = rf_model.predict(X_scaled)

            # Step 4: Fraud Probability (1D array)
            probabilities = rf_model.predict_proba(X_scaled)[:, 1]

            # Step 5: Create Results DataFrame
            results = df.copy()

            results["Prediction"] = predictions
            results["Fraud Probability"] = probabilities

            # Step 6: Risk Classification
            results["Risk Level"] = [
                "High Risk" if p >= 0.70
                else "Medium Risk" if p >= 0.30
                else "Low Risk"
                for p in probabilities
            ]

            # ================= FRAUD SUMMARY =================

            st.success("Fraud Detection Completed Successfully!")

            fraud_count = int((predictions == 1).sum())
            genuine_count = int((predictions == 0).sum())

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Transactions",
                len(df)
            )

            col2.metric(
                "Fraud Transactions",
                fraud_count
            )

            col3.metric(
                "Genuine Transactions",
                genuine_count
            )

            # ================= RESULT TABLE =================

            st.subheader("📋 Fraud Detection Results")

            st.dataframe(
                results.head(1000),
                use_container_width=True
            )

            # ================= FRAUD ANALYSIS =================

            st.divider()

            st.subheader("📊 Fraud Analysis Dashboard")

            chart_data = pd.DataFrame({
                "Transaction Type": ["Fraud", "Genuine"],
                "Count": [fraud_count, genuine_count]
            })

            st.vega_lite_chart(
                chart_data,
                {
                    "mark": {
                        "type": "arc",
                        "innerRadius": 50
                    },
                    "encoding": {
                        "theta": {
                            "field": "Count",
                            "type": "quantitative"
                        },
                        "color": {
                            "field": "Transaction Type",
                            "type": "nominal"
                        },
                        "tooltip": [
                            "Transaction Type",
                            "Count"
                        ]
                    }
                },
                use_container_width=True
            )

            # ================= RISK ANALYSIS =================

            st.divider()

            st.subheader("🚨 Transaction Risk Analysis")

            risk_counts = results["Risk Level"].value_counts()

            risk_col1, risk_col2, risk_col3 = st.columns(3)

            risk_col1.metric(
                "🔴 High Risk",
                int(risk_counts.get("High Risk", 0))
            )

            risk_col2.metric(
                "🟠 Medium Risk",
                int(risk_counts.get("Medium Risk", 0))
            )

            risk_col3.metric(
                "🟢 Low Risk",
                int(risk_counts.get("Low Risk", 0))
            )

            # ================= RISK DISTRIBUTION =================

            st.subheader("📊 Risk Distribution Overview")

            risk_chart_data = (
                results["Risk Level"]
                .value_counts()
                .reindex(
                    ["High Risk", "Medium Risk", "Low Risk"],
                    fill_value=0
                )
                .reset_index()
            )

            risk_chart_data.columns = ["Risk Level", "Transactions"]

            st.bar_chart(
                risk_chart_data,
                x="Risk Level",
                y="Transactions",
                use_container_width=True
            )

            # ================= FRAUD RISK TABLE =================

            st.subheader("🔍 High Risk Transactions")

            high_risk_data = results[
                results["Risk Level"] == "High Risk"
            ]

            st.dataframe(
                high_risk_data.head(100),
                use_container_width=True
            )

            # ================= DOWNLOAD RESULTS =================

            st.divider()

            csv_data = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="📥 Download Fraud Detection Report",
                data=csv_data,
                file_name="fraud_detection_report.csv",
                mime="text/csv"
            )

    else:
        st.error(
            "Required features are missing from the dataset. "
            "Please check your dataset columns."
        )