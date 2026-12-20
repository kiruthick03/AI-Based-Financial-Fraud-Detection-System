
import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Page configuration
st.set_page_config(
    page_title="AI Fraud Detection System",
    page_icon="🔒",
    layout="wide"
)

# Load model and scaler
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("AI-Based Financial Fraud Detection")
st.write("Machine Learning Based Fraud Detection Dashboard")

st.divider()

# Navigation
page = st.sidebar.selectbox(
    "Select Option",
    ["Fraud Detection", "Model Evaluation"]
)

# Required features
required_columns = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

# Scale input data
def prepare_data(data):
    X = data[required_columns].copy()
    X[["Amount", "Time"]] = scaler.transform(
        X[["Amount", "Time"]]
    )
    return X


# PAGE 1: FRAUD DETECTION
if page == "Fraud Detection":

    st.header("Transaction Fraud Detection")

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        if all(col in data.columns for col in required_columns):

            X = prepare_data(data)
            predictions = model.predict(X)

            results = data.copy()

            results["Prediction"] = [
                "Fraudulent" if p == 1 else "Genuine"
                for p in predictions
            ]

            fraud_count = int((predictions == 1).sum())
            genuine_count = int((predictions == 0).sum())

            col1, col2 = st.columns(2)

            col1.metric("Fraudulent Transactions", fraud_count)
            col2.metric("Genuine Transactions", genuine_count)

            st.subheader("Prediction Results")
            st.dataframe(results)

            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Detection Report",
                csv,
                "fraud_detection_results.csv",
                "text/csv"
            )

        else:
            st.error("CSV file is missing required columns.")


# PAGE 2: MODEL EVALUATION
elif page == "Model Evaluation":

    st.header("Model Performance Evaluation")

    try:
        test_data = pd.read_csv("test_data.csv")

        X_test = test_data[required_columns]
        y_test = test_data["Class"]

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", f"{accuracy:.2%}")
        col2.metric("Precision", f"{precision:.2%}")
        col3.metric("Recall", f"{recall:.2%}")
        col4.metric("F1 Score", f"{f1:.2%}")

        st.subheader("Confusion Matrix")

        matrix = confusion_matrix(y_test, predictions)

        matrix_df = pd.DataFrame(
            matrix,
            index=["Actual Genuine", "Actual Fraud"],
            columns=["Predicted Genuine", "Predicted Fraud"]
        )

        st.dataframe(matrix_df)

    except FileNotFoundError:
        st.error("test_data.csv not found. Run save_model.py first.")

st.divider()
st.caption("AI-Based Financial Fraud Detection Project")
