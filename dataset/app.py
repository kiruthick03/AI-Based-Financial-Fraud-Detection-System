
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from io import BytesIO
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="FraudGuard AI | Security Platform",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. PREMIUM UI DESIGN
# =====================================================

st.markdown("""
<style>
.stApp {
    background: #080f1e;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background: #101b30;
    border-right: 1px solid #263d5e;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #e2e8f0;
}

h1 {
    color: #ffffff !important;
    font-size: 36px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #93c5fd !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172b49, #101b30);
    border: 1px solid #334b70;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #60a5fa !important;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}

.stButton button,
.stDownloadButton button {
    background: #2563eb;
    color: white !important;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #1d4ed8;
}

[data-testid="stFileUploader"] {
    background: #14243d;
    border: 1px dashed #4775ad;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263d5e;
    border-radius: 10px;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

hr {
    border-color: #263d5e;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MODEL FILES
# =====================================================

@st.cache_resource
def load_model_files():
    model = joblib.load("fraud_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


try:
    model, scaler = load_model_files()
except Exception as error:
    st.error(f"Could not load model files: {error}")
    st.info(
        "Check that fraud_model.pkl and scaler.pkl "
        "are present in your project root folder."
    )
    st.stop()


# =====================================================
# 4. FEATURE CONFIGURATION
# =====================================================

required_columns = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)


def prepare_features(data):
    """Prepare transaction features for model prediction."""

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    X = data[required_columns].copy()

    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isnull().any().any():
        raise ValueError(
            "The model input contains empty or non-numeric values."
        )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "The model input contains infinite values."
        )

    X[["Amount", "Time"]] = scaler.transform(
        X[["Amount", "Time"]]
    )

    return X


def make_predictions(data):
    """Predict transaction class and probability."""

    X = prepare_features(data)

    predictions = model.predict(X)

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The saved model does not support probability prediction."
        )

    probabilities = model.predict_proba(X)

    fraud_probability = probabilities[:, 1]

    results = data.copy()

    results["Prediction"] = np.where(
        predictions == 1,
        "Fraudulent",
        "Genuine"
    )

    results["Fraud Risk Score"] = (
        fraud_probability * 100
    ).round(2)

    results["Risk Level"] = pd.cut(
        fraud_probability,
        bins=[-0.001, 0.30, 0.70, 1.001],
        labels=["Low", "Medium", "High"]
    ).astype(str)

    return results


# =====================================================
# 5. PDF REPORT GENERATOR
# =====================================================

def create_pdf_report(results):

    buffer = BytesIO()

    pdf = canvas.Canvas(
        buffer,
        pagesize=A4
    )

    width, height = A4

    total = len(results)

    fraud = int(
        (results["Prediction"] == "Fraudulent").sum()
    )

    genuine = total - fraud

    high_risk = int(
        (results["Risk Level"] == "High").sum()
    )

    pdf.setTitle("FraudGuard AI Detection Report")

    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(
        45,
        height - 55,
        "FraudGuard AI"
    )

    pdf.setFont("Helvetica", 11)
    pdf.drawString(
        45,
        height - 78,
        "Financial Fraud Detection Report"
    )

    pdf.line(
        45,
        height - 95,
        width - 45,
        height - 95
    )

    y = height - 130

    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(45, y, "Detection Summary")

    y -= 30

    pdf.setFont("Helvetica", 11)

    details = [
        f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
        f"Total transactions: {total}",
        f"Fraudulent predictions: {fraud}",
        f"Genuine predictions: {genuine}",
        f"High-risk transactions: {high_risk}"
    ]

    for detail in details:
        pdf.drawString(55, y, detail)
        y -= 22

    y -= 15

    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(
        45,
        y,
        "First 20 Transaction Results"
    )

    y -= 25

    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(45, y, "Row")
    pdf.drawString(100, y, "Prediction")
    pdf.drawString(240, y, "Risk Score")
    pdf.drawString(350, y, "Risk Level")

    y -= 18

    pdf.setFont("Helvetica", 9)

    for index, row in results.head(20).iterrows():

        if y < 55:
            pdf.showPage()
            y = height - 60
            pdf.setFont("Helvetica", 9)

        pdf.drawString(45, y, str(index + 1))
        pdf.drawString(100, y, str(row["Prediction"]))
        pdf.drawString(
            240,
            y,
            f'{row["Fraud Risk Score"]:.2f}%'
        )
        pdf.drawString(350, y, str(row["Risk Level"]))

        y -= 17

    pdf.save()

    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# 6. SESSION STATE
# =====================================================

if "results" not in st.session_state:
    st.session_state.results = None

if "source_name" not in st.session_state:
    st.session_state.source_name = ""


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# 🔐 FraudGuard AI")
st.sidebar.caption("Financial Security Platform")
st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Fraud Detection",
        "Fraud Alert Centre",
        "Transaction Management",
        "Model Evaluation",
        "Report Centre",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### System Status")
st.sidebar.success("● ML Model Loaded")
st.sidebar.write("**Algorithm:** Logistic Regression")
st.sidebar.write("**Frontend:** Streamlit")
st.sidebar.write("**Storage:** Joblib")

st.sidebar.divider()

if st.session_state.results is not None:
    st.sidebar.metric(
        "Analysed Transactions",
        f"{len(st.session_state.results):,}"
    )
else:
    st.sidebar.info("No dataset analysed yet.")

st.sidebar.caption("FraudGuard AI | Academic Project")


# =====================================================
# 8. APPLICATION HEADER
# =====================================================

st.title("🔐 FraudGuard AI")

st.markdown(
    "### Intelligent Financial Fraud Detection Platform"
)

st.caption(
    "AI-powered transaction monitoring, risk analysis "
    "and fraud reporting."
)

st.divider()


# =====================================================
# 9. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.subheader("Executive Dashboard")

    if st.session_state.results is None:

        st.info(
            "Upload a transaction CSV from Fraud Detection "
            "to populate your dashboard."
        )

        st.subheader("Platform Capabilities")

        c1, c2, c3 = st.columns(3)

        c1.markdown("### 📊 Analytics")
        c1.write("Monitor transaction statistics and trends.")

        c2.markdown("### 🚨 Fraud Alerts")
        c2.write("Identify transactions with elevated risk.")

        c3.markdown("### 📄 Reports")
        c3.write("Export transaction analysis reports.")

    else:

        results = st.session_state.results

        total = len(results)

        fraud = int(
            (results["Prediction"] == "Fraudulent").sum()
        )

        genuine = total - fraud

        high_risk = int(
            (results["Risk Level"] == "High").sum()
        )

        fraud_rate = (
            fraud / total * 100 if total else 0
        )

        st.caption("Live summary of the latest analysed dataset")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Transactions", f"{total:,}")
        c2.metric("Fraud Predictions", f"{fraud:,}")
        c3.metric("Genuine Predictions", f"{genuine:,}")
        c4.metric("High Risk", f"{high_risk:,}")

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("Transaction Distribution")

            chart = pd.DataFrame({
                "Type": ["Fraudulent", "Genuine"],
                "Count": [fraud, genuine]
            })

            fig = px.pie(
                chart,
                names="Type",
                values="Count",
                hole=0.58,
                color="Type",
                color_discrete_map={
                    "Fraudulent": "#ef4444",
                    "Genuine": "#22c55e"
                }
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.subheader("Risk Level Distribution")

            risk_counts = (
                results["Risk Level"]
                .value_counts()
                .reindex(
                    ["Low", "Medium", "High"],
                    fill_value=0
                )
                .reset_index()
            )

            risk_counts.columns = ["Risk Level", "Count"]

            fig = px.bar(
                risk_counts,
                x="Risk Level",
                y="Count",
                color="Risk Level",
                color_discrete_map={
                    "Low": "#22c55e",
                    "Medium": "#f59e0b",
                    "High": "#ef4444"
                }
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        st.subheader("Fraud Risk Overview")

        st.metric(
            "Predicted Fraud Rate",
            f"{fraud_rate:.2f}%"
        )

        st.progress(min(fraud_rate / 100, 1.0))

        st.subheader("Recent Suspicious Transactions")

        suspicious = results[
            results["Prediction"] == "Fraudulent"
        ].head(10)

        if suspicious.empty:
            st.success("No fraudulent predictions in this dataset.")
        else:
            st.dataframe(
                suspicious,
                use_container_width=True
            )


# =====================================================
# 10. FRAUD DETECTION
# =====================================================

elif page == "Fraud Detection":

    st.subheader("Transaction Analysis")

    st.write(
        "Upload a CSV containing Time, V1 to V28 and Amount."
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction Dataset",
        type=["csv"],
        key="fraud_upload"
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)

            st.write("### Dataset Preview")

            st.dataframe(
                data.head(),
                use_container_width=True
            )

            st.caption(
                f"Uploaded records: {len(data):,}"
            )

            if st.button(
                "🔍 Analyse Transactions",
                type="primary"
            ):

                with st.spinner(
                    "Analysing transactions using the ML model..."
                ):

                    results = make_predictions(data)

                    st.session_state.results = results

                    st.session_state.source_name = (
                        uploaded_file.name
                    )

                st.success(
                    "Transaction analysis completed!"
                )

        except Exception as error:

            st.error(f"Analysis failed: {error}")

    if st.session_state.results is not None:

        results = st.session_state.results

        st.divider()

        st.subheader("Detection Results")

        total = len(results)

        fraud = int(
            (results["Prediction"] == "Fraudulent").sum()
        )

        genuine = total - fraud

        c1, c2, c3 = st.columns(3)

        c1.metric("Total", f"{total:,}")
        c2.metric("Fraudulent", f"{fraud:,}")
        c3.metric("Genuine", f"{genuine:,}")

        st.dataframe(
            results,
            use_container_width=True,
            height=350
        )

        csv = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Detection CSV",
            data=csv,
            file_name="fraud_detection_results.csv",
            mime="text/csv"
        )


# =====================================================
# 11. FRAUD ALERT CENTRE
# =====================================================

elif page == "Fraud Alert Centre":

    st.subheader("🚨 Fraud Alert Centre")

    if st.session_state.results is None:

        st.warning(
            "Upload and analyse a transaction dataset first."
        )

    else:

        results = st.session_state.results

        suspicious = results[
            results["Prediction"] == "Fraudulent"
        ].copy()

        high_risk = results[
            results["Risk Level"] == "High"
        ].copy()

        c1, c2, c3 = st.columns(3)

        c1.metric("Fraud Alerts", len(suspicious))
        c2.metric("High Risk", len(high_risk))
        c3.metric(
            "Medium Risk",
            int((results["Risk Level"] == "Medium").sum())
        )

        st.divider()

        st.subheader("Alert Filter")

        alert_type = st.selectbox(
            "Choose alert category",
            [
                "All Fraud Predictions",
                "High Risk",
                "Medium Risk",
                "Low Risk"
            ]
        )

        if alert_type == "All Fraud Predictions":

            alert_data = suspicious

        else:

            alert_data = results[
                results["Risk Level"] == alert_type.split()[0]
            ]

        if alert_data.empty:

            st.success("No transactions match this alert category.")

        else:

            st.warning(
                f"{len(alert_data)} transaction(s) require attention."
            )

            st.dataframe(
                alert_data,
                use_container_width=True
            )

        st.caption(
            "Alerts are model-generated indicators and should "
            "be reviewed before taking financial action."
        )


# =====================================================
# 12. TRANSACTION MANAGEMENT
# =====================================================

elif page == "Transaction Management":

    st.subheader("Transaction Management")

    if st.session_state.results is None:

        st.info("Analyse a dataset first to manage transactions.")

    else:

        results = st.session_state.results.copy()

        search = st.text_input(
            "Search by transaction row number"
        )

        filter_status = st.selectbox(
            "Transaction Status",
            ["All", "Fraudulent", "Genuine"]
        )

        risk_filter = st.selectbox(
            "Risk Level",
            ["All", "Low", "Medium", "High"]
        )

        min_amount = float(results["Amount"].min())
        max_amount = float(results["Amount"].max())

        st.write("### Amount Filter")

        if min_amount < max_amount:

            amount_range = st.slider(
                "Select transaction amount range",
                min_value=min_amount,
                max_value=max_amount,
                value=(min_amount, max_amount)
            )

        else:

            amount_range = (min_amount, max_amount)

        if filter_status != "All":

            results = results[
                results["Prediction"] == filter_status
            ]

        if risk_filter != "All":

            results = results[
                results["Risk Level"] == risk_filter
            ]

        results = results[
            (results["Amount"] >= amount_range[0]) &
            (results["Amount"] <= amount_range[1])
        ]

        if search.strip():

            results = results[
                results.index.astype(str).str.contains(
                    search.strip(),
                    case=False
                )
            ]

        st.write(
            f"### Matching Transactions: {len(results):,}"
        )

        st.dataframe(
            results,
            use_container_width=True,
            height=450
        )

        filtered_csv = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Filtered Transactions",
            data=filtered_csv,
            file_name="filtered_transactions.csv",
            mime="text/csv"
        )


# =====================================================
# 13. MODEL EVALUATION
# =====================================================

elif page == "Model Evaluation":

    st.subheader("Model Performance Monitoring")

    try:

        test_data = pd.read_csv("test_data.csv")

        if "Class" not in test_data.columns:

            st.error(
                "test_data.csv must contain the Class column."
            )

        else:

            X_test = prepare_features(test_data)

            y_test = test_data["Class"]

            predictions = model.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            precision = precision_score(
                y_test,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                y_test,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                predictions,
                zero_division=0
            )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Accuracy", f"{accuracy:.2%}")
            c2.metric("Precision", f"{precision:.2%}")
            c3.metric("Recall", f"{recall:.2%}")
            c4.metric("F1 Score", f"{f1:.2%}")

            st.divider()

            left, right = st.columns(2)

            with left:

                st.subheader("Confusion Matrix")

                matrix = confusion_matrix(
                    y_test,
                    predictions,
                    labels=[0, 1]
                )

                fig = px.imshow(
                    matrix,
                    text_auto=True,
                    x=[
                        "Predicted Genuine",
                        "Predicted Fraud"
                    ],
                    y=[
                        "Actual Genuine",
                        "Actual Fraud"
                    ],
                    color_continuous_scale="Blues"
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with right:

                st.subheader("Performance Metrics")

                metrics = pd.DataFrame({
                    "Metric": [
                        "Accuracy",
                        "Precision",
                        "Recall",
                        "F1 Score"
                    ],
                    "Score": [
                        accuracy,
                        precision,
                        recall,
                        f1
                    ]
                })

                fig = px.bar(
                    metrics,
                    x="Metric",
                    y="Score",
                    range_y=[0, 1],
                    text_auto=".2%"
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.divider()

            st.subheader("ROC Curve")

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    X_test
                )[:, 1]

                if y_test.nunique() == 2:

                    fpr, tpr, thresholds = roc_curve(
                        y_test,
                        probabilities
                    )

                    auc_score = roc_auc_score(
                        y_test,
                        probabilities
                    )

                    fig = go.Figure()

                    fig.add_trace(
                        go.Scatter(
                            x=fpr,
                            y=tpr,
                            mode="lines",
                            name=f"ROC Curve (AUC = {auc_score:.3f})"
                        )
                    )

                    fig.add_trace(
                        go.Scatter(
                            x=[0, 1],
                            y=[0, 1],
                            mode="lines",
                            name="Random Classifier",
                            line=dict(dash="dash")
                        )
                    )

                    fig.update_layout(
                        template="plotly_dark",
                        xaxis_title="False Positive Rate",
                        yaxis_title="True Positive Rate",
                        paper_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.metric(
                        "ROC-AUC Score",
                        f"{auc_score:.4f}"
                    )

                else:

                    st.info(
                        "ROC curve requires both classes in test data."
                    )

            st.info(
                "Precision measures how many fraud alerts were correct. "
                "Recall measures how many actual fraud cases were detected."
            )

    except FileNotFoundError:

        st.error(
            "test_data.csv not found. Check your project root folder."
        )

    except Exception as error:

        st.error(f"Model evaluation error: {error}")


# =====================================================
# 14. REPORT CENTRE
# =====================================================

elif page == "Report Centre":

    st.subheader("📄 Report Centre")

    if st.session_state.results is None:

        st.info(
            "Analyse a transaction dataset before generating reports."
        )

    else:

        results = st.session_state.results

        fraud = int(
            (results["Prediction"] == "Fraudulent").sum()
        )

        genuine = len(results) - fraud

        high_risk = int(
            (results["Risk Level"] == "High").sum()
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Transactions", len(results))
        c2.metric("Fraud Predictions", fraud)
        c3.metric("High Risk", high_risk)

        st.divider()

        st.subheader("Export Reports")

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Complete CSV Report",
            data=csv_data,
            file_name="FraudGuard_complete_report.csv",
            mime="text/csv",
            use_container_width=True
        )

        pdf_data = create_pdf_report(results)

        st.download_button(
            "⬇ Download PDF Summary Report",
            data=pdf_data,
            file_name="FraudGuard_summary_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        st.divider()

        st.subheader("Report Summary")

        st.write(f"Total transactions: **{len(results):,}**")
        st.write(f"Fraudulent predictions: **{fraud:,}**")
        st.write(f"Genuine predictions: **{genuine:,}**")
        st.write(f"High-risk transactions: **{high_risk:,}**")

        st.caption(
            "Reports contain model predictions, not confirmed fraud findings."
        )


# =====================================================
# 15. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.subheader("About FraudGuard AI")

    st.markdown("""
    ## AI-Based Financial Fraud Detection System

    ### Project Objective

    To identify potentially fraudulent credit card transactions
    using machine learning.

    ### Dataset

    Credit Card Fraud Detection Dataset.

    ### Machine Learning Algorithm

    Logistic Regression.

    ### Data Preprocessing

    - Duplicate removal
    - Feature scaling
    - Training and testing split
    - Imbalanced data handling

    ### Advanced Features

    - Transaction fraud prediction
    - Probability-based risk scoring
    - Fraud alert centre
    - Transaction search and filtering
    - Model performance evaluation
    - ROC curve and confusion matrix
    - CSV and PDF report generation

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Joblib
    - Plotly
    - Streamlit
    - ReportLab
    """)

    st.success(
        "FraudGuard AI combines machine learning predictions "
        "with an interactive financial monitoring dashboard."
    )


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.caption(
    "🔐 FraudGuard AI | AI-Based Financial Fraud Detection "
    "| Academic Machine Learning Project"
)
