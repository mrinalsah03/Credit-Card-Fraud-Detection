
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="FraudGuard | Credit Card Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# CUSTOM CSS - PROFESSIONAL FINTECH DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FC;
    color: #17243A;
}

[data-testid="stSidebar"] {
    background-color: #101D35;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] .stFileUploader {
    background-color: #1B2B48;
    border-radius: 12px;
    padding: 10px;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #142642, #234E83);
    padding: 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 8px;
}

.hero p {
    color: #D5E3F5;
    font-size: 15px;
}

.section-heading {
    font-size: 22px;
    font-weight: 700;
    color: #172B4D;
    margin-top: 15px;
    margin-bottom: 15px;
}

.metric-card {
    background: white;
    border: 1px solid #E5EAF2;
    border-radius: 15px;
    padding: 20px;
    min-height: 120px;
    box-shadow: 0 3px 12px rgba(20, 40, 75, 0.04);
}

.metric-label {
    font-size: 13px;
    color: #718096;
    margin-bottom: 12px;
}

.metric-value {
    font-size: 29px;
    font-weight: 750;
    color: #172B4D;
}

.metric-note {
    font-size: 12px;
    color: #8492A6;
    margin-top: 5px;
}

.info-card {
    background: white;
    border: 1px solid #E5EAF2;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 12px;
}

.status-good {
    background: #E8F7EF;
    color: #16834B;
    padding: 8px 13px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

.status-warning {
    background: #FFF0E8;
    color: #C45A25;
    padding: 8px 13px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

.small-muted {
    color: #718096;
    font-size: 13px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E5EAF2;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(20, 40, 75, 0.04);
}

.stButton > button,
.stDownloadButton > button {
    background: #2457A6;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 18px;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #173D7A;
    color: white;
}

hr {
    border-color: #E4EAF2;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD MODEL AND PREPROCESSING DATA
# ==================================================

@st.cache_resource
def load_project_files():

    model = joblib.load("models/best_model.pkl")

    processed_data = joblib.load(
        "models/inference_artifacts.pkl"
    )

    scaler = processed_data["scaler"]

    feature_names = processed_data["feature_names"]

    return model, scaler, feature_names


try:

    model, scaler, feature_names = load_project_files()

except Exception as e:

    st.error("Unable to load model or preprocessing files.")

    st.exception(e)

    st.stop()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 10px 0 25px 0;">
            <div style="font-size: 27px; font-weight: 800;">
                🛡️ FraudGuard
            </div>
            <div style="font-size: 12px; color: #AFC2DF;">
                INTELLIGENT TRANSACTION SECURITY
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### Navigation")

    page = st.radio(
        "Select Section",
        [
            "Dashboard Overview",
            "Fraud Detection",
            "Model Performance"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### Transaction Settings")

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    exchange_rate = st.number_input(
        "EUR to INR display rate",
        min_value=0.01,
        value=90.0,
        step=0.5
    )

    st.caption(
        "The exchange rate is manually entered. "
        "It affects displayed INR values only."
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="font-size:12px; color:#AFC2DF;">
            MACHINE LEARNING PROJECT<br><br>
            Credit Card Fraud Detection<br>
            Model-powered transaction analysis
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# HEADER
# ==================================================

st.markdown(
    """
    <div class="hero">
        <div style="font-size:13px; letter-spacing:2px;
                    font-weight:600; color:#AFC9EA;">
            FINANCIAL SECURITY ANALYTICS
        </div>
        <h1>Credit Card Fraud Detection</h1>
        <p>
            Intelligent monitoring and machine learning based
            transaction risk analysis.
        </p>
        <span class="status-good">● SYSTEM READY</span>
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# LOAD EVALUATION RESULTS
# ==================================================

evaluation_path = "models/evaluation_results.csv"

if os.path.exists(evaluation_path):

    evaluation_results = pd.read_csv(evaluation_path)

else:

    evaluation_results = None


# ==================================================
# PROCESS UPLOADED DATA
# ==================================================

results_df = None
fraud_count = 0
legitimate_count = 0
total_transactions = 0
processing_error = None

if uploaded_file is not None:

    try:

        uploaded_data = pd.read_csv(uploaded_file)

        if "Class" in uploaded_data.columns:

            uploaded_data = uploaded_data.drop(
                columns=["Class"]
            )

        missing_columns = [
            column for column in feature_names
            if column not in uploaded_data.columns
        ]

        if missing_columns:

            raise ValueError(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

        prediction_data = uploaded_data[
            feature_names
        ].copy()

        prediction_data = prediction_data.apply(
            pd.to_numeric,
            errors="coerce"
        )

        if prediction_data.isnull().any().any():

            raise ValueError(
                "Uploaded file contains missing or non-numeric values."
            )

        if not np.isfinite(
            prediction_data.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Uploaded file contains infinite values."
            )

        # Scale Time and Amount
        columns_to_scale = ["Time", "Amount"]

        prediction_data[columns_to_scale] = (
            prediction_data[columns_to_scale].astype(float)
        )

        scaled_values = scaler.transform(
            prediction_data[columns_to_scale]
        )

        prediction_data[columns_to_scale] = scaled_values

        # Predict
        predictions = model.predict(prediction_data)

        probabilities = model.predict_proba(
            prediction_data
        )[:, 1]

        # Prepare output
        results_df = uploaded_data.copy()

        results_df["Prediction"] = predictions

        results_df["Status"] = np.where(
            predictions == 1,
            "Fraud",
            "Legitimate"
        )

        results_df["Fraud Probability (%)"] = (
            probabilities * 100
        ).round(2)

        results_df["Transaction Amount (INR)"] = (
            uploaded_data["Amount"] * exchange_rate
        ).round(2)

        total_transactions = len(results_df)

        fraud_count = int((predictions == 1).sum())

        legitimate_count = int((predictions == 0).sum())

    except Exception as e:

        processing_error = str(e)


# ==================================================
# PAGE 1 - DASHBOARD OVERVIEW
# ==================================================

if page == "Dashboard Overview":

    st.markdown(
        '<div class="section-heading">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="small-muted">A summary of your fraud detection system.</p>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">TOTAL TRANSACTIONS ANALYSED</div>
                <div class="metric-value">{total_transactions:,}</div>
                <div class="metric-note">Uploaded transaction records</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">FRAUDULENT TRANSACTIONS</div>
                <div class="metric-value" style="color:#D9534F;">
                    {fraud_count:,}
                </div>
                <div class="metric-note">Transactions flagged as fraud</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">LEGITIMATE TRANSACTIONS</div>
                <div class="metric-value" style="color:#169B62;">
                    {legitimate_count:,}
                </div>
                <div class="metric-note">Transactions classified as legitimate</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.4, 1])

    with left:

        st.markdown(
            '<div class="section-heading">Transaction Analytics</div>',
            unsafe_allow_html=True
        )

        if results_df is not None:

            chart_data = pd.DataFrame({
                "Transaction Type": [
                    "Fraud",
                    "Legitimate"
                ],
                "Count": [
                    fraud_count,
                    legitimate_count
                ]
            })

            st.bar_chart(
                chart_data.set_index("Transaction Type"),
                color="#3478C9"
            )

        else:

            st.info(
                "Upload a transaction CSV from the sidebar "
                "to view transaction analytics."
            )

    with right:

        st.markdown(
            '<div class="section-heading">System Information</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="info-card">
                <div class="metric-label">MODEL STATUS</div>
                <div style="font-size:20px; font-weight:700;
                            color:#16834B;">
                    ● Loaded Successfully
                </div>
                <br>
                <div class="metric-label">INPUT FEATURES</div>
                <div style="font-size:22px; font-weight:700;">
                    {len(feature_names)}
                </div>
                <br>
                <div class="metric-label">PREDICTION CLASSES</div>
                <div style="font-size:16px; font-weight:600;">
                    Fraud / Legitimate
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    if processing_error:

        st.error(processing_error)

    if results_df is None and not processing_error:

        st.markdown(
            """
            <div class="info-card">
                <h4>Welcome to FraudGuard</h4>
                <p class="small-muted">
                    Upload your transaction dataset using the sidebar
                    to begin analysing transactions and identifying
                    potential fraud.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==================================================
# PAGE 2 - FRAUD DETECTION
# ==================================================

elif page == "Fraud Detection":

    st.markdown(
        '<div class="section-heading">Fraud Detection Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="small-muted">Review transaction classifications and risk probabilities.</p>',
        unsafe_allow_html=True
    )

    if processing_error:

        st.error(processing_error)

    elif results_df is None:

        st.info(
            "Upload a transaction CSV using the sidebar "
            "to start fraud detection."
        )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Transactions", total_transactions)

        col2.metric("Fraud Detected", fraud_count)

        col3.metric("Legitimate", legitimate_count)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("### Transaction Results")

        filter_option = st.selectbox(
            "Filter Transactions",
            [
                "All Transactions",
                "Fraud Only",
                "Legitimate Only"
            ]
        )

        if filter_option == "Fraud Only":

            display_data = results_df[
                results_df["Status"] == "Fraud"
            ]

        elif filter_option == "Legitimate Only":

            display_data = results_df[
                results_df["Status"] == "Legitimate"
            ]

        else:

            display_data = results_df

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Fraud Probability")

        st.caption(
            "Higher percentages indicate a higher predicted "
            "probability of fraud according to the model."
        )

        st.dataframe(
            results_df[
                [
                    "Status",
                    "Fraud Probability (%)",
                    "Transaction Amount (INR)"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Download Analysis Report")

        csv_results = results_df.to_csv(index=False)

        st.download_button(
            label="⬇ Download Fraud Detection Report",
            data=csv_results,
            file_name="fraud_detection_results.csv",
            mime="text/csv"
        )

        st.success("Transaction analysis completed.")


# ==================================================
# PAGE 3 - MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.markdown(
        '<div class="section-heading">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="small-muted">Evaluation results from the trained machine learning model.</p>',
        unsafe_allow_html=True
    )

    if evaluation_results is not None:

        st.dataframe(
            evaluation_results,
            use_container_width=True,
            hide_index=True
        )

        # Display best model information if available
        if "Model" in evaluation_results.columns:

            best_name = evaluation_results.iloc[0]["Model"]

            st.markdown(
                f"""
                <div class="info-card">
                    <div class="metric-label">SELECTED MODEL</div>
                    <div style="font-size:24px; font-weight:700;
                                color:#2457A6;">
                        {best_name}
                    </div>
                    <div class="small-muted">
                        Selected according to PR-AUC during model training.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    else:

        st.info(
            "Evaluation results file was not found."
        )

    st.markdown("### About the Model")

    st.markdown(
        """
        <div class="info-card">
            <b>Algorithms used during training</b>
            <ul>
                <li>Logistic Regression</li>
                <li>Random Forest</li>
                <li>XGBoost</li>
            </ul>
            <b>Model selection</b>
            <p class="small-muted">
                The best model was selected based on
                Precision-Recall AUC (PR-AUC).
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; padding:10px;
                color:#8290A5; font-size:12px;">
        <b>FRAUDGUARD</b> &nbsp; | &nbsp;
        Credit Card Fraud Detection System
        <br><br>
        Machine Learning Based Financial Security Project
    </div>
    """,
    unsafe_allow_html=True
)
