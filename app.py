"""
Topic 16: Telecom Churn Driver Discovery & Persona Profiler
Streamlit Prototype
Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import os

def _find_repo_root():
    """Walk up from this file until we hit a folder that contains a .git
    dir or just use this file's own folder as a fallback search root."""
    here = os.path.dirname(os.path.abspath(__file__))
    node = here
    for _ in range(4):
        if os.path.isdir(os.path.join(node, ".git")):
            return node
        parent = os.path.dirname(node)
        if parent == node:
            break
        node = parent
    return here

def _find_file(filename, search_root):
    """Recursively search for a file by name anywhere under search_root.
    Works whether the repo is flat (everything in root) or organized
    into app/, data/, models/ subfolders."""
    for dirpath, _dirnames, filenames in os.walk(search_root):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    return None

_ROOT = _find_repo_root()

def _require(filename):
    path = _find_file(filename, _ROOT)
    if path is None:
        st.error(f"Could not find '{filename}' anywhere in the repo. "
                  f"Make sure it was uploaded to GitHub alongside app.py.")
        st.stop()
    return path

MODEL_FILES = {
    "decision_tree": _require("decision_tree.pkl"),
    "kmeans": _require("kmeans.pkl"),
    "scaler": _require("scaler.pkl"),
    "label_encoders": _require("label_encoders.pkl"),
    "metadata": _require("metadata.json"),
}
DATA = _require("Telco-Customer-Churn.csv")

st.set_page_config(page_title="Telecom Churn Predictor", layout="wide")

# ---------------------------------------------------------------
# Load model artifacts
# ---------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    clf = joblib.load(MODEL_FILES["decision_tree"])
    kmeans = joblib.load(MODEL_FILES["kmeans"])
    scaler = joblib.load(MODEL_FILES["scaler"])
    encoders = joblib.load(MODEL_FILES["label_encoders"])
    with open(MODEL_FILES["metadata"]) as f:
        meta = json.load(f)
    return clf, kmeans, scaler, encoders, meta

@st.cache_data
def load_raw_data():
    return pd.read_csv(DATA)

clf, kmeans, scaler, encoders, meta = load_artifacts()
feature_cols = meta["feature_cols"]
personas = {int(k): v for k, v in meta["personas"].items()}

st.title("📡 Telecom Churn Driver Discovery & Persona Profiler")

page = st.sidebar.radio("Navigate", ["Home", "Predict Churn", "Dashboard"])

# ---------------------------------------------------------------
# HOME
# ---------------------------------------------------------------
if page == "Home":
    st.header("Telecom Churn Prediction System")
    st.write(
        "This prototype predicts whether a telecom customer is likely to churn, "
        "assigns them to a behavioral persona, and highlights the key drivers "
        "of churn across the customer base."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Model Accuracy", f"{meta['accuracy']*100:.1f}%")
    c2.metric("Personas Discovered", len(personas))
    c3.metric("Top Driver", meta["top_drivers"] and list(meta["top_drivers"].keys())[0])
    st.info("Use the sidebar to try a prediction or view the dashboard.")

# ---------------------------------------------------------------
# PREDICT
# ---------------------------------------------------------------
elif page == "Predict Churn":
    st.header("Customer Details")

    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

    with col2:
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    with col3:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(monthly_charges * max(tenure, 1)))

    if st.button("Predict", type="primary"):
        raw = {
            "gender": 1 if gender == "Female" else 0,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": 1 if partner == "Yes" else 0,
            "Dependents": 1 if dependents == "Yes" else 0,
            "tenure": tenure,
            "PhoneService": 1 if phone_service == "Yes" else 0,
            "MultipleLines": encoders["MultipleLines"].transform([multiple_lines])[0],
            "InternetService": encoders["InternetService"].transform([internet_service])[0],
            "OnlineSecurity": encoders["OnlineSecurity"].transform([online_security])[0],
            "OnlineBackup": encoders["OnlineBackup"].transform([online_backup])[0],
            "DeviceProtection": encoders["DeviceProtection"].transform([device_protection])[0],
            "TechSupport": encoders["TechSupport"].transform([tech_support])[0],
            "StreamingTV": encoders["StreamingTV"].transform([streaming_tv])[0],
            "StreamingMovies": encoders["StreamingMovies"].transform([streaming_movies])[0],
            "Contract": encoders["Contract"].transform([contract])[0],
            "PaperlessBilling": 1 if paperless == "Yes" else 0,
            "PaymentMethod": encoders["PaymentMethod"].transform([payment_method])[0],
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }
        X_row = pd.DataFrame([raw])[feature_cols]

        pred = clf.predict(X_row)[0]
        proba = clf.predict_proba(X_row)[0][1]

        X_scaled = scaler.transform(X_row)
        cluster = int(kmeans.predict(X_scaled)[0])
        persona = personas.get(cluster, f"Cluster {cluster}")

        st.subheader("Result")
        r1, r2 = st.columns(2)
        with r1:
            if pred == 1:
                st.error(f"⚠️ Customer WILL Churn — Probability: {proba*100:.1f}%")
            else:
                st.success(f"✅ Customer will NOT Churn — Churn Probability: {proba*100:.1f}%")
        with r2:
            st.info(f"🧩 Persona: Cluster {cluster} — **{persona}**")

# ---------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------
elif page == "Dashboard":
    st.header("Dashboard")
    df = load_raw_data()

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.subheader("Churn Distribution")
        fig, ax = plt.subplots()
        df["Churn"].value_counts().plot(kind="bar", ax=ax, color=["#2E7D32", "#C62828"])
        st.pyplot(fig)

    with r1c2:
        st.subheader("Monthly Charges Distribution")
        fig, ax = plt.subplots()
        ax.hist(df["MonthlyCharges"], bins=30, color="#6A1B9A")
        st.pyplot(fig)

    st.subheader("Persona Sizes")
    sizes = {row["Cluster"]: row["size"] for row in meta["cluster_profile"]}
    labeled = {personas.get(int(k), k): v for k, v in sizes.items()}
    fig, ax = plt.subplots()
    pd.Series(labeled).plot(kind="bar", ax=ax, color="#3949AB")
    plt.xticks(rotation=20, ha="right")
    st.pyplot(fig)

    st.subheader("Top Churn Drivers")
    drivers = pd.Series(meta["top_drivers"]).sort_values(ascending=True)
    fig, ax = plt.subplots()
    drivers.plot(kind="barh", ax=ax, color="#00695C")
    st.pyplot(fig)
