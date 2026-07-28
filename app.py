"""
Hospital Readmission Prediction (Diabetes) — Streamlit Dashboard
==================================================================
An interactive dashboard for the UCI Diabetes 130-US Hospitals dataset.
Reproduces the cleaning / EDA / modeling pipeline from the project notebook
and adds a live prediction tool for estimating <30-day readmission risk.

Run locally:
    streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Hospital Readmission Prediction",
    page_icon="🏥",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CLEANED_PATH = os.path.join(BASE_DIR, "Data", "cleaned_diabetic_data.csv")
RAW_PATH = os.path.join(BASE_DIR, "Data", "diabetic_data.csv")
IDS_MAPPING_PATH = os.path.join(BASE_DIR, "Data", "IDS_mapping.csv")

DROP_ID_COLS = ["encounter_id", "patient_nbr"]

# Curated, human-friendly fields shown on the "Predict" form.
# Everything else in the model's feature set is filled in behind the scenes
# using the dataset's median (numeric) / mode (categorical) values.
FORM_FIELDS = [
    "race",
    "gender",
    "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "insulin",
    "change",
    "diabetesMed",
]


# ----------------------------------------------------------------------------
# Data loading + cleaning (mirrors the notebook's pipeline)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and cleaning data...")
def load_data():
    if os.path.exists(CLEANED_PATH):
        df = pd.read_csv(CLEANED_PATH)
    elif os.path.exists(RAW_PATH):
        df = pd.read_csv(RAW_PATH, on_bad_lines="skip")
        df.replace("?", np.nan, inplace=True)

        missing_percent = (df.isnull().sum() / len(df)) * 100
        cols_to_drop = missing_percent[missing_percent > 40].index
        df.drop(columns=cols_to_drop, inplace=True)
        df.drop_duplicates(inplace=True)

        num_cols = df.select_dtypes(exclude="object").columns
        cat_cols = df.select_dtypes(include="object").columns
        for col in num_cols:
            df[col] = df[col].fillna(df[col].median())
        for col in cat_cols:
            df[col] = df[col].fillna(df[col].mode()[0])
    else:
        st.error(
            "Could not find `cleaned_diabetic_data.csv` or `diabetic_data.csv` "
            "in the app directory. Please add one of these files."
        )
        st.stop()
    return df


@st.cache_data(show_spinner=False)
def load_id_mappings():
    """Parses the stacked IDS_mapping.csv into 3 lookup dicts, if available."""
    mappings = {"admission_type_id": {}, "discharge_disposition_id": {}, "admission_source_id": {}}
    if not os.path.exists(IDS_MAPPING_PATH):
        return mappings

    current_key = None
    with open(IDS_MAPPING_PATH, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip().strip('"') for p in line.split(",", 1)]
            if len(parts) != 2:
                continue
            key, val = parts
            if key in mappings:
                current_key = key
                continue
            if current_key and key.isdigit():
                mappings[current_key][int(key)] = val
    return mappings


# ----------------------------------------------------------------------------
# Model training (cached so it only runs once per session)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training models (Logistic Regression + Random Forest)...")
def train_models(df: pd.DataFrame):
    df_model = df.copy()
    df_model["readmitted"] = df_model["readmitted"].apply(lambda x: 1 if x == "<30" else 0)

    drop_cols = [c for c in DROP_ID_COLS if c in df_model.columns]
    df_model.drop(columns=drop_cols, inplace=True)

    encoders = {}
    for col in df_model.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col].astype(str))
        encoders[col] = le

    X = df_model.drop("readmitted", axis=1)
    y = df_model["readmitted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)
    y_pred_rf = rf.predict(X_test_scaled)

    def _metrics(y_true, y_pred):
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1 Score": f1_score(y_true, y_pred, zero_division=0),
            "Confusion Matrix": confusion_matrix(y_true, y_pred),
        }

    metrics = {
        "Logistic Regression": _metrics(y_test, y_pred_lr),
        "Random Forest": _metrics(y_test, y_pred_rf),
    }

    importance = (
        pd.DataFrame({"Feature": X.columns, "Importance": rf.feature_importances_})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    # Defaults for every feature (used to fill in fields not shown on the form)
    defaults = {}
    for col in X.columns:
        if col in encoders:
            defaults[col] = df[col].mode()[0]  # original, un-encoded mode
        else:
            defaults[col] = df[col].median()

    return {
        "encoders": encoders,
        "scaler": scaler,
        "lr": lr,
        "rf": rf,
        "metrics": metrics,
        "importance": importance,
        "feature_columns": X.columns.tolist(),
        "defaults": defaults,
    }


def predict_readmission(model_bundle, model_name: str, user_inputs: dict):
    """Builds a full feature row (defaults + user overrides), encodes/scales it,
    and returns (prediction, probability)."""
    row = model_bundle["defaults"].copy()
    row.update(user_inputs)

    encoded_row = {}
    for col in model_bundle["feature_columns"]:
        val = row[col]
        if col in model_bundle["encoders"]:
            le = model_bundle["encoders"][col]
            val = str(val)
            if val not in le.classes_:
                val = le.classes_[0]  # fallback for unseen categories
            encoded_row[col] = le.transform([val])[0]
        else:
            encoded_row[col] = val

    X_row = pd.DataFrame([encoded_row])[model_bundle["feature_columns"]]
    X_scaled = model_bundle["scaler"].transform(X_row)

    model = model_bundle["rf"] if model_name == "Random Forest" else model_bundle["lr"]
    pred = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0][1]
    return pred, proba


# ----------------------------------------------------------------------------
# App layout
# ----------------------------------------------------------------------------
df = load_data()
id_maps = load_id_mappings()
model_bundle = train_models(df)

st.title("🏥 Hospital Readmission Prediction — Diabetes")
st.caption(
    "UCI Diabetes 130-US Hospitals dataset · Logistic Regression & Random Forest · "
    "predicting readmission within 30 days"
)

page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Exploratory Analysis", "Model Performance", "Predict Readmission"],
)

st.sidebar.markdown("---")
st.sidebar.metric("Total Records", f"{len(df):,}")
st.sidebar.metric("Features Used in Model", len(model_bundle["feature_columns"]))
readmit_rate = (df["readmitted"] == "<30").mean() * 100
st.sidebar.metric("<30-Day Readmission Rate", f"{readmit_rate:.1f}%")

# ---------------------------------------------------------------- Overview --
if page == "Overview":
    st.subheader("Dataset Snapshot")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", df.shape[1])
    col3.metric("Readmitted <30d", f"{(df['readmitted'] == '<30').sum():,}")
    col4.metric("Not Readmitted Early", f"{(df['readmitted'] != '<30').sum():,}")

    st.markdown("#### Sample Records")
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("#### Target Distribution")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x="readmitted", order=df["readmitted"].value_counts().index, ax=ax)
    ax.set_title("Distribution of Hospital Readmission")
    ax.set_xlabel("Readmission Status")
    ax.set_ylabel("Count")
    st.pyplot(fig)

# --------------------------------------------------------- Exploratory EDA --
elif page == "Exploratory Analysis":
    st.subheader("Exploratory Data Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Demographics", "Readmission Patterns", "Correlations", "Outliers"]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.countplot(data=df, x="gender", ax=ax)
            ax.set_title("Gender Distribution")
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.countplot(data=df, x="race", order=df["race"].value_counts().index, ax=ax)
            ax.set_title("Race Distribution")
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(10, 4.5))
        sns.countplot(data=df, x="age", order=sorted(df["age"].unique()), ax=ax)
        ax.set_title("Age Group Distribution")
        plt.xticks(rotation=45)
        st.pyplot(fig)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(9, 4.5))
            sns.countplot(data=df, x="age", hue="readmitted", order=sorted(df["age"].unique()), ax=ax)
            ax.set_title("Readmission Across Age Groups")
            plt.xticks(rotation=45)
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4.5))
            sns.countplot(data=df, x="gender", hue="readmitted", ax=ax)
            ax.set_title("Readmission by Gender")
            st.pyplot(fig)

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            sns.histplot(df["time_in_hospital"], bins=15, kde=True, ax=ax)
            ax.set_title("Distribution of Time in Hospital")
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            sns.histplot(df["num_medications"], bins=20, kde=True, ax=ax)
            ax.set_title("Distribution of Number of Medications")
            st.pyplot(fig)

    with tab3:
        num_features = [
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "number_diagnoses",
        ]
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(df[num_features].corr(), annot=True, cmap="coolwarm", ax=ax)
        ax.set_title("Correlation Heatmap")
        st.pyplot(fig)

    with tab4:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(x=df["num_medications"], ax=ax)
        ax.set_title("Outlier Detection — Number of Medications")
        st.pyplot(fig)

# --------------------------------------------------------- Model Performance
elif page == "Model Performance":
    st.subheader("Model Comparison")

    metrics = model_bundle["metrics"]
    comparison = pd.DataFrame(
        {
            "Model": list(metrics.keys()),
            "Accuracy": [metrics[m]["Accuracy"] for m in metrics],
            "Precision": [metrics[m]["Precision"] for m in metrics],
            "Recall": [metrics[m]["Recall"] for m in metrics],
            "F1 Score": [metrics[m]["F1 Score"] for m in metrics],
        }
    )
    st.dataframe(comparison.style.format({c: "{:.3f}" for c in comparison.columns[1:]}), use_container_width=True)

    col1, col2 = st.columns(2)
    for col, model_name in zip([col1, col2], metrics.keys()):
        with col:
            st.markdown(f"**{model_name} — Confusion Matrix**")
            fig, ax = plt.subplots(figsize=(4.5, 3.8))
            sns.heatmap(metrics[model_name]["Confusion Matrix"], annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

    st.markdown("#### Top 10 Important Features (Random Forest)")
    importance = model_bundle["importance"].head(10)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(data=importance, x="Importance", y="Feature", ax=ax)
    ax.set_title("Top 10 Important Features")
    st.pyplot(fig)
    st.dataframe(importance, use_container_width=True)

# --------------------------------------------------------- Predict Readmission
elif page == "Predict Readmission":
    st.subheader("Estimate 30-Day Readmission Risk")
    st.caption(
        "Fill in the patient details below. Fields not shown are filled in automatically "
        "using typical (median/mode) values from the dataset."
    )

    model_choice = st.radio("Model", ["Random Forest", "Logistic Regression"], horizontal=True)

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            race = st.selectbox("Race", sorted(df["race"].unique()))
            gender = st.selectbox("Gender", sorted(df["gender"].unique()))
            age = st.selectbox("Age Group", sorted(df["age"].unique()))
            insulin = st.selectbox("Insulin", sorted(df["insulin"].unique()))
            diabetesMed = st.selectbox("On Diabetes Medication", sorted(df["diabetesMed"].unique()))
            change = st.selectbox("Medication Changed", sorted(df["change"].unique()))

        with c2:
            admission_type_id = st.selectbox(
                "Admission Type",
                sorted(df["admission_type_id"].unique()),
                format_func=lambda x: id_maps["admission_type_id"].get(x, f"ID {x}"),
            )
            discharge_disposition_id = st.selectbox(
                "Discharge Disposition",
                sorted(df["discharge_disposition_id"].unique()),
                format_func=lambda x: id_maps["discharge_disposition_id"].get(x, f"ID {x}"),
            )
            admission_source_id = st.selectbox(
                "Admission Source",
                sorted(df["admission_source_id"].unique()),
                format_func=lambda x: id_maps["admission_source_id"].get(x, f"ID {x}"),
            )
            time_in_hospital = st.slider("Time in Hospital (days)", 1, 14, 4)
            number_diagnoses = st.slider("Number of Diagnoses", 1, 16, 7)

        with c3:
            num_lab_procedures = st.slider("Number of Lab Procedures", 0, 130, 43)
            num_procedures = st.slider("Number of Procedures", 0, 6, 1)
            num_medications = st.slider("Number of Medications", 1, 80, 16)
            number_outpatient = st.slider("Outpatient Visits (prior year)", 0, 40, 0)
            number_emergency = st.slider("Emergency Visits (prior year)", 0, 40, 0)
            number_inpatient = st.slider("Inpatient Visits (prior year)", 0, 20, 0)

        submitted = st.form_submit_button("Predict")

    if submitted:
        user_inputs = {
            "race": race,
            "gender": gender,
            "age": age,
            "insulin": insulin,
            "diabetesMed": diabetesMed,
            "change": change,
            "admission_type_id": admission_type_id,
            "discharge_disposition_id": discharge_disposition_id,
            "admission_source_id": admission_source_id,
            "time_in_hospital": time_in_hospital,
            "number_diagnoses": number_diagnoses,
            "num_lab_procedures": num_lab_procedures,
            "num_procedures": num_procedures,
            "num_medications": num_medications,
            "number_outpatient": number_outpatient,
            "number_emergency": number_emergency,
            "number_inpatient": number_inpatient,
        }

        pred, proba = predict_readmission(model_bundle, model_choice, user_inputs)

        st.markdown("---")
        risk_col, gauge_col = st.columns([1, 2])
        with risk_col:
            if pred == 1:
                st.error(f"⚠️ High Risk of Readmission within 30 days")
            else:
                st.success(f"✅ Low Risk of Readmission within 30 days")
            st.metric("Predicted Probability", f"{proba * 100:.1f}%")
        with gauge_col:
            fig, ax = plt.subplots(figsize=(7, 1.2))
            ax.barh([0], [1], color="#e0e0e0")
            ax.barh([0], [proba], color="#d62728" if proba > 0.5 else "#2ca02c")
            ax.set_xlim(0, 1)
            ax.set_yticks([])
            ax.set_xlabel("Readmission Probability")
            st.pyplot(fig)

        st.caption(
            f"Prediction made using **{model_choice}**. This is a portfolio/educational tool, "
            "not a clinical decision-support system."
        )

st.markdown("---")
st.caption("Built with Streamlit · scikit-learn · Data: UCI Diabetes 130-US Hospitals (1999–2008)")
