# Hospital Readmission Prediction (Diabetes)

An end-to-end machine learning project to predict whether a diabetic patient will be readmitted to hospital within 30 days, using the UCI Diabetes 130-US Hospitals dataset. The project covers the full data science pipeline — from raw data understanding through cleaning, exploratory analysis, and binary classification modeling — and ships with an interactive Streamlit dashboard.

---

## 🚀 Live Dashboard

The project includes `app.py`, a Streamlit dashboard with four sections:

- **Overview** — dataset snapshot, sample records, target distribution
- **Exploratory Analysis** — demographics, readmission patterns, correlation heatmap, outlier detection
- **Model Performance** — accuracy/precision/recall/F1 comparison, confusion matrices, top-10 feature importances
- **Predict Readmission** — interactive form that estimates a patient's 30-day readmission risk using either model

### Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects `cleaned_diabetic_data.csv` (or `diabetic_data.csv` as a fallback) and `IDS_mapping.csv` to be in the same folder as `app.py`. Models are trained on first launch and cached for the session, so no separate training step or saved model file is required.

---

## Dataset

| File | Description |
|------|-------------|
| `diabetic_data.csv` | 101,766 patient encounter records with 50 features |
| `IDS_mapping.csv` | Lookup table mapping numeric IDs to human-readable labels (admission type, discharge disposition, admission source) |
| `cleaned_diabetic_data.csv` | Cleaned and imputed dataset produced during the cleaning phase |

### Target Variable

`readmitted` — binarized for modeling:

| Value | Meaning | Count |
|-------|---------|-------|
| `<30` → `1` | Readmitted within 30 days (positive class) | 11,357 |
| `NO` / `>30` → `0` | Not readmitted early (negative class) | 90,409 |

### Key Features

- **Demographics:** `race`, `gender`, `age`
- **Encounter info:** `admission_type_id`, `discharge_disposition_id`, `admission_source_id`, `time_in_hospital`
- **Clinical:** `num_lab_procedures`, `num_procedures`, `num_medications`, `number_diagnoses`, `diag_1`, `diag_2`, `diag_3`
- **Lab results:** `max_glu_serum`, `A1Cresult`
- **Medications:** 23 diabetes-related drug columns (e.g. `metformin`, `insulin`, `glipizide`)
- **Prior visits:** `number_outpatient`, `number_emergency`, `number_inpatient`

---

## Project Structure

```
├── diabetic_data.csv                              # Raw patient encounter data
├── IDS_mapping.csv                                # ID-to-label mapping reference
├── cleaned_diabetic_data.csv                      # Cleaned data (pipeline output)
├── Hospital_Readmission_Prediction__Diabetes_.ipynb  # Main notebook (full pipeline)
├── app.py                                         # Streamlit dashboard
├── requirements.txt                               # Python dependencies
└── README.md
```

---

## Pipeline Overview

### 1. Data Understanding
- Loaded 101,766 records across 50 columns
- Inspected data types, shape, and summary statistics
- Identified `?` as a missing value placeholder across multiple columns
- Reviewed target variable (`readmitted`) distribution

### 2. Data Cleaning
- Replaced all `?` placeholders with `NaN`
- Dropped columns exceeding 40% missing values
- Removed duplicate rows
- Imputed missing values — median for numeric columns, mode for categorical columns
- Exported cleaned data as `cleaned_diabetic_data.csv`

### 3. Exploratory Data Analysis
- **Univariate:** distributions of readmission status, gender, age group, race, time in hospital, number of medications
- **Bivariate:** readmission rates by age group and gender
- **Correlation heatmap:** relationships among 8 key numeric features
- **Outlier detection:** boxplot on `num_medications`

### 4. Predictive Modeling
- Binarized target: `1` = readmitted `<30` days, `0` = otherwise
- Dropped ID columns (`encounter_id`, `patient_nbr`)
- Label-encoded all categorical features
- 80/20 train/test split (`random_state=42`)
- Applied `StandardScaler` for feature normalization
- Trained and evaluated two models:

| Model | Metrics |
|-------|---------|
| Logistic Regression | Accuracy, Precision, Recall, F1, Confusion Matrix |
| Random Forest (100 trees) | Accuracy, Precision, Recall, F1 |

- Side-by-side model comparison table
- Top 10 feature importances from Random Forest

### 5. Interactive Dashboard (`app.py`)
- Rebuilds the cleaning + encoding + scaling + training pipeline in-app (cached with `st.cache_resource` so it only runs once per session)
- Lets a user enter patient details for a curated set of high-signal fields (demographics, admission info, visit counts, insulin/medication status); all other model features fall back to dataset medians/modes
- Returns a predicted readmission risk (High/Low) and probability score from either model

---

## Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run the Notebook

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
jupyter notebook Hospital_Readmission_Prediction__Diabetes_.ipynb
```

### Run the Dashboard

```bash
streamlit run app.py
```

---

## Data Source

Strack, B., DeShazo, J. P., Gennings, C., et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International.

Dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
