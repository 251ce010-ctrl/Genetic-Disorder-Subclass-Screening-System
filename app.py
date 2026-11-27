
import os
import json
import requests
import streamlit as st
import pandas as pd

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Genetic Disorder Screening",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 Genetic Disorder Subclass Screening System")
st.write(
    "AI-Based Genetic Disorder Screening Using Support Vector Machine (SVM)"
)

st.warning(
    "Educational prototype only. This system is not a medical diagnosis "
    "and must not replace professional medical advice."
)

# ---------------- CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

API_URL = os.getenv(
    "FLASK_API_URL",
    "https://genetic-disorder-flask-api.onrender.com"
).rstrip("/")

RESULTS_FILE = os.path.join(BASE_DIR, "model_results.json")

FEATURES = [
    "Patient Age",
    "Gender",
    "Genes in mother's side",
    "Inherited from father",
    "Maternal gene",
    "Paternal gene",
    "Blood test result",
    "Birth defects",
    "Symptom 1",
    "Symptom 2",
    "Symptom 3",
    "Symptom 4",
    "Symptom 5"
]

# ---------------- PATIENT INPUT FORM ----------------

st.header("1. Patient Information")

with st.form("patient_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Patient Age",
            min_value=0,
            max_value=120,
            value=4
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        maternal_side = st.selectbox(
            "Genes in mother's side",
            ["Yes", "No"]
        )

        inherited = st.selectbox(
            "Inherited from father",
            ["Yes", "No"]
        )

        maternal_gene = st.selectbox(
            "Maternal gene",
            ["Yes", "No"]
        )

        paternal_gene = st.selectbox(
            "Paternal gene",
            ["Yes", "No"]
        )

        blood_test = st.selectbox(
            "Blood test result",
            ["Positive", "Negative", "Inconclusive", "Not available"]
        )

    with col2:
        birth_defects = st.selectbox(
            "Birth defects",
            ["Yes", "No"]
        )

        symptom1 = st.selectbox("Symptom 1", ["Yes", "No"])
        symptom2 = st.selectbox("Symptom 2", ["Yes", "No"])
        symptom3 = st.selectbox("Symptom 3", ["Yes", "No"])
        symptom4 = st.selectbox("Symptom 4", ["Yes", "No"])
        symptom5 = st.selectbox("Symptom 5", ["Yes", "No"])

    submitted = st.form_submit_button(
        "Predict Disorder Subclass",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------

if submitted:

    patient_data = {
        "Patient Age": age,
        "Gender": gender,
        "Genes in mother's side": maternal_side,
        "Inherited from father": inherited,
        "Maternal gene": maternal_gene,
        "Paternal gene": paternal_gene,
        "Blood test result": blood_test,
        "Birth defects": birth_defects,
        "Symptom 1": symptom1,
        "Symptom 2": symptom2,
        "Symptom 3": symptom3,
        "Symptom 4": symptom4,
        "Symptom 5": symptom5
    }

    try:
        with st.spinner("Connecting to Flask API and predicting..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=patient_data,
                timeout=90
            )

        if response.status_code == 200:

            result = response.json()

            st.success("Prediction completed successfully!")

            prediction = result.get(
                "Predicted Disorder Subclass",
                result.get("prediction", "Prediction unavailable")
            )

            st.subheader("Predicted Disorder Subclass")
            st.info(str(prediction))

            if "scores" in result:

                st.subheader("Relative Class Scores")

                st.caption(
                    "These are model scores, not calibrated probabilities."
                )

                scores = result["scores"]

                if isinstance(scores, dict):

                    score_df = pd.DataFrame(
                        list(scores.items()),
                        columns=["Disorder Subclass", "Score"]
                    )

                    st.dataframe(
                        score_df,
                        use_container_width=True
                    )

        else:
            st.error(
                f"Flask API Error: {response.status_code} - {response.text}"
            )

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to Flask API. Please check the Render service."
        )

    except requests.exceptions.Timeout:
        st.error(
            "Flask API request timed out. The free Render service may be "
            "starting. Please try again."
        )

    except Exception as error:
        st.error(f"Error: {error}")

# ---------------- MODEL EVALUATION ----------------

st.divider()
st.header("2. Model Evaluation")

if os.path.exists(RESULTS_FILE):

    try:
        with open(RESULTS_FILE, "r", encoding="utf-8") as file:
            results = json.load(file)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Selected Kernel",
            str(results.get("best_kernel", "N/A")).upper()
        )

        col2.metric(
            "Test Accuracy",
            f"{results.get('test_accuracy', 0):.2%}"
        )

        col3.metric(
            "Macro-F1 Score",
            f"{results.get('test_macro_f1', 0):.3f}"
        )

        col4.metric(
            "Majority Baseline",
            f"{results.get('baseline_accuracy', 0):.2%}"
        )

        st.caption(
            "Macro-F1 gives equal importance to each disorder subclass. "
            "Accuracy alone may hide poor performance on rare classes."
        )

        # Kernel comparison

        st.subheader("Kernel Comparison")

        comparison = results.get("comparison", [])

        if comparison:
            comparison_df = pd.DataFrame(comparison)

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("Kernel comparison data is unavailable.")

        # Classification report

        st.subheader("Per-Class Classification Report")

        report = results.get("classification_report", {})

        if report:
            report_df = pd.DataFrame(report).transpose()

            st.dataframe(
                report_df,
                use_container_width=True
            )

            st.caption(
                "A zero-recall class means the model did not correctly "
                "identify any actual samples belonging to that class."
            )

        # Confusion matrix

        st.subheader("Confusion Matrix")

        matrix = results.get("confusion_matrix", [])

        if matrix:
            matrix_df = pd.DataFrame(matrix)

            st.dataframe(
                matrix_df,
                use_container_width=True
            )

        st.caption(
            "This evaluation is based on the held-out test dataset."
        )

    except Exception as error:
        st.error(f"Unable to load evaluation results: {error}")

else:
    st.info(
        "model_results.json not found. Run train_model.py to generate "
        "the model evaluation results."
    )

st.divider()

st.caption(
    "Genetic Disorder Subclass Screening System | SVM | Flask | Streamlit"
)

