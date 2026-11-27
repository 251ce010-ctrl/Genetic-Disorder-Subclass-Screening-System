
import os
import joblib
import pandas as pd
import numpy as np

from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load trained model bundle
bundle = joblib.load("svm_model.pkl")

if isinstance(bundle, dict):
    model = bundle["model"]
    features = bundle["features"]
    labels = bundle.get("labels", [])
else:
    model = bundle
    features = None
    labels = []

# Identify numeric columns from the original training dataset
training_df = pd.read_csv("train_genetic_disorders.csv")

target = "Disorder Subclass"

drop_columns = [
    "Patient Id",
    "Patient First Name",
    "Family Name",
    "Father's name",
    "Institute Name",
    "Location of Institute"
]

training_df = training_df.dropna(subset=[target]).copy()

training_df.drop(
    columns=[c for c in drop_columns if c in training_df.columns],
    inplace=True
)

X_train_data = training_df.drop(columns=[target])

X_train_data = X_train_data.loc[
    :, X_train_data.nunique(dropna=False) > 1
]

if features is not None:
    X_train_data = X_train_data[features]

numeric_features = X_train_data.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Genetic Disorder Screening API is running",
        "model": "Support Vector Machine",
        "status": "Success"
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        if not data:
            return jsonify({
                "error": "No input data received"
            }), 400

        # Convert input to DataFrame
        input_df = pd.DataFrame([data])

        # Match model training features
        if features is not None:

            for column in features:
                if column not in input_df.columns:
                    input_df[column] = np.nan

            input_df = input_df[features]

        # Convert only numeric training columns
        for column in numeric_features:

            if column in input_df.columns:

                input_df[column] = input_df[column].replace({
                    "Yes": 1,
                    "No": 0,
                    "yes": 1,
                    "no": 0
                })

                input_df[column] = pd.to_numeric(
                    input_df[column],
                    errors="coerce"
                )

        # Predict disorder subclass
        prediction = model.predict(input_df)[0]

        result = {
            "Predicted Disorder Subclass": str(prediction)
        }

        # Get decision scores
        if hasattr(model, "decision_function"):

            scores = model.decision_function(input_df)

            if np.ndim(scores) == 1:

                result["scores"] = {
                    str(model.classes_[1]): float(scores[0]),
                    str(model.classes_[0]): float(-scores[0])
                }

            else:

                result["scores"] = {
                    str(class_name): float(score)
                    for class_name, score in zip(
                        model.classes_,
                        scores[0]
                    )
                }

        return jsonify(result)

    except Exception as e:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port
    )


