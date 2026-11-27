
import os
import joblib
import pandas as pd
import numpy as np

from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load trained SVM model
bundle = joblib.load("svm_model.pkl")

if isinstance(bundle, dict):
    model = bundle["model"]
    features = bundle["features"]
    labels = bundle.get("labels", None)
else:
    model = bundle
    features = None
    labels = None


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
            return jsonify({"error": "No input data received"}), 400

        # Convert input into DataFrame
        input_df = pd.DataFrame([data])

        # Convert Yes/No values into numeric values
        for column in input_df.columns:
            if input_df[column].dtype == "object":
                input_df[column] = input_df[column].replace({
                    "Yes": 1,
                    "No": 0,
                    "yes": 1,
                    "no": 0
                })

        # Match training features
        if features is not None:

            for column in features:
                if column not in input_df.columns:
                    input_df[column] = np.nan

            input_df = input_df[features]

        # Make prediction
        prediction = model.predict(input_df)[0]

        result = {
            "Predicted Disorder Subclass": str(prediction)
        }

        # Get decision scores if supported
        if hasattr(model, "decision_function"):
            scores = model.decision_function(input_df)

            if np.ndim(scores) == 1:
                score_values = {
                    str(model.classes_[1]): float(scores[0]),
                    str(model.classes_[0]): float(-scores[0])
                }
            else:
                score_values = {
                    str(class_name): float(score)
                    for class_name, score in zip(
                        model.classes_,
                        scores[0]
                    )
                }

            result["scores"] = score_values

        return jsonify(result)

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

