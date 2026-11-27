
import os
import joblib
import pandas as pd

from flask import Flask, request, jsonify
from flask_cors import CORS

# ---------------- FLASK CONFIGURATION ----------------

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "svm_model.pkl")

# ---------------- LOAD TRAINED MODEL ----------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "svm_model.pkl not found. Please add the trained model file."
    )

bundle = joblib.load(MODEL_PATH)

# Support both bundled and direct model files
if isinstance(bundle, dict) and "model" in bundle:
    model = bundle["model"]
    FEATURES = bundle.get("features", [])
    LABELS = bundle.get("labels", [])
else:
    model = bundle
    FEATURES = []
    LABELS = []

# ---------------- HOME ROUTE ----------------

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Genetic Disorder Screening API is running",
        "model": "Support Vector Machine",
        "status": "Success"
    })

# ---------------- PREDICTION ROUTE ----------------

@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Please send patient details as JSON."
            }), 400

        input_df = pd.DataFrame([data])

        # Add missing training features if required
        if FEATURES:
            for feature in FEATURES:
                if feature not in input_df.columns:
                    input_df[feature] = None

            input_df = input_df[FEATURES]

        prediction = model.predict(input_df)[0]

        result = {
            "Predicted Disorder Subclass": str(prediction)
        }

        # Decision scores are not probabilities
        if hasattr(model, "decision_function"):
            try:
                scores = model.decision_function(input_df)

                if getattr(scores, "ndim", 1) == 1:
                    result["scores"] = {
                        str(LABELS[1] if len(LABELS) > 1 else "Class 1"):
                        float(scores[0])
                    }
                else:
                    class_names = (
                        LABELS if len(LABELS) == scores.shape[1]
                        else [str(c) for c in model.classes_]
                    )

                    result["scores"] = {
                        str(name): float(score)
                        for name, score in zip(class_names, scores[0])
                    }

            except Exception:
                pass

        return jsonify(result), 200

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 500

# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
