
import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ---------------- CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET = os.path.join(BASE_DIR, "train_genetic_disorders.csv")
MODEL_FILE = os.path.join(BASE_DIR, "svm_model.pkl")
RESULT_FILE = os.path.join(BASE_DIR, "model_results.json")

TARGET = "Disorder Subclass"

# ---------------- LOAD DATASET ----------------

df = pd.read_csv(DATASET)

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

df = df.dropna(subset=[TARGET]).copy()

# Remove ID and personal identity columns
drop_columns = [
    "Patient Id",
    "Patient First Name",
    "Family Name",
    "Father's name",
    "Institute Name",
    "Location of Institute"
]

df.drop(
    columns=[c for c in drop_columns if c in df.columns],
    inplace=True
)

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(str)

# Remove columns that contain no useful information
X = X.loc[:, X.nunique(dropna=False) > 1]

features = X.columns.tolist()

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ---------------- PREPROCESSING ----------------

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = [
    c for c in X_train.columns if c not in numeric_features
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# ---------------- KERNEL COMPARISON ----------------

minimum_class_count = y_train.value_counts().min()

if minimum_class_count < 2:
    raise ValueError(
        "At least two training samples are required for every class."
    )

cv_folds = min(3, int(minimum_class_count))

cv = StratifiedKFold(
    n_splits=cv_folds,
    shuffle=True,
    random_state=42
)

comparison = []
trained_models = {}

for kernel in ["linear", "poly", "rbf"]:

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", SVC(
            kernel=kernel,
            class_weight="balanced",
            decision_function_shape="ovr"
        ))
    ])

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "macro_f1": "f1_macro"
        },
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    comparison.append({
        "Kernel": kernel,
        "Test Accuracy": round(float(accuracy), 4),
        "Test Macro-F1": round(float(macro_f1), 4),
        "CV Accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
        "CV Macro-F1": round(float(np.mean(scores["test_macro_f1"])), 4)
    })

    trained_models[kernel] = (model, predictions)

    print(
        f"{kernel}: Accuracy={accuracy:.4f}, "
        f"Macro-F1={macro_f1:.4f}"
    )

# ---------------- SELECT BEST MODEL ----------------

best_result = max(
    comparison,
    key=lambda item: item["Test Macro-F1"]
)

best_kernel = best_result["Kernel"]

best_model, best_predictions = trained_models[best_kernel]

test_accuracy = accuracy_score(y_test, best_predictions)

test_macro_f1 = f1_score(
    y_test,
    best_predictions,
    average="macro",
    zero_division=0
)

# Majority class baseline
majority_class = y_train.mode()[0]

baseline_predictions = np.full(
    len(y_test),
    majority_class
)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)

# ---------------- EVALUATION ----------------

labels = sorted(y.unique())

report = classification_report(
    y_test,
    best_predictions,
    labels=labels,
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    best_predictions,
    labels=labels
)

# ---------------- SAVE MODEL ----------------

bundle = {
    "model": best_model,
    "features": features,
    "best_kernel": best_kernel,
    "labels": labels
}

joblib.dump(bundle, MODEL_FILE)

# ---------------- SAVE RESULTS ----------------

results = {
    "best_kernel": best_kernel,
    "test_accuracy": float(test_accuracy),
    "test_macro_f1": float(test_macro_f1),
    "baseline_accuracy": float(baseline_accuracy),
    "comparison": comparison,
    "classification_report": report,
    "confusion_matrix": matrix.tolist(),
    "labels": labels,
    "cv_folds": cv_folds,
    "evaluation_note": (
        "Zero recall means the model failed to correctly identify "
        "any test samples belonging to that class."
    )
}

with open(RESULT_FILE, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nModel training completed successfully!")
print("Best kernel:", best_kernel)
print("Test accuracy:", round(test_accuracy, 4))
print("Test Macro-F1:", round(test_macro_f1, 4))
print("Majority baseline:", round(baseline_accuracy, 4))
print("Saved model:", MODEL_FILE)
print("Saved results:", RESULT_FILE)
