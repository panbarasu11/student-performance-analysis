"""
predict.py
----------
Standalone prediction module. Loads the trained model/scaler/encoder
and exposes a `predict_student_performance()` function used by both
the Streamlit app and any script/CLI usage.

Example:
    python predict.py
"""

import numpy as np
import pandas as pd
import joblib

from utils.helper import get_suggestion, get_risk_level

MODELS_DIR = "models"


def _ensure_model_compatibility(model):
    """Fix partial/legacy pickles where sklearn attributes are missing."""
    if hasattr(model, "predict_proba") and not hasattr(model, "multi_class"):
        try:
            model.multi_class = "auto"
            if not hasattr(model, "n_features_in_") and hasattr(model, "coef_"):
                model.n_features_in_ = model.coef_.shape[1]
        except Exception:
            pass
    return model


def load_artifacts():
    model = joblib.load(f"{MODELS_DIR}/student_model.pkl")
    model = _ensure_model_compatibility(model)
    scaler = joblib.load(f"{MODELS_DIR}/scaler.pkl")
    label_encoder = joblib.load(f"{MODELS_DIR}/label_encoder.pkl")
    feature_columns = joblib.load(f"{MODELS_DIR}/feature_columns.pkl")
    return model, scaler, label_encoder, feature_columns


def build_feature_row(student_input: dict, feature_columns: list) -> pd.DataFrame:
    """
    Converts a raw student input dict (from a form or API call) into a
    single-row DataFrame that exactly matches the one-hot-encoded
    column layout the model was trained on.
    """
    row = {col: 0 for col in feature_columns}

    # Numeric passthrough fields
    numeric_map = {
        "Age": student_input.get("Age", 20),
        "Attendance_Percentage": student_input.get("Attendance_Percentage"),
        "Study_Hours": student_input.get("Study_Hours"),
        "Assignment_Score": student_input.get("Assignment_Score"),
        "Internal_Marks": student_input.get("Internal_Marks"),
        "Previous_CGPA": student_input.get("Previous_CGPA"),
        "Previous_Percentage": student_input.get("Previous_Percentage",
                                                   student_input.get("Previous_CGPA", 6) * 9.5),
        "Lab_Marks": student_input.get("Lab_Marks"),
        "Project_Marks": student_input.get("Project_Marks"),
        "Participation": student_input.get("Participation"),
        "Sleep_Hours": student_input.get("Sleep_Hours"),
        "Absences": student_input.get("Absences"),
    }
    for k, v in numeric_map.items():
        if k in row:
            row[k] = v

    # One-hot categorical fields — must match encode_categorical_onehot()
    # naming convention: <Column>_<Value>, with drop_first=True.
    if student_input.get("Gender") == "Male" and "Gender_Male" in row:
        row["Gender_Male"] = 1
    if student_input.get("Extra_Curricular_Activities") == "Yes" and \
            "Extra_Curricular_Activities_Yes" in row:
        row["Extra_Curricular_Activities_Yes"] = 1
    if student_input.get("Internet_Access") == "Yes" and "Internet_Access_Yes" in row:
        row["Internet_Access_Yes"] = 1

    family_support = student_input.get("Family_Support", "Medium")
    if f"Family_Support_{family_support}" in row:
        row[f"Family_Support_{family_support}"] = 1

    return pd.DataFrame([row])[feature_columns]


def predict_student_performance(student_input: dict) -> dict:
    """
    Main prediction function.

    Input: dict with student feature values (see build_feature_row for keys)
    Output: dict with:
        - performance_category
        - probability (of predicted class)
        - risk_level
        - confidence_score
        - suggestion
        - class_probabilities (dict of all classes -> probability)
    """
    model, scaler, label_encoder, feature_columns = load_artifacts()

    X = build_feature_row(student_input, feature_columns)
    X_scaled = scaler.transform(X)

    pred_encoded = model.predict(X_scaled)[0]
    category = label_encoder.inverse_transform([pred_encoded])[0]

    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_scaled)[0]
        except AttributeError:
            if not hasattr(model, "multi_class"):
                model.multi_class = "auto"
            proba = model.predict_proba(X_scaled)[0]

        class_probabilities = {
            label_encoder.inverse_transform([i])[0]: round(float(p), 4)
            for i, p in enumerate(proba)
        }
        confidence = float(np.max(proba))
    else:
        class_probabilities = {category: 1.0}
        confidence = 1.0

    return {
        "performance_category": category,
        "probability": round(confidence, 4),
        "confidence_score": round(confidence * 100, 2),
        "risk_level": get_risk_level(category),
        "suggestion": get_suggestion(category),
        "class_probabilities": class_probabilities,
    }


if __name__ == "__main__":
    sample_student = {
        "Student_Name": "Aisha Nair",
        "Age": 20,
        "Gender": "Female",
        "Attendance_Percentage": 92,
        "Study_Hours": 5.5,
        "Assignment_Score": 88,
        "Internal_Marks": 82,
        "Previous_CGPA": 8.4,
        "Lab_Marks": 85,
        "Project_Marks": 90,
        "Participation": 8,
        "Extra_Curricular_Activities": "Yes",
        "Internet_Access": "Yes",
        "Family_Support": "High",
        "Sleep_Hours": 7,
        "Absences": 2,
    }

    result = predict_student_performance(sample_student)
    print("Prediction Result:")
    for k, v in result.items():
        print(f"  {k}: {v}")
