"""
preprocessing.py
-----------------
All data cleaning / preprocessing logic for the Student Performance
Prediction project lives here, so it can be reused identically by
train_model.py, predict.py, and the Streamlit app.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

NUMERIC_FEATURES = [
    "Age",
    "Attendance_Percentage",
    "Study_Hours",
    "Assignment_Score",
    "Internal_Marks",
    "Previous_CGPA",
    "Previous_Percentage",
    "Lab_Marks",
    "Project_Marks",
    "Participation",
    "Sleep_Hours",
    "Absences",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Extra_Curricular_Activities",
    "Internet_Access",
    "Family_Support",
]

TARGET_COLUMN = "Performance_Category"


def load_dataset(path: str) -> pd.DataFrame:
    """Load the raw CSV dataset from disk."""
    return pd.read_csv(path)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing numeric values with the column median (robust to
    outliers) and missing categorical values with the column mode.
    """
    df = df.copy()
    for col in NUMERIC_FEATURES:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    for col in CATEGORICAL_FEATURES:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows."""
    return df.drop_duplicates().reset_index(drop=True)


def detect_and_cap_outliers(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    """
    Cap outliers using the IQR method (winsorization) rather than
    dropping rows, so we don't lose valuable training data.
    """
    df = df.copy()
    columns = columns or NUMERIC_FEATURES
    for col in columns:
        if col not in df.columns:
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def encode_categorical_onehot(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    """One-hot encode nominal categorical features."""
    df = df.copy()
    columns = columns or CATEGORICAL_FEATURES
    columns = [c for c in columns if c in df.columns]
    return pd.get_dummies(df, columns=columns, drop_first=True)


def encode_target(df: pd.DataFrame, target_col=TARGET_COLUMN, encoder: LabelEncoder = None):
    """
    Label-encode the target column. Returns (df_with_encoded_target,
    fitted_encoder). Pass an already-fitted encoder to reuse it (e.g.
    during inference).
    """
    df = df.copy()
    if encoder is None:
        encoder = LabelEncoder()
        df[target_col] = encoder.fit_transform(df[target_col])
    else:
        df[target_col] = encoder.transform(df[target_col])
    return df, encoder


def scale_features(X_train, X_test=None, scaler: StandardScaler = None):
    """
    Standardize numeric features (mean 0, std 1). Fits a new scaler if
    none is provided; otherwise reuses the given one (for inference).
    """
    if scaler is None:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
    else:
        X_train_scaled = scaler.transform(X_train)

    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, scaler

    return X_train_scaled, scaler


def full_preprocessing_pipeline(df: pd.DataFrame):
    """
    Runs the complete preprocessing pipeline end-to-end and returns
    the cleaned, encoded dataframe ready for train/test split.
    """
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = detect_and_cap_outliers(df)
    df = encode_categorical_onehot(df)
    return df
