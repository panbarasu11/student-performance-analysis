"""
train_model.py
---------------
End-to-end training pipeline for the Student Performance Prediction
project.

What this script does:
    1. Loads the raw dataset
    2. Runs the full preprocessing pipeline (missing values, duplicates,
       outliers, encoding)
    3. Generates EDA charts (saved to screenshots/eda/)
    4. Splits data into train/test (80:20)
    5. Scales numeric features
    6. Trains 7 different classification models
    7. Evaluates and compares them (accuracy, precision, recall, F1, ROC-AUC,
       cross-validation)
    8. Automatically selects the best model based on F1 score
    9. Saves the best model, the scaler, and the label encoder to models/
    10. Saves the comparison table and confusion matrix for the best model

Run with:
    python train_model.py
"""

import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from utils.preprocessing import (
    load_dataset,
    handle_missing_values,
    remove_duplicates,
    detect_and_cap_outliers,
    encode_categorical_onehot,
    encode_target,
    scale_features,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from utils.evaluation import (
    evaluate_model,
    get_confusion_matrix,
    cross_validate_model,
    build_comparison_table,
    select_best_model,
)

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

DATASET_PATH = "dataset/student_data.csv"
MODELS_DIR = "models"
EDA_DIR = "screenshots/eda"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EDA_DIR, exist_ok=True)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


# ---------------------------------------------------------------------------
# STEP 1: Load data
# ---------------------------------------------------------------------------
print("=" * 70)
print("STEP 1: Loading dataset")
print("=" * 70)
df_raw = load_dataset(DATASET_PATH)
print(f"Raw shape: {df_raw.shape}")
print(df_raw.head())

# ---------------------------------------------------------------------------
# STEP 2: Preprocessing (shown step-by-step, per the project spec)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 2: Preprocessing")
print("=" * 70)

print(f"Missing values before cleaning:\n{df_raw.isnull().sum()[df_raw.isnull().sum() > 0]}")
df = handle_missing_values(df_raw)
print("✔ Missing values handled (median/mode imputation)")

before = len(df)
df = remove_duplicates(df)
print(f"✔ Duplicates removed: {before - len(df)} rows dropped")

df = detect_and_cap_outliers(df)
print("✔ Outliers capped using IQR method")

# ---------------------------------------------------------------------------
# STEP 3: EDA (saved as PNGs since this is a headless script)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 3: Exploratory Data Analysis -> screenshots/eda/")
print("=" * 70)

# Class distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x=TARGET_COLUMN, order=df[TARGET_COLUMN].value_counts().index,
              palette="viridis")
plt.title("Class Distribution: Performance Category")
plt.xlabel("Performance Category")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{EDA_DIR}/class_distribution.png", dpi=120)
plt.close()

# Attendance distribution
plt.figure(figsize=(7, 5))
sns.histplot(df["Attendance_Percentage"], kde=True, color="steelblue")
plt.title("Attendance Percentage Distribution")
plt.tight_layout()
plt.savefig(f"{EDA_DIR}/attendance_distribution.png", dpi=120)
plt.close()

# Study hours distribution
plt.figure(figsize=(7, 5))
sns.histplot(df["Study_Hours"], kde=True, color="seagreen")
plt.title("Study Hours Distribution")
plt.tight_layout()
plt.savefig(f"{EDA_DIR}/study_hours_distribution.png", dpi=120)
plt.close()

# CGPA distribution
plt.figure(figsize=(7, 5))
sns.histplot(df["Previous_CGPA"], kde=True, color="darkorange")
plt.title("Previous CGPA Distribution")
plt.tight_layout()
plt.savefig(f"{EDA_DIR}/cgpa_distribution.png", dpi=120)
plt.close()

# Boxplots for key numeric features
plt.figure(figsize=(12, 6))
df[NUMERIC_FEATURES].boxplot(rot=45)
plt.title("Boxplots of Numeric Features (Outlier Check)")
plt.tight_layout()
plt.savefig(f"{EDA_DIR}/boxplots.png", dpi=120)
plt.close()

# Correlation heatmap
plt.figure(figsize=(10, 8))
corr = df[NUMERIC_FEATURES].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.savefig(f"{EDA_DIR}/correlation_heatmap.png", dpi=120)
plt.close()

# Scatterplot: Attendance vs CGPA colored by category
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Attendance_Percentage", y="Previous_CGPA",
                 hue=TARGET_COLUMN, palette="viridis", alpha=0.7)
plt.title("Attendance vs Previous CGPA by Performance Category")
plt.tight_layout()
plt.savefig(f"{EDA_DIR}/scatter_attendance_cgpa.png", dpi=120)
plt.close()

# Pair plot (sampled for speed)
sample_df = df.sample(min(300, len(df)), random_state=42)
pair_cols = ["Attendance_Percentage", "Study_Hours", "Previous_CGPA",
             "Assignment_Score", TARGET_COLUMN]
g = sns.pairplot(sample_df[pair_cols], hue=TARGET_COLUMN, palette="viridis", corner=True)
g.fig.suptitle("Pair Plot of Key Features", y=1.02)
g.savefig(f"{EDA_DIR}/pairplot.png", dpi=120)
plt.close("all")

print(f"✔ EDA charts saved to {EDA_DIR}/")

# ---------------------------------------------------------------------------
# STEP 4: Encoding
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 4: Encoding categorical features + target")
print("=" * 70)

df_encoded = encode_categorical_onehot(df)
df_encoded, label_encoder = encode_target(df_encoded)
print(f"✔ One-hot encoded categorical features. New shape: {df_encoded.shape}")
print(f"✔ Target classes: {list(label_encoder.classes_)}")

# ---------------------------------------------------------------------------
# STEP 5: Feature selection + train/test split
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 5: Train/Test Split (80:20)")
print("=" * 70)

X = df_encoded.drop(columns=[TARGET_COLUMN])
y = df_encoded[TARGET_COLUMN]
feature_columns = list(X.columns)  # save for inference-time alignment

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# ---------------------------------------------------------------------------
# STEP 6: Feature scaling
# ---------------------------------------------------------------------------
X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
print("✔ Features scaled with StandardScaler")

# ---------------------------------------------------------------------------
# STEP 7: Train multiple models
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 7: Training multiple models")
print("=" * 70)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, multi_class="auto"),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(probability=True, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

if HAS_XGB:
    models["XGBoost"] = XGBClassifier(
        random_state=42, eval_metric="mlogloss", verbosity=0
    )

results = {}
trained_models = {}

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train_scaled, y_train)
    if hasattr(model, "predict_proba") and not hasattr(model, "multi_class"):
        model.multi_class = "auto"
    metrics = evaluate_model(model, X_test_scaled, y_test)
    cv_mean, cv_std = cross_validate_model(model, X_train_scaled, y_train)
    metrics["cv_f1_mean"] = cv_mean
    metrics["cv_f1_std"] = cv_std
    results[name] = metrics
    trained_models[name] = model
    print(
        f"  -> Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f} "
        f"| CV F1: {cv_mean:.4f} (+/- {cv_std:.4f})"
    )

# ---------------------------------------------------------------------------
# STEP 8: Compare + select best model
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 8: Model Comparison")
print("=" * 70)

comparison_df = build_comparison_table(results)
print(comparison_df)
comparison_df.to_csv(f"{MODELS_DIR}/model_comparison.csv")

best_name, best_metrics = select_best_model(results, primary_metric="f1_score")
best_model = trained_models[best_name]
print(f"\n🏆 Best model selected: {best_name}")
print(f"   Reason: Highest F1 Score ({best_metrics['f1_score']:.4f}) among all "
      f"trained models, balancing precision and recall across all 4 classes.")

# Confusion matrix for best model
cm = get_confusion_matrix(best_model, X_test_scaled, y_test)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{EDA_DIR}/confusion_matrix_best_model.png", dpi=120)
plt.close()

# Feature importance (if available)
if hasattr(best_model, "feature_importances_"):
    importances = pd.Series(best_model.feature_importances_, index=feature_columns)
    importances = importances.sort_values(ascending=False).head(15)
    plt.figure(figsize=(8, 6))
    importances.plot(kind="barh", color="teal")
    plt.gca().invert_yaxis()
    plt.title(f"Top 15 Feature Importances - {best_name}")
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/feature_importance.png", dpi=120)
    plt.close()

# ---------------------------------------------------------------------------
# STEP 9: Save artifacts
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 9: Saving model artifacts")
print("=" * 70)

joblib.dump(best_model, f"{MODELS_DIR}/student_model.pkl")
joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
joblib.dump(label_encoder, f"{MODELS_DIR}/label_encoder.pkl")
joblib.dump(feature_columns, f"{MODELS_DIR}/feature_columns.pkl")

with open(f"{MODELS_DIR}/best_model_info.txt", "w") as f:
    f.write(f"Best Model: {best_name}\n")
    f.write(f"Metrics:\n")
    for k, v in best_metrics.items():
        f.write(f"  {k}: {v:.4f}\n" if isinstance(v, (int, float)) else f"  {k}: {v}\n")

print("✔ Saved: models/student_model.pkl")
print("✔ Saved: models/scaler.pkl")
print("✔ Saved: models/label_encoder.pkl")
print("✔ Saved: models/feature_columns.pkl")
print("✔ Saved: models/model_comparison.csv")
print("\n✅ Training pipeline complete!")
