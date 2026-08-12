"""
pages/Model_Performance.py
---------------------------
Displays model comparison tables, confusion matrix, and best-model
justification, reading directly from the artifacts saved by
train_model.py.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Model Performance | Student Performance", page_icon="📈", layout="wide")

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(135deg, #081120 0%, #0f172a 35%, #0f766e 100%);
        }
        .stDataFrame {
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(45, 212, 191, 0.35);
            border-radius: 14px;
        }
        h1, h2, h3, h4 {
            color: #f8fafc;
        }
        p, div, span, label {
            color: #dfeaf5;
        }
        .stAlert {
            background: rgba(15, 23, 42, 0.7);
            border-left: 4px solid #2dd4bf;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("## 📈 Model Performance")
st.caption("Comparison of all trained ML models and details of the selected best model.")
st.markdown("---")

COMPARISON_PATH = "models/model_comparison.csv"
BEST_INFO_PATH = "models/best_model_info.txt"
CM_IMAGE_PATH = "screenshots/eda/confusion_matrix_best_model.png"
FI_IMAGE_PATH = "screenshots/eda/feature_importance.png"

if not os.path.exists(COMPARISON_PATH):
    st.error("⚠️ No model comparison found. Please run `python train_model.py` first.")
    st.stop()

comparison_df = pd.read_csv(COMPARISON_PATH, index_col=0)

# ---------------------------------------------------------------------------
# Best model summary
# ---------------------------------------------------------------------------
if os.path.exists(BEST_INFO_PATH):
    with open(BEST_INFO_PATH) as f:
        best_info = f.read()
    best_model_name = best_info.split("\n")[0].replace("Best Model: ", "")

    st.markdown(
        f"""
        <div style="background: rgba(46, 204, 113, 0.1); border: 1px solid rgba(46, 204, 113, 0.4);
                    border-radius: 14px; padding: 1.2rem 1.6rem; margin-bottom: 1rem;">
            <h4 style="margin-top:0;">🏆 Best Model: {best_model_name}</h4>
            <p>Selected automatically based on the highest weighted F1 Score across all
            trained algorithms — F1 balances precision and recall, which matters here since
            the four performance categories are not perfectly balanced (few students fall in
            "Excellent" or "At Risk" compared to "Good"/"Average").</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Metric tables
# ---------------------------------------------------------------------------
st.markdown("#### 📋 Full Model Comparison")
st.dataframe(
    comparison_df.style.highlight_max(
        subset=["accuracy", "precision", "recall", "f1_score"], color="#2ecc7133"
    ),
    use_container_width=True,
)

col1, col2 = st.columns(2)
with col1:
    st.markdown("#### 🎯 Accuracy by Model")
    st.bar_chart(comparison_df["accuracy"])
with col2:
    st.markdown("#### ⚖️ F1 Score by Model")
    st.bar_chart(comparison_df["f1_score"])

st.markdown("---")

# ---------------------------------------------------------------------------
# Confusion matrix & feature importance images
# ---------------------------------------------------------------------------
img_col1, img_col2 = st.columns(2)
with img_col1:
    st.markdown("#### 🔷 Confusion Matrix (Best Model)")
    if os.path.exists(CM_IMAGE_PATH):
        st.image(CM_IMAGE_PATH, width=750)
    else:
        st.info("Run train_model.py to generate the confusion matrix.")

with img_col2:
    st.markdown("#### 🌟 Feature Importance (Best Model)")
    if os.path.exists(FI_IMAGE_PATH):
        st.image(FI_IMAGE_PATH, width=720)
    else:
        st.info("Feature importance is only available for tree-based models.")

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# Add a small CSS block to keep the confusion matrix labels from colliding
st.markdown(
    """
    <style>
        div[data-testid="stImage"] {
            overflow: visible !important;
        }
        .stImage > img {
            border-radius: 12px;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.2);
            max-width: 100%;
            height: auto;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")
st.caption(
    "Metrics are computed on a held-out 20% test set, plus 5-fold cross-validation "
    "(cv_f1_mean / cv_f1_std columns) to check for overfitting."
)
