"""
app.py
------
Main entry point for the Streamlit multi-page application.
Renders the Home page. Other pages live in pages/ and are
auto-discovered by Streamlit's multipage navigation.
"""

import streamlit as st

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS — gives the app a professional look instead of default Streamlit
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    :root {
        --bg-deep: #0f172a;
        --bg-mid: #111827;
        --panel: rgba(15, 23, 42, 0.78);
        --panel-strong: rgba(30, 41, 59, 0.95);
        --primary: #7c3aed;
        --secondary: #22c55e;
        --accent: #38bdf8;
        --warning: #f59e0b;
        --text: #e2e8f0;
        --muted: #a5b4cf;
        --line: rgba(148, 163, 184, 0.25);
    }

    .stApp {
        background: linear-gradient(135deg, #0b1120 0%, #111827 42%, #1e1b4b 100%);
        color: var(--text);
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.98), rgba(30, 41, 59, 0.96));
        border-right: 1px solid var(--line);
    }

    .main-title {
        font-size: 3rem;
        font-weight: 900;
        line-height: 1.1;
        letter-spacing: -0.04em;
        background: linear-gradient(90deg, #8b5cf6, #22d3ee, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.35rem;
        text-shadow: 0 0 18px rgba(139, 92, 246, 0.25);
    }

    .subtitle {
        font-size: 1.18rem;
        color: var(--muted);
        margin-top: 0;
        font-weight: 500;
    }

    .info-card {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.7), rgba(30, 41, 59, 0.82));
        border: 1px solid rgba(168, 85, 247, 0.35);
        border-radius: 18px;
        padding: 1.4rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 12px 32px rgba(15, 23, 42, 0.28);
    }

    .info-card h3, .info-card h4 {
        color: #f8fafc;
    }

    .metric-card {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.12), rgba(59, 130, 246, 0.12));
        border-radius: 18px;
        padding: 1rem;
        text-align: center;
        border: 1px solid rgba(96, 165, 250, 0.35);
        box-shadow: 0 8px 22px rgba(30, 41, 59, 0.2);
    }

    .footer-note {
        text-align: center;
        color: var(--muted);
        font-size: 0.9rem;
        margin-top: 2rem;
        letter-spacing: 0.01em;
    }

    .stMarkdown h2, .stMarkdown h3 {
        color: #f8fafc;
    }

    div[data-testid="stCodeBlock"] {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    .stButton > button {
        background: linear-gradient(90deg, #8b5cf6, #3b82f6);
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        padding: 0.6rem 1.2rem;
        box-shadow: 0 8px 18px rgba(99, 102, 241, 0.35);
    }

    .stButton > button:hover {
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        box-shadow: 0 12px 24px rgba(59, 130, 246, 0.42);
    }

    .stTabs [role="tablist"] {
        gap: 0.5rem;
    }

    .stTabs [role="tab"] {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px 10px 0 0;
        color: #dbeafe;
    }

    .stTabs [role="tab"][aria-selected="true"] {
        background: linear-gradient(90deg, rgba(124, 58, 237, 0.22), rgba(59, 130, 246, 0.2));
        border-color: rgba(96, 165, 250, 0.45);
        color: white;
    }

    .block-container {
        overflow: visible !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 Student Performance")
    st.caption("ML-powered academic risk prediction")
    st.markdown("---")
    st.markdown(
        "**Navigate using the pages above:**\n"
        "- 🏠 Home (this page)\n"
        "- 📊 Dashboard\n"
        "- 🔮 Prediction\n"
        "- 📈 Model Performance"
    )
    st.markdown("---")
    st.caption("Built with Streamlit + Scikit-learn")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<p class="main-title">🎓 Student Performance Prediction</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Helping teachers identify at-risk students before final exams, using Machine Learning</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ---------------------------------------------------------------------------
# Project overview
# ---------------------------------------------------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.subheader("📌 Project Description")
    st.write(
        """
        This application predicts a student's academic performance category —
        **Excellent, Good, Average, or At Risk** — based on attendance,
        study habits, past academic record, and other supporting factors.

        The goal is to give teachers and academic advisors **early warning
        signals** so they can intervene with the right support before final
        examinations, rather than after a student has already fallen behind.
        """
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.subheader("🔄 Workflow")
    st.markdown(
        """
        1. **Data Collection** — Student academic & behavioral data
        2. **Preprocessing** — Cleaning, encoding, scaling
        3. **Model Training** — 7+ ML algorithms trained & compared
        4. **Model Selection** — Best model chosen automatically (by F1 score)
        5. **Prediction** — Real-time performance category prediction
        6. **Intervention** — Actionable suggestions for at-risk students
        """
    )
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.subheader("🛠️ Tech Stack")
    st.markdown(
        """
        **Frontend:** Streamlit
        **Backend:** Python
        **ML:** Scikit-learn, XGBoost
        **Data:** pandas, numpy
        **Visualization:** matplotlib, seaborn, plotly
        **Model Persistence:** joblib
        """
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.subheader("👥 Developers")
    st.markdown("- Priyadharshini\n- Panbarasu\n- Karthiga")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ---------------------------------------------------------------------------
# Architecture diagram (text-based, no external image dependency)
# ---------------------------------------------------------------------------
st.subheader("🏗️ System Architecture")
st.code(
    """
┌──────────────────┐     ┌───────────────────┐     ┌────────────────────┐
│   Raw Dataset      │ --> │  Preprocessing      │ --> │  Feature Engineering │
│ (student_data.csv) │     │ (clean/encode/scale) │     │  (train/test split)  │
└──────────────────┘     └───────────────────┘     └────────────────────┘
                                                              │
                                                              v
┌──────────────────┐     ┌───────────────────┐     ┌────────────────────┐
│  Streamlit UI      │ <-- │  Saved Artifacts    │ <-- │  Model Training &    │
│ (Prediction/Dashboard)│     │ (.pkl model/scaler)  │     │  Comparison (7 algos) │
└──────────────────┘     └───────────────────┘     └────────────────────┘
    """,
    language=None,
)

st.markdown(
    '<p class="footer-note">Use the sidebar to explore the Dashboard, make a Prediction, '
    'or inspect Model Performance.</p>',
    unsafe_allow_html=True,
)
