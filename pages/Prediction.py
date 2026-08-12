"""
pages/Prediction.py
--------------------
Student Prediction page: input form -> real-time ML prediction ->
category, probability, risk level, and academic suggestions.
Also supports batch prediction via CSV upload.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from predict import predict_student_performance
from utils.helper import get_category_color

st.set_page_config(page_title="Prediction | Student Performance", page_icon="🔮", layout="wide")

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(135deg, #0f172a 0%, #111827 38%, #7c3aed 100%);
        }
        div[data-testid="stForm"] {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(168, 85, 247, 0.35);
            border-radius: 18px;
            padding: 1rem;
            box-shadow: 0 12px 24px rgba(15, 23, 42, 0.2);
        }
        .stTabs [role="tab"] {
            background: rgba(15, 23, 42, 0.75);
            border-radius: 10px 10px 0 0;
            border: 1px solid rgba(168, 85, 247, 0.25);
        }
        .stTabs [role="tab"][aria-selected="true"] {
            background: linear-gradient(90deg, rgba(168, 85, 247, 0.32), rgba(59, 130, 246, 0.22));
            color: white;
        }
        h1, h2, h3, h4 {
            color: #f8fafc;
        }
        p, label, div, span {
            color: #e2e8f0;
        }
        .stSuccess, .stInfo, .stWarning {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(148, 163, 184, 0.2);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("## 🔮 Student Performance Prediction")
st.caption("Fill in the student's details to predict their performance category.")
st.markdown("---")

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

tab1, tab2 = st.tabs(["📝 Single Student Prediction", "📁 Batch Prediction (CSV Upload)"])

# ---------------------------------------------------------------------------
# TAB 1 — Single student form
# ---------------------------------------------------------------------------
with tab1:
    with st.form("prediction_form"):
        st.markdown("**👤 Student Identity**")
        student_name = st.text_input("Student Name", value="", placeholder="Enter student name")
        student_name = student_name.strip() or "Unnamed Student"

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**👤 Basic Info**")
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.number_input("Age", min_value=15, max_value=30, value=20)
            attendance = st.slider("Attendance Percentage (%)", 0, 100, 80)
            study_hours = st.slider("Daily Study Hours", 0.0, 10.0, 3.0, step=0.5)

        with col2:
            st.markdown("**📚 Academic Scores**")
            assignment_score = st.slider("Assignment Score", 0, 100, 70)
            internal_marks = st.slider("Internal Marks", 0, 100, 65)
            prev_cgpa = st.slider("Previous Semester CGPA", 0.0, 10.0, 7.0, step=0.1)
            lab_marks = st.slider("Lab Marks", 0, 100, 75)
            project_marks = st.slider("Project Marks", 0, 100, 72)

        with col3:
            st.markdown("**🧩 Behavioral Factors**")
            participation = st.slider("Class Participation (0-10)", 0.0, 10.0, 6.0)
            sleep_hours = st.slider("Average Sleep Hours", 3.0, 10.0, 6.5, step=0.5)
            absences = st.number_input("Number of Absences", min_value=0, max_value=60, value=5)
            extra_curricular = st.selectbox("Extra Curricular Activities", ["Yes", "No"])
            internet_access = st.selectbox("Internet Access", ["Yes", "No"])
            family_support = st.selectbox("Family Support", ["High", "Medium", "Low"])

        submitted = st.form_submit_button("🚀 Predict Performance", use_container_width=True)

    if submitted:
        student_input = {
            "Student_Name": student_name,
            "Age": age,
            "Gender": gender,
            "Attendance_Percentage": attendance,
            "Study_Hours": study_hours,
            "Assignment_Score": assignment_score,
            "Internal_Marks": internal_marks,
            "Previous_CGPA": prev_cgpa,
            "Lab_Marks": lab_marks,
            "Project_Marks": project_marks,
            "Participation": participation,
            "Extra_Curricular_Activities": extra_curricular,
            "Internet_Access": internet_access,
            "Family_Support": family_support,
            "Sleep_Hours": sleep_hours,
            "Absences": absences,
        }

        try:
            result = predict_student_performance(student_input)
        except FileNotFoundError:
            st.error(
                "⚠️ No trained model found. Please run `python train_model.py` first "
                "to train and save the model."
            )
            st.stop()

        st.session_state.prediction_history.append({**student_input, **{
            "Predicted_Category": result["performance_category"],
            "Confidence": result["confidence_score"],
        }})

        st.markdown("---")
        color = get_category_color(result["performance_category"])

        res_col1, res_col2 = st.columns([1, 1.4])

        with res_col1:
            st.markdown(
                f"""
                <div style="background:{color}22; border:2px solid {color};
                            border-radius:16px; padding:1.5rem; text-align:center;">
                    <h2 style="color:{color}; margin-bottom:0;">{result['performance_category']}</h2>
                    <p style="color:{color}; font-size:1rem;">Predicted Performance Category</p>
                    <hr style="border-color:{color}55;">
                    <p><b>Confidence Score:</b> {result['confidence_score']}%</p>
                    <p><b>Risk Level:</b> {result['risk_level']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("#### 💡 Recommendation")
            st.info(result["suggestion"])

        with res_col2:
            st.markdown("#### 📊 Class Probabilities")
            probs = result["class_probabilities"]
            fig = go.Figure(go.Bar(
                x=list(probs.values()),
                y=list(probs.keys()),
                orientation="h",
                marker_color=[get_category_color(k) for k in probs.keys()],
                text=[f"{v*100:.1f}%" for v in probs.values()],
                textposition="outside",
            ))
            fig.update_layout(
                xaxis_title="Probability", yaxis_title="",
                height=320, margin=dict(l=10, r=10, t=10, b=10),
                xaxis_range=[0, 1],
            )
            st.plotly_chart(fig, use_container_width=True)

            # Confidence gauge
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["confidence_score"],
                title={"text": "Model Confidence"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, 50], "color": "#fee2e2"},
                        {"range": [50, 80], "color": "#fef3c7"},
                        {"range": [80, 100], "color": "#dcfce7"},
                    ],
                },
            ))
            gauge.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(gauge, use_container_width=True)

    # Prediction history
    if st.session_state.prediction_history:
        st.markdown("---")
        st.markdown("#### 🕘 Prediction History (this session)")
        hist_df = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(hist_df, use_container_width=True)
        csv = hist_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Export History as CSV", csv, "prediction_history.csv", "text/csv")

# ---------------------------------------------------------------------------
# TAB 2 — Batch prediction via CSV upload
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("Upload a CSV with the same columns as the training dataset "
                 "(excluding `Performance_Category`) to predict for many students at once.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        st.write("Preview:", batch_df.head())

        if st.button("Run Batch Prediction"):
            results = []
            progress = st.progress(0)
            for i, row in batch_df.iterrows():
                student_input = row.to_dict()
                try:
                    r = predict_student_performance(student_input)
                    results.append(r["performance_category"])
                except Exception:
                    results.append("Error")
                progress.progress((i + 1) / len(batch_df))

            batch_df["Predicted_Category"] = results
            if "Student_Name" not in batch_df.columns:
                batch_df.insert(0, "Student_Name", [row.get("Student_Name", "Unnamed Student") for _, row in batch_df.iterrows()])
            st.success("✅ Batch prediction complete!")
            st.dataframe(batch_df, use_container_width=True)

            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Results", csv_out, "batch_predictions.csv", "text/csv")
