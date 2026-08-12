"""
pages/Dashboard.py
-------------------
Analytics dashboard showing dataset-level statistics and charts
(pie, bar, gauge, line) using Plotly.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.helper import get_category_color

st.set_page_config(page_title="Dashboard | Student Performance", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(135deg, #0b1120 0%, #111827 40%, #1d4ed8 100%);
        }
        .stMetric {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(96, 165, 250, 0.35);
            border-radius: 16px;
            padding: 0.7rem 0.8rem;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.25);
        }
        h1, h2, h3, h4 {
            color: #f8fafc;
        }
        p, div, span {
            color: #dfeaf5;
        }
        .stDataFrame, .stExpander {
            background: rgba(15, 23, 42, 0.6);
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.2);
        }
        div[data-testid="stExpanderDetails"] {
            background: rgba(15, 23, 42, 0.5);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("## 📊 Analytics Dashboard")
st.caption("Overview of the student dataset and key academic indicators.")
st.markdown("---")

DATA_PATH = "dataset/student_data.csv"

if not os.path.exists(DATA_PATH):
    st.error("Dataset not found at dataset/student_data.csv")
    st.stop()

df = pd.read_csv(DATA_PATH)

# ---------------------------------------------------------------------------
# Top metric cards
# ---------------------------------------------------------------------------
total_students = len(df)
avg_attendance = df["Attendance_Percentage"].mean()
avg_cgpa = df["Previous_CGPA"].mean()
at_risk_count = (df["Performance_Category"] == "At Risk").sum()

m1, m2, m3, m4 = st.columns(4)
m1.metric("👥 Total Students", f"{total_students:,}")
m2.metric("📅 Avg Attendance", f"{avg_attendance:.1f}%")
m3.metric("🎯 Avg CGPA", f"{avg_cgpa:.2f}")
m4.metric("🚨 Students At Risk", f"{at_risk_count}", delta=f"{at_risk_count/total_students*100:.1f}% of total",
          delta_color="inverse")

st.markdown("---")

# ---------------------------------------------------------------------------
# Charts row 1: Pie + Bar
# ---------------------------------------------------------------------------
c1, c2 = st.columns(2)

with c1:
    st.markdown("#### 🥧 Performance Category Distribution")
    cat_counts = df["Performance_Category"].value_counts().reset_index()
    cat_counts.columns = ["Category", "Count"]
    color_map = {cat: get_category_color(cat) for cat in cat_counts["Category"]}
    fig_pie = px.pie(cat_counts, names="Category", values="Count",
                      color="Category", color_discrete_map=color_map, hole=0.45)
    fig_pie.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=350)
    st.plotly_chart(fig_pie, use_container_width=True)

with c2:
    st.markdown("#### 📊 Average Attendance by Category")
    avg_by_cat = df.groupby("Performance_Category")["Attendance_Percentage"].mean().reset_index()
    fig_bar = px.bar(avg_by_cat, x="Performance_Category", y="Attendance_Percentage",
                      color="Performance_Category", color_discrete_map=color_map, text_auto=".1f")
    fig_bar.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=350, showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

# ---------------------------------------------------------------------------
# Charts row 2: Gauge + Line
# ---------------------------------------------------------------------------
c3, c4 = st.columns(2)

with c3:
    st.markdown("#### 🎚️ At-Risk Percentage Gauge")
    risk_pct = at_risk_count / total_students * 100
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_pct,
        title={"text": "% Students At Risk"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#e74c3c"},
            "steps": [
                {"range": [0, 15], "color": "#dcfce7"},
                {"range": [15, 30], "color": "#fef3c7"},
                {"range": [30, 100], "color": "#fee2e2"},
            ],
        },
    ))
    gauge.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(gauge, use_container_width=True)

with c4:
    st.markdown("#### 📈 CGPA vs Attendance Trend (binned)")
    df_sorted = df.copy()
    df_sorted["Attendance_Bin"] = pd.cut(df_sorted["Attendance_Percentage"], bins=10)
    trend = df_sorted.groupby("Attendance_Bin", observed=True)["Previous_CGPA"].mean().reset_index()
    trend["Attendance_Bin"] = trend["Attendance_Bin"].astype(str)
    fig_line = px.line(trend, x="Attendance_Bin", y="Previous_CGPA", markers=True)
    fig_line.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=320,
                            xaxis_tickangle=-45)
    st.plotly_chart(fig_line, use_container_width=True)

st.markdown("---")

# ---------------------------------------------------------------------------
# Data table
# ---------------------------------------------------------------------------
with st.expander("📄 View Raw Dataset"):
    st.dataframe(df, use_container_width=True)
