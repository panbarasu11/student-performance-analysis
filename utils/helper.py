"""
helper.py
---------
Small shared helper functions used across the app (risk levels,
suggestions, formatting, etc.)
"""

import joblib
import pandas as pd


CATEGORY_COLORS = {
    "Excellent": "#2ecc71",  # green
    "Good": "#3498db",       # blue
    "Average": "#f39c12",    # orange
    "At Risk": "#e74c3c",    # red
}

CATEGORY_RISK = {
    "Excellent": "Low Risk",
    "Good": "Low Risk",
    "Average": "Moderate Risk",
    "At Risk": "High Risk",
}


def load_artifacts(model_path, scaler_path, encoder_path):
    """Load the trained model, scaler, and label encoder from disk."""
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)
    return model, scaler, encoder


def get_suggestion(category: str) -> str:
    """Return an academic-support message based on predicted category."""
    suggestions = {
        "Excellent": (
            "🎉 Outstanding performance! Keep up the great work — consider "
            "mentoring peers, taking on advanced projects, or exploring "
            "research/internship opportunities to build on this momentum."
        ),
        "Good": (
            "👍 Solid performance. To move into the 'Excellent' band, focus on "
            "increasing study consistency, revising weak topics after each "
            "internal assessment, and improving attendance slightly."
        ),
        "Average": (
            "📘 There is room for improvement. Recommend extra practice "
            "sessions, doubt-clearing classes, a structured weekly study "
            "schedule, and closer tracking of assignment deadlines."
        ),
        "At Risk": (
            "🚨 This student needs immediate academic intervention. Suggested "
            "actions: schedule a one-on-one meeting with faculty advisor, "
            "arrange remedial classes, involve parents/guardians, monitor "
            "attendance weekly, and consider peer-tutoring support."
        ),
    }
    return suggestions.get(category, "No suggestion available.")


def get_risk_level(category: str) -> str:
    return CATEGORY_RISK.get(category, "Unknown")


def get_category_color(category: str) -> str:
    return CATEGORY_COLORS.get(category, "#7f8c8d")


def format_percentage(value: float) -> str:
    return f"{value * 100:.2f}%"
