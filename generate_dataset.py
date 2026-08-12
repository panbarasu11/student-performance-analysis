"""
generate_dataset.py
--------------------
Generates a realistic synthetic student performance dataset.

NOTE: The original project spec asks for the Kaggle "Student Performance"
dataset. This environment has no internet access to Kaggle, so this script
creates a synthetic dataset with the SAME schema and realistic statistical
relationships between features and the target. You can drop in the real
Kaggle CSV at dataset/student_data.csv (matching these column names) and
every downstream script (train_model.py, app.py, etc.) will work unchanged.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1500

genders = np.random.choice(["Male", "Female"], size=N, p=[0.52, 0.48])
ages = np.random.randint(17, 23, size=N)

attendance = np.clip(np.random.normal(78, 14, N), 30, 100)
study_hours = np.clip(np.random.normal(3.2, 1.8, N), 0, 10)
assignment_score = np.clip(np.random.normal(70, 15, N), 0, 100)
internal_marks = np.clip(np.random.normal(65, 14, N), 0, 100)
prev_cgpa = np.clip(np.random.normal(6.8, 1.4, N), 0, 10)
prev_percentage = np.clip(prev_cgpa * 9.5 + np.random.normal(0, 4, N), 0, 100)
lab_marks = np.clip(np.random.normal(75, 13, N), 0, 100)
project_marks = np.clip(np.random.normal(72, 15, N), 0, 100)
participation = np.clip(np.random.normal(6, 2.2, N), 0, 10)
extra_curricular = np.random.choice(["Yes", "No"], size=N, p=[0.4, 0.6])
internet_access = np.random.choice(["Yes", "No"], size=N, p=[0.85, 0.15])
family_support = np.random.choice(["High", "Medium", "Low"], size=N, p=[0.4, 0.4, 0.2])
sleep_hours = np.clip(np.random.normal(6.5, 1.3, N), 3, 10)
absences = np.clip(np.random.poisson(6, N), 0, 40)

# ---- Build a composite "true ability" score that drives the target ----
score = (
    0.28 * (attendance / 100) * 100
    + 0.18 * (study_hours / 10) * 100
    + 0.14 * assignment_score
    + 0.12 * internal_marks
    + 0.10 * (prev_cgpa / 10) * 100
    + 0.08 * lab_marks
    + 0.06 * project_marks
    + 0.04 * (participation / 10) * 100
    - 0.15 * absences
    + np.where(family_support == "High", 5, np.where(family_support == "Medium", 0, -5))
    + np.where(internet_access == "Yes", 3, -3)
    + np.random.normal(0, 6, N)  # noise
)

# Normalize score to 0-100
score = (score - score.min()) / (score.max() - score.min()) * 100


def categorize(s):
    if s >= 75:
        return "Excellent"
    elif s >= 55:
        return "Good"
    elif s >= 35:
        return "Average"
    else:
        return "At Risk"


performance_category = np.array([categorize(s) for s in score])

df = pd.DataFrame({
    "Gender": genders,
    "Age": ages,
    "Attendance_Percentage": attendance.round(2),
    "Study_Hours": study_hours.round(2),
    "Assignment_Score": assignment_score.round(2),
    "Internal_Marks": internal_marks.round(2),
    "Previous_CGPA": prev_cgpa.round(2),
    "Previous_Percentage": prev_percentage.round(2),
    "Lab_Marks": lab_marks.round(2),
    "Project_Marks": project_marks.round(2),
    "Participation": participation.round(2),
    "Extra_Curricular_Activities": extra_curricular,
    "Internet_Access": internet_access,
    "Family_Support": family_support,
    "Sleep_Hours": sleep_hours.round(2),
    "Absences": absences,
    "Performance_Category": performance_category,
})

# Inject a few missing values and duplicates on purpose so the
# preprocessing pipeline has something real to clean (mirrors real data).
missing_idx = np.random.choice(df.index, size=25, replace=False)
for idx in missing_idx:
    col = np.random.choice(["Attendance_Percentage", "Study_Hours", "Lab_Marks", "Sleep_Hours"])
    df.loc[idx, col] = np.nan

dup_rows = df.sample(10, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

df.to_csv("dataset/student_data.csv", index=False)
print("Dataset generated:", df.shape)
print(df["Performance_Category"].value_counts())
