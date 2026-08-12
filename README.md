# 🎓 Student Performance Prediction Using Machine Learning

A complete, end-to-end Machine Learning application that predicts a student's
academic performance category — **Excellent, Good, Average, or At Risk** —
from attendance, study habits, past academic record, and behavioral factors.
Built to help teachers identify students who need academic support **before**
final examinations.

> Suitable for: AI/ML portfolios, college final-year projects, internship
> demos, and GitHub showcases.

---

## 📌 Project Overview

The system takes in student data (attendance, study hours, marks, sleep,
family support, etc.), runs it through a trained ML pipeline, and returns:

- Predicted performance category
- Prediction probability / confidence score
- Risk level (Low / Moderate / High)
- Actionable academic suggestions

A Streamlit dashboard lets teachers explore dataset-level trends, run
predictions (single or batch via CSV), and inspect model performance.

---

## ✨ Features

- ✔️ Full data preprocessing pipeline (missing values, duplicates, outliers, encoding, scaling)
- ✔️ Rich EDA with 8+ chart types (heatmaps, distributions, boxplots, pair plots)
- ✔️ 7–8 ML algorithms trained and automatically compared
- ✔️ Best model auto-selected by F1 score, with cross-validation
- ✔️ Real-time single-student prediction with confidence gauge
- ✔️ Batch prediction via CSV upload
- ✔️ Prediction history + CSV export
- ✔️ Interactive Plotly dashboard (pie, bar, gauge, line charts)
- ✔️ Model performance page with comparison tables & confusion matrix
- ✔️ Clean, modular, documented, PEP8-compliant code
- ✔️ Docker-ready

---

## 🔄 Workflow

```
Raw Dataset → Preprocessing → EDA → Feature Engineering → Train/Test Split
→ Train 7+ Models → Compare (Accuracy/Precision/Recall/F1/ROC-AUC/CV)
→ Auto-select Best Model → Save Artifacts (.pkl) → Streamlit App → Predictions
```

---

## 🗂️ Folder Structure

```
student-performance-prediction/
│
├── app.py                     # Streamlit entry point (Home page)
├── train_model.py             # Full training pipeline (EDA + training + evaluation)
├── predict.py                 # Standalone prediction module
├── generate_dataset.py        # Generates the synthetic dataset (dev/demo use)
├── requirements.txt
├── README.md
├── Dockerfile
├── .dockerignore
├── .gitignore
│
├── models/
│   ├── student_model.pkl      # Best trained model
│   ├── scaler.pkl             # Fitted StandardScaler
│   ├── label_encoder.pkl      # Fitted LabelEncoder for target
│   ├── feature_columns.pkl    # Column order used at training time
│   ├── model_comparison.csv   # All models' metrics
│   └── best_model_info.txt
│
├── dataset/
│   └── student_data.csv
│
├── utils/
│   ├── preprocessing.py       # Cleaning, encoding, scaling functions
│   ├── evaluation.py          # Metrics, comparison, model selection
│   └── helper.py              # Suggestions, risk levels, colors
│
├── pages/
│   ├── Dashboard.py           # Analytics dashboard
│   ├── Prediction.py          # Single + batch prediction UI
│   └── Model_Performance.py   # Model comparison & evaluation UI
│
├── assets/                    # Logos / static images
└── screenshots/
    └── eda/                   # Auto-generated EDA charts
```

---

## 📊 Dataset

**Note:** The original spec references the Kaggle "Student Performance"
dataset. This build environment has no internet access to Kaggle, so
`generate_dataset.py` creates a **synthetic dataset with the same schema**
and realistic statistical relationships (attendance/study hours/CGPA
positively drive performance; absences drag it down, etc.).

To use the real dataset instead: download it from Kaggle, rename/map its
columns to match the schema below, and save it as `dataset/student_data.csv`
— every other script works unchanged.

**Features:** Gender, Age, Attendance %, Study Hours, Assignment Score,
Internal Marks, Previous CGPA, Previous Percentage, Lab Marks, Project Marks,
Participation, Extra Curricular Activities, Internet Access, Family Support,
Sleep Hours, Absences.

**Target:** `Performance_Category` — Excellent / Good / Average / At Risk

---

## 🛠️ Technologies

| Layer          | Tools                                      |
|----------------|---------------------------------------------|
| Frontend       | Streamlit                                   |
| Backend        | Python                                      |
| ML             | Scikit-learn, XGBoost                       |
| Data           | pandas, numpy                               |
| Visualization  | matplotlib, seaborn, plotly                 |
| Persistence    | joblib                                      |
| Deployment     | Docker                                      |

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd student-performance-prediction

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## ▶️ How to Run

```bash
# Step 1 — (Optional) regenerate the synthetic dataset
python generate_dataset.py

# Step 2 — Train all models, run EDA, and save the best model
python train_model.py

# Step 3 — Launch the Streamlit app
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

You can also run a quick CLI prediction sanity check:

```bash
python predict.py
```

---

## 📸 Screenshots

> Place your own screenshots in `screenshots/` and reference them here.

| Home | Dashboard | Prediction | Model Performance |
|------|-----------|------------|--------------------|
| _add screenshot_ | _add screenshot_ | _add screenshot_ | _add screenshot_ |

EDA charts generated during training are saved to `screenshots/eda/`.

---

## 🐳 Docker

```bash
docker build -t student-performance-app .
docker run -p 8501:8501 student-performance-app
```

---

## 🚀 Future Scope

- Deploy to AWS / Azure
- MySQL / PostgreSQL integration for persistent student records
- User authentication (Student login / Teacher dashboard)
- Email / SMS alerts for at-risk students
- REST API using FastAPI for third-party integration
- SHAP-based explainability for individual predictions
- Downloadable PDF prediction reports
- Model retraining directly from the UI

---

## 👥 Contributors

- Priyadharshini
- Panbarasu
- Karthiga

---

## 📄 License

This project is released under the MIT License. Feel free to use it for
learning, portfolios, and academic submissions.
