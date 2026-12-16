# FraudShield AI — Credit Card Fraud Detection

> **Final Year Academic Project** | BCA / MCA / BTech (Computer Science)
> Python 3.10 · Flask · XGBoost · SMOTE · Bootstrap 5 · Chart.js

---

## Overview

FraudShield AI is a complete end-to-end web application for detecting fraudulent
credit card transactions using machine learning. It is built on the publicly
available ULB Kaggle dataset containing 284,807 real European cardholder
transactions from September 2013.

The system addresses the core real-world challenge of **extreme class imbalance**
(only 0.17% of transactions are fraud) using SMOTE oversampling, and is optimised
for **Recall** and **ROC-AUC** rather than raw accuracy — because accuracy is a
misleading metric on imbalanced datasets.

---

## Problem Statement

Credit card fraud causes billions of dollars in losses globally every year.
Detecting it automatically is difficult because:

- **Fraud is extremely rare** — only 492 cases out of 284,807 (0.17%)
- **Features are anonymised** — V1–V28 are PCA-transformed to protect cardholder privacy
- **Accuracy is misleading** — a model that predicts "Legit" for every transaction
  achieves 99.83% accuracy but catches **zero frauds**
- **False negatives are costly** — a missed fraud harms the cardholder directly,
  while a false positive is only a minor inconvenience

### Solution Strategy

| Challenge              | Technique Applied                              |
|------------------------|------------------------------------------------|
| Class imbalance        | SMOTE — Synthetic Minority Oversampling        |
| Feature scale mismatch | StandardScaler on `Time` and `Amount`          |
| Model selection        | Compare Logistic Regression, Random Forest, XGBoost |
| Correct evaluation     | Optimise Recall + ROC-AUC, not accuracy        |

---

## Actual Model Results

These are the real results produced after training on this dataset:

| Model               | Accuracy | Precision | Recall     | F1     | ROC-AUC    |
|---------------------|----------|-----------|------------|--------|------------|
| Logistic Regression | 0.9743   | 0.0581    | **0.9184** | 0.1094 | 0.9698     |
| Random Forest       | 0.9995   | 0.8454    | 0.8367     | 0.8410 | 0.9731     |
| **XGBoost** ★       | 0.9715   | 0.0516    | **0.8980** | 0.0977 | **0.9749** |

> XGBoost is selected as the best model because it achieves the highest **ROC-AUC (0.9749)**
> and strong **Recall (0.8980)** — meaning it catches ~90% of all real fraud cases.
> Its low precision is expected given the extreme class imbalance.

---

## Dataset

**Source:** [ULB Machine Learning Group — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Column     | Type    | Description                                       |
|------------|---------|---------------------------------------------------|
| `Time`     | Numeric | Seconds elapsed since the first transaction       |
| `V1–V28`   | Numeric | PCA-transformed anonymised features (28 columns)  |
| `Amount`   | Numeric | Transaction amount in EUR                         |
| `Class`    | Integer | **Target** — 0 = Legit, 1 = Fraud                |

**Dataset stats:**
- Total rows: 284,807
- Legitimate (Class 0): 284,315 (99.83%)
- Fraud (Class 1): 492 (0.17%)
- After SMOTE on training set: 454,902 rows (balanced 50/50)

Place the downloaded file at: `data/creditcard.csv`

---

## Tech Stack

| Layer      | Technology                                      |
|------------|-------------------------------------------------|
| Backend    | Python 3.10, Flask 3.x                          |
| ML         | scikit-learn, XGBoost, imbalanced-learn (SMOTE) |
| Data       | pandas, numpy                                   |
| Plots      | matplotlib, seaborn                             |
| Frontend   | Jinja2, Bootstrap 5, Chart.js                   |
| Serialise  | joblib                                          |
| Theme      | Obsidian Gold dark UI with glassmorphism        |

---

## Project Structure

```
Credit Card Fraud Detection/
├── app.py                   # Flask app — routes, prediction logic, filters
├── train_model.py           # Full ML pipeline (EDA → SMOTE → train → save)
├── sample_rows.py           # Extracts 1 real fraud + 1 real legit row for demo
├── requirements.txt         # All Python dependencies
├── README.md
│
├── data/
│   └── creditcard.csv       # ULB dataset (download from Kaggle)
│
├── models/                  # Auto-created by train_model.py
│   ├── fraud_model.pkl      # Saved XGBoost model
│   ├── scaler.pkl           # Saved StandardScaler (Time + Amount)
│   └── feature_cols.pkl     # Feature column order for inference
│
├── templates/
│   ├── base.html            # Shared layout — navbar, footer, flash messages
│   ├── index.html           # Landing page — overview, pipeline, feature cards
│   ├── predict.html         # Single transaction prediction with quick-fill
│   ├── batch.html           # CSV batch upload + results table + download
│   ├── dashboard.html       # Charts, KPI cards, ROC curve, confusion matrix
│   └── result.html          # Standalone result view
│
└── static/
    ├── css/style.css        # Obsidian Gold dark theme with glassmorphism
    ├── js/main.js           # Animations, drag-drop upload, navbar scroll
    ├── roc_curve.png        # Generated by train_model.py
    ├── confusion_matrix.png # Generated by train_model.py
    ├── metrics.json         # Model metrics for Chart.js dashboard
    └── sample_rows.json     # Real fraud/legit rows for quick-fill buttons
```

---

## How to Run

### Prerequisites

- Python 3.10 or higher
- pip

### Step 1 — Navigate to the project folder

```
cd "Credit Card Fraud Detection"
```

### Step 2 — Install dependencies (once only)

```
pip install -r requirements.txt
```

### Step 3 — Train the model (once only, takes 2–5 min)

```
python train_model.py
```

This will:
- Load and analyse `data/creditcard.csv`
- Print class distribution and EDA stats
- Scale `Time` and `Amount` with StandardScaler
- Apply SMOTE to the training set
- Train Logistic Regression, Random Forest, and XGBoost
- Print a side-by-side comparison table
- Save `roc_curve.png`, `confusion_matrix.png`, and `metrics.json` to `static/`
- Save the best model (XGBoost) to `models/`

### Step 4 — Generate demo data (once only)

```
python sample_rows.py
```

Extracts one real fraud row and one real legit row from the dataset and saves
them to `static/sample_rows.json` for the quick-fill demo buttons.

### Step 5 — Start the web app

```
python app.py
```

Open your browser and go to: **http://127.0.0.1:5000**

Press `Ctrl+C` to stop the server.

---

## Application Features

### Home (`/`)
- Project overview and problem statement
- Dataset schema and class imbalance explanation
- Visual ML pipeline walkthrough (5 steps)
- Navigation cards to all features

### Single Prediction (`/predict`)
- Paste one comma-separated row of 30 values: `Time, V1…V28, Amount`
- **Quick-fill buttons** — load a real fraud or legit row instantly for demo
- On submit: scales features, runs XGBoost, returns fraud probability
- Animated confidence bar — red glow for fraud, green for legit
- Pulsing red alert card when fraud is detected

### Batch Processing (`/batch`)
- Drag-and-drop or click-to-upload CSV file
- Predicts all rows at once; fraud rows highlighted in red
- Summary cards — total scanned, fraud count, legit count, fraud rate
- **Download results as CSV** button
- Works with or without a `Class` column in the uploaded file

### Analytics Dashboard (`/dashboard`)
- KPI cards — Accuracy, Precision, Recall, F1, ROC-AUC for best model
- Doughnut chart — fraud vs legit class distribution with centre label
- Bar chart — transaction amount histogram
- Grouped bar chart — all 3 models compared across all 5 metrics
- ROC curve image and confusion matrix image (saved during training)
- Full metrics comparison table

---

## ML Pipeline (train_model.py)

```
Load CSV  →  EDA  →  Scale Time+Amount  →  Stratified 80-20 Split
    →  SMOTE on train only  →  Train 3 models  →  Evaluate on test
    →  Save plots  →  Save best model
```

### Why not apply SMOTE to the test set?

Applying SMOTE to the test set would introduce synthetic (fake) samples into the
evaluation. The test set must reflect real-world imbalance so that metrics are
honest. SMOTE is applied **only to training data**.

### Why XGBoost?

- Highest ROC-AUC (0.9749) among all three models
- Strong Recall (0.8980) — catches ~90% of all real frauds
- `scale_pos_weight` parameter adds extra penalty for misclassifying fraud

---

## UI Design

The interface uses an **Obsidian Gold dark theme** with:
- Deep `#080810` background with animated purple + gold radial gradient orbs
- Dot-grid overlay for depth
- Glassmorphism cards with `backdrop-filter: blur(20px)`
- Gradient border glow on card hover
- Gold shimmer sweep on buttons
- Pulsing red glow on fraud result cards
- Animated confidence bar with shimmer
- Scroll-triggered fade-in animations
- Fully responsive (mobile + desktop)

---

## Future Scope

- **Real-time streaming** — integrate Apache Kafka for live transaction scoring
- **Explainability** — add SHAP values to explain which features drove each prediction
- **Adjustable threshold** — let the user tune the fraud decision boundary in the UI
- **User authentication** — role-based access for analysts and admins
- **Database backend** — log all predictions to PostgreSQL or MongoDB
- **REST API** — expose `/api/predict` for integration with banking systems
- **Model retraining** — drift detection with automatic scheduled retraining
- **Email / SMS alerts** — notify cardholders when fraud is detected

---

## References

1. Dal Pozzolo, A. et al. (2015). *Calibrating Probability with Undersampling for
   Unbalanced Classification.* IEEE Symposium on Computational Intelligence and
   Data Mining (CIDM).
2. Chen, T. & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.*
   Proceedings of the 22nd ACM SIGKDD International Conference.
3. Chawla, N. V. et al. (2002). *SMOTE: Synthetic Minority Over-sampling
   Technique.* Journal of Artificial Intelligence Research, 16, 321–357.

---

*Developed as a final-year Computer Science academic project demonstrating the
end-to-end application of machine learning to real-world financial fraud detection.*
"# Credit-Card-Fraud-Detection" 
