"""
train_model.py
==============
Full ML pipeline for Credit Card Fraud Detection.
Run this FIRST before starting app.py.

Why accuracy is misleading here:
  The dataset has ~0.17% fraud. A naive model that predicts EVERY transaction
  as "legit" achieves ~99.83% accuracy — yet catches ZERO frauds!
  We care about RECALL (did we catch all real frauds?) and ROC-AUC (overall
  ranking ability). These are the real metrics for fraud detection.
"""

import os
import sys
import warnings

# Force UTF-8 output on Windows so Unicode characters print correctly
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve,
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "data", "creditcard.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)


# ── 1. Load Dataset ───────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  CREDIT CARD FRAUD DETECTION - MODEL TRAINING")
print("="*60)

print("\n[1] Loading dataset ...")
df = pd.read_csv(DATA_PATH)
print(f"    Shape : {df.shape}")
print(f"    Columns: {list(df.columns)}")

fraud_count  = df["Class"].sum()
total_count  = len(df)
legit_count  = total_count - fraud_count
fraud_pct    = fraud_count / total_count * 100

print(f"\n    Class Distribution:")
print(f"      Legit (0) : {legit_count:,}  ({100-fraud_pct:.2f}%)")
print(f"      Fraud (1) : {fraud_count:,}   ({fraud_pct:.4f}%)")
print(f"\n    *** Severe class imbalance: only {fraud_pct:.4f}% fraud ***")


# ── 2. Quick EDA ─────────────────────────────────────────────────────────────
print("\n[2] Quick EDA ...")
print("\n    Amount stats by class:")
print(df.groupby("Class")["Amount"].describe().round(2).to_string())


# ── 3. Feature Engineering & Scaling ─────────────────────────────────────────
print("\n[3] Scaling 'Time' and 'Amount' (V1-V28 already PCA-scaled) ...")

X = df.drop("Class", axis=1)
y = df["Class"]

# Scale only Time and Amount; V1-V28 are PCA features already on similar scale
scaler = StandardScaler()
X[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])

joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
print("    Scaler saved -> models/scaler.pkl")


# ── 4. Stratified Train-Test Split ────────────────────────────────────────────
print("\n[4] Stratified 80-20 train-test split ...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
print(f"    Train fraud: {y_train.sum()} | Test fraud: {y_test.sum()}")


# ── 5. SMOTE on Training Data Only ───────────────────────────────────────────
print("\n[5] Applying SMOTE to training data only ...")
print("    (NEVER apply SMOTE to test data - it would leak synthetic samples)")
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"    After SMOTE → {X_train_sm.shape[0]:,} rows "
      f"(balanced: {dict(y_train_sm.value_counts())})")


# ── 6. Train Three Models ─────────────────────────────────────────────────────
print("\n[6] Training models ...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "XGBoost":             XGBClassifier(
                               n_estimators=200,
                               learning_rate=0.05,
                               max_depth=6,
                               scale_pos_weight=legit_count / fraud_count,  # extra imbalance weight
                               eval_metric="logloss",
                               random_state=42,
                               verbosity=0,
                           ),
}

results   = {}
roc_data  = {}

for name, model in models.items():
    print(f"\n    Training: {name} ...")
    model.fit(X_train_sm, y_train_sm)

    y_pred      = model.predict(X_test)
    y_prob      = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test,  y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test,    y_pred, zero_division=0)
    f1   = f1_score(y_test,        y_pred, zero_division=0)
    auc  = roc_auc_score(y_test,   y_prob)
    cm   = confusion_matrix(y_test, y_pred)

    results[name]  = dict(Accuracy=acc, Precision=prec, Recall=rec, F1=f1, ROC_AUC=auc, CM=cm)
    roc_data[name] = roc_curve(y_test, y_prob)


# ── 7. Comparison Table ───────────────────────────────────────────────────────
print("\n[7] Model Comparison (on test set - original imbalanced distribution)")
print("    (Accuracy is MISLEADING on imbalanced data; focus on Recall & AUC)\n")

header = f"{'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9}"
print(header)
print("-" * len(header))

for name, m in results.items():
    print(f"{name:<22} {m['Accuracy']:>10.4f} {m['Precision']:>10.4f} "
          f"{m['Recall']:>8.4f} {m['F1']:>8.4f} {m['ROC_AUC']:>9.4f}")


# ── 8. Save Plots ─────────────────────────────────────────────────────────────
print("\n[8] Saving plots to static/ ...")

# ROC Curve
plt.figure(figsize=(8, 6))
colors = ["#4A90D9", "#7ED321", "#F5A623"]
for (name, (fpr, tpr, _)), color in zip(roc_data.items(), colors):
    auc = results[name]["ROC_AUC"]
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})", color=color, lw=2)
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate (Recall)", fontsize=12)
plt.title("ROC Curve - All Models", fontsize=14, fontweight="bold")
plt.legend(loc="lower right", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(STATIC_DIR, "roc_curve.png"), dpi=130)
plt.close()
print("    Saved: static/roc_curve.png")

# Confusion Matrix for best model (XGBoost)
best_name = "XGBoost"
cm = results[best_name]["CM"]
plt.figure(figsize=(5, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="YlOrRd",
    xticklabels=["Legit", "Fraud"],
    yticklabels=["Legit", "Fraud"],
    linewidths=0.5
)
plt.title(f"Confusion Matrix - {best_name}", fontsize=13, fontweight="bold")
plt.ylabel("Actual", fontsize=11)
plt.xlabel("Predicted", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(STATIC_DIR, "confusion_matrix.png"), dpi=130)
plt.close()
print("    Saved: static/confusion_matrix.png")

# Metrics bar chart data saved as JSON for Chart.js
import json
metrics_json = {
    name: {
        "Accuracy":  round(m["Accuracy"],  4),
        "Precision": round(m["Precision"], 4),
        "Recall":    round(m["Recall"],    4),
        "F1":        round(m["F1"],        4),
        "ROC_AUC":   round(m["ROC_AUC"],   4),
    }
    for name, m in results.items()
}
with open(os.path.join(STATIC_DIR, "metrics.json"), "w") as f:
    json.dump(metrics_json, f, indent=2)
print("    Saved: static/metrics.json")


# ── 9. Save Best Model ────────────────────────────────────────────────────────
print(f"\n[9] Saving best model ({best_name}) -> models/fraud_model.pkl ...")
best_model = models[best_name]
joblib.dump(best_model, os.path.join(MODEL_DIR, "fraud_model.pkl"))

# Also save feature column order so app.py can re-construct correctly
feature_cols = list(X.columns)
joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.pkl"))

print("\n" + "="*60)
print("  TRAINING COMPLETE!")
print(f"  Best model : {best_name}")
print(f"  Recall     : {results[best_name]['Recall']:.4f}")
print(f"  ROC-AUC    : {results[best_name]['ROC_AUC']:.4f}")
print("="*60)
print("\nNext step: python sample_rows.py  ->  python app.py\n")
