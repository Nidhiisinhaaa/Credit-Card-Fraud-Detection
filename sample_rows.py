"""
sample_rows.py
==============
Extracts one real Fraud row and one real Legit row from the dataset.
Saves them to static/sample_rows.json so the Flask app can serve
"Load Sample Fraud / Legit" quick-fill buttons without re-reading the CSV.

Run this AFTER train_model.py (scaler must exist).
"""

import os
import sys
import json
import pandas as pd
import joblib

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
OUT_PATH  = os.path.join(BASE_DIR, "static", "sample_rows.json")

print("[sample_rows.py] Loading dataset ...")
df = pd.read_csv(DATA_PATH)

# Pick one fraud and one legit row (use fixed index for reproducibility)
fraud_row = df[df["Class"] == 1].iloc[0]
legit_row = df[df["Class"] == 0].iloc[0]

def row_to_csv_string(row):
    """Return Time,V1..V28,Amount as a comma-separated string (30 values)."""
    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    values = [round(float(row[c]), 6) for c in cols]
    return ", ".join(str(v) for v in values)

sample = {
    "fraud": row_to_csv_string(fraud_row),
    "legit": row_to_csv_string(legit_row),
}

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, "w") as f:
    json.dump(sample, f, indent=2)

print(f"[sample_rows.py] Saved -> {OUT_PATH}")
print(f"  Fraud Amount: ${fraud_row['Amount']:.2f}")
print(f"  Legit Amount: ${legit_row['Amount']:.2f}")
