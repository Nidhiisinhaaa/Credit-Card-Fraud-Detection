"""
app.py
======
Flask application for Credit Card Fraud Detection.
Run AFTER: python train_model.py && python sample_rows.py
"""

import os
import io
import json
import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, jsonify, send_file, session,
)
from werkzeug.utils import secure_filename

# ── App Setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "fraud_detection_secret_2024"

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
FCOLS_PATH  = os.path.join(BASE_DIR, "models", "feature_cols.pkl")
METRICS_PATH= os.path.join(BASE_DIR, "static", "metrics.json")
SAMPLES_PATH= os.path.join(BASE_DIR, "static", "sample_rows.json")
DATA_PATH   = os.path.join(BASE_DIR, "data",   "creditcard.csv")

ALLOWED_EXTENSIONS = {"csv"}

# ── Load Model Artifacts ───────────────────────────────────────────────────────
def load_artifacts():
    """Load model, scaler, and feature columns. Returns (model, scaler, cols) or None."""
    try:
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        cols   = joblib.load(FCOLS_PATH)
        return model, scaler, cols
    except FileNotFoundError:
        return None, None, None

model, scaler, feature_cols = load_artifacts()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_row(values: list) -> np.ndarray:
    """
    Takes 30 raw numeric values [Time, V1..V28, Amount],
    scales Time and Amount, returns a (1, 30) ndarray ready for prediction.
    """
    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    row_df = pd.DataFrame([values], columns=cols)
    row_df[["Time", "Amount"]] = scaler.transform(row_df[["Time", "Amount"]])
    # Reorder to match training feature order
    row_df = row_df[feature_cols]
    return row_df.values


def predict_single(values: list) -> dict:
    """Predict one transaction. Returns label, probability, confidence_class."""
    arr  = preprocess_row(values)
    prob = float(model.predict_proba(arr)[0][1])
    label = "Fraud" if prob >= 0.5 else "Legit"
    conf_class = "danger" if label == "Fraud" else "success"
    return {"label": label, "probability": round(prob * 100, 2), "conf_class": conf_class}


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    model_ready = model is not None
    return render_template("index.html", model_ready=model_ready)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if model is None:
        flash("Model not trained yet. Run: python train_model.py", "danger")
        return redirect(url_for("index"))

    # Load quick-fill sample strings
    samples = {"fraud": "", "legit": ""}
    if os.path.exists(SAMPLES_PATH):
        with open(SAMPLES_PATH) as f:
            samples = json.load(f)

    result = None
    input_values = ""

    if request.method == "POST":
        raw_input = request.form.get("row_values", "").strip()
        input_values = raw_input
        try:
            parts = [v.strip() for v in raw_input.split(",")]
            if len(parts) != 30:
                flash(f"Expected 30 values (Time + V1-V28 + Amount), got {len(parts)}.", "warning")
            else:
                values = [float(p) for p in parts]
                result = predict_single(values)
                result["amount"] = values[-1]   # raw Amount for display
                result["input_values"] = raw_input
        except ValueError:
            flash("Non-numeric value detected. Please enter only numbers separated by commas.", "danger")
        except Exception as e:
            flash(f"Prediction error: {str(e)}", "danger")

    return render_template("predict.html", result=result,
                           samples=samples, input_values=input_values)


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if model is None:
        flash("Model not trained yet. Run: python train_model.py", "danger")
        return redirect(url_for("index"))

    if request.method == "POST":
        if "file" not in request.files:
            flash("No file part in request.", "danger")
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            flash("No file selected.", "warning")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Only CSV files are allowed.", "warning")
            return redirect(request.url)

        try:
            df = pd.read_csv(file)

            # Drop Class column if present (it's optional)
            has_class = "Class" in df.columns
            actual_labels = None
            if has_class:
                actual_labels = df["Class"].values
                df_features = df.drop("Class", axis=1)
            else:
                df_features = df.copy()

            # Validate columns
            expected_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
            missing = [c for c in expected_cols if c not in df_features.columns]
            if missing:
                flash(f"Missing columns: {missing}. CSV must have Time, V1-V28, Amount.", "danger")
                return redirect(request.url)

            df_features = df_features[expected_cols]

            # Check for non-numeric values
            if df_features.isnull().any().any():
                flash("CSV contains missing/NaN values. Please clean your data.", "warning")
                return redirect(request.url)

            # Scale Time + Amount
            df_scaled = df_features.copy()
            df_scaled[["Time", "Amount"]] = scaler.transform(df_scaled[["Time", "Amount"]])
            df_scaled = df_scaled[feature_cols]

            probs  = model.predict_proba(df_scaled.values)[:, 1]
            labels = ["Fraud" if p >= 0.5 else "Legit" for p in probs]

            # Build results table
            results_df = pd.DataFrame({
                "Row":        range(1, len(df_features) + 1),
                "Amount":     df_features["Amount"].round(2).values,
                "Prediction": labels,
                "Fraud_Prob": [round(p * 100, 2) for p in probs],
            })
            if actual_labels is not None:
                results_df["Actual"] = ["Fraud" if c == 1 else "Legit" for c in actual_labels]

            fraud_count = labels.count("Fraud")
            legit_count = len(labels) - fraud_count

            # Store results in session for download
            session["batch_results"] = results_df.to_csv(index=False)

            return render_template(
                "batch.html",
                results=results_df.to_dict(orient="records"),
                fraud_count=fraud_count,
                legit_count=legit_count,
                total=len(labels),
                has_results=True,
            )

        except pd.errors.EmptyDataError:
            flash("Uploaded CSV is empty.", "danger")
        except Exception as e:
            flash(f"Error processing file: {str(e)}", "danger")

        return redirect(request.url)

    return render_template("batch.html", has_results=False)


@app.route("/download_results")
def download_results():
    csv_data = session.get("batch_results")
    if not csv_data:
        flash("No batch results to download.", "warning")
        return redirect(url_for("batch"))
    buf = io.BytesIO(csv_data.encode("utf-8"))
    buf.seek(0)
    return send_file(buf, mimetype="text/csv",
                     as_attachment=True,
                     download_name="fraud_detection_results.csv")


@app.route("/dashboard")
def dashboard():
    if model is None:
        flash("Model not trained yet. Run: python train_model.py", "danger")
        return redirect(url_for("index"))

    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)

    # Load dataset stats for charts (sample for speed)
    dataset_stats = {}
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        fraud_cnt = int(df["Class"].sum())
        legit_cnt = int(len(df) - fraud_cnt)
        dataset_stats = {
            "fraud_count": fraud_cnt,
            "legit_count": legit_cnt,
            "total":       len(df),
            "fraud_pct":   round(fraud_cnt / len(df) * 100, 4),
            # Amount histogram bins (20 bins, cap at 2000 for readability)
            "amount_hist": compute_amount_histogram(df),
        }

    roc_exists = os.path.exists(os.path.join(BASE_DIR, "static", "roc_curve.png"))
    cm_exists  = os.path.exists(os.path.join(BASE_DIR, "static", "confusion_matrix.png"))

    return render_template(
        "dashboard.html",
        metrics=metrics,
        dataset_stats=dataset_stats,
        roc_exists=roc_exists,
        cm_exists=cm_exists,
    )


def compute_amount_histogram(df, bins=20, cap=2500):
    """Compute histogram bins for transaction amounts (capped for readability)."""
    amounts = df["Amount"].clip(upper=cap)
    counts, edges = np.histogram(amounts, bins=bins)
    labels = [f"{int(edges[i])}-{int(edges[i+1])}" for i in range(len(edges) - 1)]
    return {"labels": labels, "counts": counts.tolist()}


@app.route("/api/samples")
def api_samples():
    """JSON endpoint for quick-fill sample rows."""
    if os.path.exists(SAMPLES_PATH):
        with open(SAMPLES_PATH) as f:
            return jsonify(json.load(f))
    return jsonify({"fraud": "", "legit": ""})


# ── Jinja2 Custom Filters ─────────────────────────────────────────────────────
@app.template_filter("format_number")
def format_number(value):
    """Jinja2 filter: format integer with commas  e.g. 284807 → '284,807'."""
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return value


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)
