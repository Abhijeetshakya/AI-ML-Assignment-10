"""
app.py
Assignment 10: End-to-End ML Model Deployment using GitHub and Render

Flask REST API that loads the trained heart disease model and serves
predictions as JSON. Also serves a simple HTML form at "/" for manual testing.
"""

import json
import os

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load the trained model, scaler, and metadata at startup
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

with open(os.path.join(BASE_DIR, "model_metadata.json")) as f:
    METADATA = json.load(f)

FEATURE_COLUMNS = METADATA["feature_columns"]


@app.route("/", methods=["GET"])
def home():
    """Simple HTML form for manually testing the API in a browser."""
    return render_template("index.html", feature_columns=FEATURE_COLUMNS)


@app.route("/health", methods=["GET"])
def health():
    """Basic health-check endpoint, useful for Render's health checks."""
    return jsonify({"status": "ok", "model": METADATA["model_type"]})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts patient details as JSON input and returns the prediction as JSON.

    Expected JSON body, e.g.:
    {
        "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0,
        "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
    }
    """
    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "Invalid or missing JSON body"}), 400

    if data is None:
        return jsonify({"error": "Invalid or missing JSON body"}), 400

    # Support either a single patient dict or a list of patient dicts
    single_input = isinstance(data, dict)
    records = [data] if single_input else data

    missing_fields_report = []
    feature_rows = []

    for i, record in enumerate(records):
        missing = [col for col in FEATURE_COLUMNS if col not in record]
        if missing:
            missing_fields_report.append({"index": i, "missing_fields": missing})
            continue
        feature_rows.append([record[col] for col in FEATURE_COLUMNS])

    if missing_fields_report:
        return jsonify({
            "error": "Missing required fields",
            "details": missing_fields_report,
            "required_fields": FEATURE_COLUMNS,
        }), 400

    try:
        X = np.array(feature_rows, dtype=float)
        X_scaled = scaler.transform(X)
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)
    except Exception as e:
        return jsonify({"error": f"Failed to process input: {str(e)}"}), 400

    results = []
    for pred, proba in zip(predictions, probabilities):
        label = "Heart Disease Detected" if pred == 1 else "No Heart Disease Detected"
        results.append({
            "prediction": label,
            "prediction_class": int(pred),
            "confidence": round(float(max(proba)), 4),
        })

    if single_input:
        return jsonify(results[0])
    return jsonify({"predictions": results})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
